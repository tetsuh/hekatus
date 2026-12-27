/*
 * enodia-c99: a second implementation of the enodia DAS chain, written to be
 * accepted by L0 (docs/design.md section 15) against the float32 reference in
 * enodia/spec. It is a host program, not a product placement: its purpose is
 * to be the first port that an executable L0 gate is run against.
 *
 * Deliberately unlike the reference in structure, alike in contract:
 *   - the front end is a direct-form FIR evaluated at the decimated outputs
 *     only (the reference convolves at the RF rate with an FFT, in float64);
 *   - the delay stage is table driven: per (line, channel, depth) one integer
 *     read index and four complex coefficients, the Lagrange cubic taps of
 *     design.md section 5 with the phase rotation folded in (the reference
 *     interpolates first and rotates second);
 *   - the boundary rule "the record is zero outside [0, N)" is a zero guard
 *     band and a clamped index, so no loop has a data-dependent branch;
 *   - geometry and tables are float64, the data path is float32 (section 14).
 *
 * Every loop has a fixed trip count. Nothing here reads a tolerance.
 *
 * Usage: enodia_c99 JOB OUT        (binary formats: see enodia/c99/__init__.py)
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define GUARD 4 /* zero samples kept on each side of an IQ record */

enum { PREC_F32 = 0, PREC_BF16 = 1 };
enum {
    FAULT_NONE = 0,
    FAULT_KERNEL_KEYS = 1,     /* Catmull-Rom instead of the Lagrange cubic */
    FAULT_PHASE_SIGN = 2,      /* e^(+j 2 pi f0 tau) */
    FAULT_RF_OFFSET_ZERO = 3,  /* the front end's half-sample residue ignored */
    FAULT_ROUND_TRUNC = 4,     /* int16 by truncation instead of round-half-even */
    FAULT_FIR_UNCENTERED = 5,  /* band-pass modulation referenced to tap 0 */
    FAULT_GEOM_F32 = 6         /* delay geometry in float32 instead of float64 */
};

static int g_precision = PREC_F32;

/* Round a float32 to the nearest bfloat16 (ties to even) and widen it back. */
static float bf16(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    memcpy(&x, &u, sizeof x);
    return x;
}

/* The arithmetic class under test: identity for float32, a rounding for bf16. */
static float q(float x) { return g_precision == PREC_BF16 ? bf16(x) : x; }

static void die(const char *msg)
{
    fprintf(stderr, "enodia_c99: %s\n", msg);
    exit(2);
}

static void *xmalloc(size_t n)
{
    void *p = calloc(n ? n : 1, 1);
    if (!p) die("out of memory");
    return p;
}

static void xread(void *dst, size_t size, size_t count, FILE *f)
{
    if (fread(dst, size, count, f) != count) die("short read on job file");
}

static void xwrite(const void *src, size_t size, size_t count, FILE *f)
{
    if (fwrite(src, size, count, f) != count) die("short write on output file");
}

static double sinc(double x) { return x == 0.0 ? 1.0 : sin(M_PI * x) / (M_PI * x); }

/* Four interpolation weights for z[m-1], z[m], z[m+1], z[m+2]. */
static void kernel_taps(double mu, int fault, double w[4])
{
    if (fault == FAULT_KERNEL_KEYS) {
        double m2 = mu * mu, m3 = m2 * mu;
        w[0] = -0.5 * m3 + m2 - 0.5 * mu;
        w[1] = 1.5 * m3 - 2.5 * m2 + 1.0;
        w[2] = -1.5 * m3 + 2.0 * m2 + 0.5 * mu;
        w[3] = 0.5 * m3 - 0.5 * m2;
        return;
    }
    w[0] = -mu * (mu - 1.0) * (mu - 2.0) / 6.0;
    w[1] = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0;
    w[2] = -(mu + 1.0) * mu * (mu - 2.0) / 2.0;
    w[3] = (mu + 1.0) * mu * (mu - 1.0) / 6.0;
}

int main(int argc, char **argv)
{
    if (argc != 3) die("usage: enodia_c99 JOB OUT");
    FILE *fin = fopen(argv[1], "rb");
    if (!fin) die("cannot open job file");

    char magic[8];
    int32_t hi[16];
    double hd[16];
    xread(magic, 1, 8, fin);
    if (memcmp(magic, "HKL0JOB1", 8) != 0) die("bad job magic");
    xread(hi, sizeof(int32_t), 16, fin);
    xread(hd, sizeof(double), 16, fin);

    const int n_ch = hi[0], n_rf = hi[1], n_events = hi[2], dec = hi[3], n_taps = hi[4];
    const int n_lines = hi[5], cap = hi[6], n_tap_lines = hi[7], input_kind = hi[8];
    const int n_iq_in = hi[9], fault = hi[11], mu_bits = hi[12];
    g_precision = hi[10];
    const double fs = hd[0], f0 = hd[1], c = hd[2], f_number = hd[3], z_min = hd[4];
    const double depth = hd[5], cutoff_frac = hd[6], iq_scale = hd[7], dyn_range = hd[8];

    double *el_x = xmalloc(sizeof(double) * n_ch);
    double *line_x = xmalloc(sizeof(double) * n_lines);
    int32_t *ev_idx = xmalloc(sizeof(int32_t) * n_lines * cap);
    double *ev_w = xmalloc(sizeof(double) * n_lines * cap);
    int32_t *tap_lines = xmalloc(sizeof(int32_t) * n_tap_lines);
    xread(el_x, sizeof(double), n_ch, fin);
    xread(line_x, sizeof(double), n_lines, fin);
    xread(ev_idx, sizeof(int32_t), (size_t)n_lines * cap, fin);
    xread(ev_w, sizeof(double), (size_t)n_lines * cap, fin);
    xread(tap_lines, sizeof(int32_t), n_tap_lines, fin);

    /* ---- Front end: RF int16 -> IQ int16 (checkpoint 1) ------------------ */
    const int n_iq = input_kind == 0 ? n_rf / dec : n_iq_in;
    const size_t iq_stride = (size_t)(n_iq + 2 * GUARD) * 2; /* floats per channel */
    int16_t *iq16 = xmalloc(sizeof(int16_t) * (size_t)n_events * n_ch * n_iq * 2);
    int status = 0;

    if (input_kind == 0) {
        const size_t rf_count = (size_t)n_events * n_ch * n_rf;
        int16_t *rf = xmalloc(sizeof(int16_t) * rf_count);
        xread(rf, sizeof(int16_t), rf_count, fin);

        /* Band-pass taps: windowed-sinc low-pass, DC gain 2, translated to +f0. */
        const double fc = cutoff_frac * 0.5 / dec;
        double *h_lp = xmalloc(sizeof(double) * n_taps);
        double sum = 0.0;
        for (int k = 0; k < n_taps; k++) {
            double kc = k - (n_taps - 1) / 2.0;
            double win = 0.5 - 0.5 * cos(2.0 * M_PI * k / (n_taps - 1));
            h_lp[k] = 2.0 * fc * sinc(2.0 * fc * kc) * win;
            sum += h_lp[k];
        }
        float *h_re = xmalloc(sizeof(float) * n_taps);
        float *h_im = xmalloc(sizeof(float) * n_taps);
        for (int k = 0; k < n_taps; k++) {
            double kc = fault == FAULT_FIR_UNCENTERED ? (double)k : k - (n_taps - 1) / 2.0;
            double ph = 2.0 * M_PI * f0 * kc / fs;
            double g = 2.0 * h_lp[k] / sum;
            h_re[k] = (float)(g * cos(ph));
            h_im[k] = (float)(g * sin(ph));
        }
        /* Baseband rotation per output sample, at the RF time it stands for. */
        const double delta = n_taps / 2 - (n_taps - 1) / 2.0;
        float *r_re = xmalloc(sizeof(float) * n_iq);
        float *r_im = xmalloc(sizeof(float) * n_iq);
        for (int m = 0; m < n_iq; m++) {
            double ph = -2.0 * M_PI * f0 * ((double)m * dec + delta) / fs;
            r_re[m] = (float)(cos(ph) * iq_scale);
            r_im[m] = (float)(sin(ph) * iq_scale);
        }
        /* One zero-padded channel buffer: the FIR never tests a bound. */
        const int pad = n_taps;
        float *s = xmalloc(sizeof(float) * (size_t)(n_rf + 2 * pad));
        for (int e = 0; e < n_events; e++) {
            for (int ch = 0; ch < n_ch; ch++) {
                const int16_t *src = rf + ((size_t)e * n_ch + ch) * n_rf;
                for (int n = 0; n < n_rf; n++) s[pad + n] = (float)src[n];
                int16_t *dst = iq16 + ((size_t)e * n_ch + ch) * n_iq * 2;
                for (int m = 0; m < n_iq; m++) {
                    const float *p = s + pad + m * dec + n_taps / 2;
                    float yr = 0.0f, yi = 0.0f;
                    for (int k = 0; k < n_taps; k++) {
                        yr += h_re[k] * p[-k];
                        yi += h_im[k] * p[-k];
                    }
                    float zr = yr * r_re[m] - yi * r_im[m];
                    float zi = yr * r_im[m] + yi * r_re[m];
                    float rr = fault == FAULT_ROUND_TRUNC ? truncf(zr) : rintf(zr);
                    float ri = fault == FAULT_ROUND_TRUNC ? truncf(zi) : rintf(zi);
                    if (rr >= -32768.0f && rr <= 32767.0f)
                        dst[2 * m] = (int16_t)rr;
                    else
                        status = 1;
                    if (ri >= -32768.0f && ri <= 32767.0f)
                        dst[2 * m + 1] = (int16_t)ri;
                    else
                        status = 1;
                }
            }
        }
        free(s); free(r_re); free(r_im); free(h_re); free(h_im); free(h_lp); free(rf);
    } else {
        xread(iq16, sizeof(int16_t), (size_t)n_events * n_ch * n_iq * 2, fin);
    }
    fclose(fin);

    /* IQ as float with a zero guard band (the L1-resident record, widened). */
    float *iq = xmalloc(sizeof(float) * (size_t)n_events * n_ch * iq_stride);
    for (size_t rec = 0; rec < (size_t)n_events * n_ch; rec++) {
        const int16_t *src = iq16 + rec * n_iq * 2;
        float *dst = iq + rec * iq_stride + 2 * GUARD;
        for (int m = 0; m < 2 * n_iq; m++) dst[m] = q((float)src[m]);
    }

    /* ---- Delay, compounding, beamforming ----------------------------------- */
    const double dz = c / (2.0 * fs);
    const int n_depth = (int)((depth - z_min) / dz);
    const double fs_dec = fs / dec;
    const double delta = fault == FAULT_RF_OFFSET_ZERO ? 0.0
        : (input_kind == 1 ? hd[9] : n_taps / 2 - (n_taps - 1) / 2.0);
    const double rot_sign = fault == FAULT_PHASE_SIGN ? 1.0 : -1.0;
    const double mu_steps = mu_bits > 0 ? (double)(1 << mu_bits) : 0.0;
    const size_t plane = (size_t)n_ch * n_depth;

    /* Tables for one (line, slot): read index and four complex coefficients. */
    int32_t *t_idx = xmalloc(sizeof(int32_t) * plane);
    float *t_cr = xmalloc(sizeof(float) * plane * 4);
    float *t_ci = xmalloc(sizeof(float) * plane * 4);
    float *t_w = xmalloc(sizeof(float) * plane); /* aperture weights of the line */
    float *x_re = xmalloc(sizeof(float) * plane), *x_im = xmalloc(sizeof(float) * plane);
    float *a_re = xmalloc(sizeof(float) * plane), *a_im = xmalloc(sizeof(float) * plane);
    double *wsum = xmalloc(sizeof(double) * n_depth);

    float *cp2 = xmalloc(sizeof(float) * (size_t)n_tap_lines * cap * plane * 2);
    float *cp3 = xmalloc(sizeof(float) * (size_t)n_tap_lines * plane * 2);
    float *cp6 = xmalloc(sizeof(float) * (size_t)n_lines * n_depth * 2);
    float *cp7 = xmalloc(sizeof(float) * (size_t)n_lines * n_depth);

    for (int line = 0; line < n_lines; line++) {
        int tap_slot = -1;
        for (int t = 0; t < n_tap_lines; t++)
            if (tap_lines[t] == line) tap_slot = t;

        /* Geometry of the line: float64, one time (design.md section 14). */
        for (int p = 0; p < n_depth; p++) wsum[p] = 0.0;
        for (int ch = 0; ch < n_ch; ch++) {
            for (int p = 0; p < n_depth; p++) {
                const size_t o = (size_t)ch * n_depth + p;
                double tau, read;
                if (fault == FAULT_GEOM_F32) {
                    float dxf = (float)el_x[ch] - (float)line_x[line];
                    float zf = (float)z_min + (float)p * (float)dz;
                    float tau_i = (zf + hypotf(dxf, zf)) / (float)c;
                    float tauf = 2.0f * zf / (float)c - tau_i;
                    tau = tauf;
                    read = tau_i * (float)fs_dec - (float)(delta / dec);
                } else {
                    double dx = el_x[ch] - line_x[line];
                    double z = z_min + p * dz;
                    double tau_i = (z + hypot(dx, z)) / c;
                    tau = 2.0 * z / c - tau_i;
                    read = tau_i * fs_dec - delta / dec;
                }
                double m = floor(read);
                double mu = read - m;
                if (mu_steps > 0.0) {
                    mu = floor(mu * mu_steps + 0.5) / mu_steps;
                    if (mu >= 1.0) { mu -= 1.0; m += 1.0; }
                }
                /* Clamp so an out-of-record read lands wholly in the guard band. */
                if (m < -3.0) m = -3.0;
                if (m > n_iq + 1.0) m = n_iq + 1.0;
                t_idx[o] = (int32_t)m;
                double w[4];
                kernel_taps(mu, fault, w);
                double ph = rot_sign * 2.0 * M_PI * f0 * tau;
                double cr = cos(ph), ci = sin(ph);
                for (int k = 0; k < 4; k++) {
                    t_cr[4 * o + k] = q((float)(w[k] * cr));
                    t_ci[4 * o + k] = q((float)(w[k] * ci));
                }
                double dxw = el_x[ch] - line_x[line];
                double zw = z_min + p * dz;
                double u = dxw / (zw / (2.0 * f_number));
                double ap = fabs(u) <= 1.0 ? 0.5 * (1.0 + cos(M_PI * u)) : 0.0;
                t_w[o] = (float)ap; /* normalized below */
                wsum[p] += ap;
            }
        }
        for (int ch = 0; ch < n_ch; ch++)
            for (int p = 0; p < n_depth; p++) {
                const size_t o = (size_t)ch * n_depth + p;
                double norm = wsum[p] > 1e-12 ? wsum[p] : 1e-12;
                t_w[o] = q((float)((double)t_w[o] / norm));
            }

        for (size_t o = 0; o < plane; o++) a_re[o] = a_im[o] = 0.0f;
        for (int slot = 0; slot < cap; slot++) {
            const int ev = ev_idx[(size_t)line * cap + slot];
            const float wt = q((float)ev_w[(size_t)line * cap + slot]);
            for (int ch = 0; ch < n_ch; ch++) {
                const float *rec = iq + ((size_t)ev * n_ch + ch) * iq_stride + 2 * GUARD;
                for (int p = 0; p < n_depth; p++) {
                    const size_t o = (size_t)ch * n_depth + p;
                    const float *sp = rec + 2 * ((ptrdiff_t)t_idx[o] - 1);
                    float xr = 0.0f, xi = 0.0f;
                    for (int k = 0; k < 4; k++) {
                        const float sr = sp[2 * k], si = sp[2 * k + 1];
                        const float cr = t_cr[4 * o + k], ci = t_ci[4 * o + k];
                        xr = q(xr + q(q(sr * cr) - q(si * ci)));
                        xi = q(xi + q(q(sr * ci) + q(si * cr)));
                    }
                    x_re[o] = xr;
                    x_im[o] = xi;
                    a_re[o] = q(a_re[o] + q(wt * xr));
                    a_im[o] = q(a_im[o] + q(wt * xi));
                }
            }
            if (tap_slot >= 0) {
                float *dst = cp2 + ((size_t)tap_slot * cap + slot) * plane * 2;
                for (size_t o = 0; o < plane; o++) {
                    dst[2 * o] = x_re[o];
                    dst[2 * o + 1] = x_im[o];
                }
            }
        }
        if (tap_slot >= 0) {
            float *dst = cp3 + (size_t)tap_slot * plane * 2;
            for (size_t o = 0; o < plane; o++) {
                dst[2 * o] = a_re[o];
                dst[2 * o + 1] = a_im[o];
            }
        }
        for (int p = 0; p < n_depth; p++) {
            float yr = 0.0f, yi = 0.0f;
            for (int ch = 0; ch < n_ch; ch++) {
                const size_t o = (size_t)ch * n_depth + p;
                yr = q(yr + q(t_w[o] * a_re[o]));
                yi = q(yi + q(t_w[o] * a_im[o]));
            }
            cp6[2 * ((size_t)line * n_depth + p)] = yr;
            cp6[2 * ((size_t)line * n_depth + p) + 1] = yi;
        }
    }

    /* ---- Envelope and log compression (checkpoint 7) ----------------------- */
    const size_t n_pix = (size_t)n_lines * n_depth;
    float peak = 0.0f;
    for (size_t i = 0; i < n_pix; i++) {
        cp7[i] = hypotf(cp6[2 * i], cp6[2 * i + 1]);
        if (cp7[i] > peak) peak = cp7[i];
    }
    for (size_t i = 0; i < n_pix; i++) {
        float db = (float)-dyn_range;
        if (peak > 0.0f) {
            float e = cp7[i] > 1e-30f ? cp7[i] : 1e-30f;
            db = 20.0f * log10f(e / peak);
            if (db < (float)-dyn_range) db = (float)-dyn_range;
            if (db > 0.0f) db = 0.0f;
        }
        cp7[i] = db;
    }

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) die("cannot open output file");
    int32_t ho[8] = {n_depth, n_iq, n_lines, n_tap_lines, cap, n_ch, n_events, status};
    xwrite("HKL0OUT1", 1, 8, fout);
    xwrite(ho, sizeof(int32_t), 8, fout);
    xwrite(iq16, sizeof(int16_t), (size_t)n_events * n_ch * n_iq * 2, fout);
    xwrite(cp2, sizeof(float), (size_t)n_tap_lines * cap * plane * 2, fout);
    xwrite(cp3, sizeof(float), (size_t)n_tap_lines * plane * 2, fout);
    xwrite(cp6, sizeof(float), n_pix * 2, fout);
    xwrite(cp7, sizeof(float), n_pix, fout);
    if (fclose(fout) != 0) die("close failed on output file");
    return 0;
}
