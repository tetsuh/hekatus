// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace issue199 {
// Same unsigned low-word extension as Issue120. Poll more often than half wrap.
// A gap of a whole wrap cannot be reconstructed from low words alone.
struct Clock {
    uint64_t extended = 0;
    uint32_t previous = 0;
    bool ambiguous = false;
    void initialize(uint32_t low) { previous = low; extended = low; ambiguous = false; }
    uint64_t extend(uint32_t low) {
        const uint32_t delta = low - previous;
        ambiguous |= delta >= 0x80000000u;
        extended += delta;
        previous = low;
        return extended;
    }
};
}  // namespace issue199
