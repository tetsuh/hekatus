// SPDX-License-Identifier: Apache-2.0
// Finite worker echo instrumentation; the persistent ERISC is unmodified.
#include "api/dataflow/dataflow_api.h"
#include "fabric/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "clock.hpp"

namespace {
constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t exchanges = 18, overhead_pairs = 32, payload_words = 16;
constexpr uint64_t tick_limit = 80000000;

issue199::Clock clock;
inline uint64_t stamp() {
    asm volatile("" ::: "memory");
    const uint64_t t = clock.extend(get_timestamp_32b());
    asm volatile("" ::: "memory");
    return t;
}
inline void put(volatile uint32_t* p, uint64_t t) {
    p[0] = static_cast<uint32_t>(t);
    p[1] = static_cast<uint32_t>(t >> 32);
}
inline uint32_t expected(uint32_t seq, uint32_t i) {
    return 0x19900000u ^ (seq * 0x10203u) ^ (i * 0x9e3779b9u);
}
inline bool receive(volatile uint32_t* counter, volatile uint32_t* payload,
                    uint32_t seq, uint32_t& failure_status) {
    const uint64_t start = stamp();
    while (true) {
        invalidate_l1_cache();
        const uint32_t observed = *counter;
        if (observed > seq) { failure_status = 4; return false; }
        if (observed == seq) { break; }
        if (stamp() - start >= tick_limit) { failure_status = 3; return false; }
    }
    invalidate_l1_cache();
    for (uint32_t i = 0; i < payload_words; ++i) {
        if (payload[i] != expected(seq, i)) { failure_status = 5; return false; }
    }
    return true;
}
}  // namespace

void kernel_main() {
    using namespace tt::tt_fabric;
    set_l1_data_cache<false>();
    size_t arg = 0;
    const uint32_t result_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t send_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t receive_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t semaphore_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_x = get_arg_val<uint32_t>(arg++);
    const uint32_t peer_y = get_arg_val<uint32_t>(arg++);
    auto connection = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    auto* result = reinterpret_cast<volatile uint32_t*>(result_addr);
    auto* outgoing = reinterpret_cast<volatile uint32_t*>(send_addr);
    auto* incoming = reinterpret_cast<volatile uint32_t*>(receive_addr);
    auto* counter = reinterpret_cast<volatile uint32_t*>(semaphore_addr);
    for (uint32_t i = 0; i < 314; ++i) { result[i] = 0; }
    result[0] = 0x199ec001; result[1] = 2; result[2] = role; result[7] = payload_words;
    clock.initialize(get_timestamp_32b());
    for (uint32_t i = 0; i < overhead_pairs; ++i) {
        const uint64_t a = stamp(), b = stamp();
        put(result + 8 + 4 * i, a); put(result + 10 + 4 * i, b);
    }
    if (clock.ambiguous) { result[3] = 6; result[5]++; return; }
    connection.open();
    // Connection setup can block; begin a fresh epoch outside measured exchanges.
    clock.initialize(get_timestamp_32b());
    auto* header = PacketHeaderPool::allocate_header();
    fabric_set_unicast_route<false>(header, 1);
    header->to_noc_fused_unicast_write_atomic_inc(
        NocUnicastAtomicIncFusedCommandHeader{
            safe_get_noc_addr(peer_x, peer_y, receive_addr, 0),
            safe_get_noc_addr(peer_x, peer_y, semaphore_addr, 0), 1, true}, 64);
    uint32_t status = 1;
    for (uint32_t seq = 1; seq <= exchanges; ++seq) {
        if constexpr (role == 1) {
            if (!receive(counter, incoming, seq, status)) { result[5]++; break; }
        } else {
            for (uint32_t i = 0; i < payload_words; ++i) { outgoing[i] = expected(seq, i); }
        }
        const uint64_t start = stamp();
        while (!connection.edm_has_space_for_packet()) {
            if (stamp() - start >= tick_limit) { status = 2; result[5]++; break; }
        }
        if (status != 1) { break; }
        const uint64_t credit = stamp();
        connection.send_payload_without_header_non_blocking_from_address(role == 0 ? send_addr : receive_addr, 64);
        connection.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
        const uint64_t submitted = stamp();
        while (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
            if (stamp() - start >= tick_limit) { status = 3; result[5]++; break; }
        }
        if (status != 1) { break; }
        if constexpr (role == 0) {
            if (!receive(counter, incoming, seq, status)) { result[5]++; break; }
        }
        const uint64_t done = stamp();
        if (clock.ambiguous) { status = 6; result[5]++; break; }
        auto* row = result + 136 + (seq - 1) * 9;
        row[0] = seq; put(row + 1, start); put(row + 3, credit);
        put(row + 5, submitted); put(row + 7, done);
        result[4] = seq; result[6] = *counter;
    }
    if (status == 1) {
        for (uint32_t i = 0; i < payload_words; ++i) { result[298 + i] = incoming[i]; }
    }
    // Every post-open path converges here; publish status only after close and barrier.
    connection.close();
    noc_async_write_barrier();
    result[3] = status;
}
