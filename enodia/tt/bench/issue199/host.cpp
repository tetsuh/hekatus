// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include "fabric_fixture.hpp"
#include "jit_sequence.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "/harness/enodia/tt/bench/issue120/native_result_io.hpp"

namespace {
std::string attempt;
std::filesystem::path target;
}
namespace tt::tt_fabric::fabric_router_tests {
class Issue199Fabric : public Fabric1DFixture {};
TEST_F(Issue199Fabric, TestEchoRTT) {
    const auto& devices = get_devices();
    ASSERT_EQ(devices.size(), 2u);
    ASSERT_FALSE(slow_dispatch_);
    auto& plane = tt_metal::MetalContext::instance().get_control_plane();
    ASSERT_NE(plane.get_fabric_context().get_fabric_topology(), Topology::Mesh);
    const std::array<CoreCoord, 2> cores = {CoreCoord{0, 0}, CoreCoord{1, 0}};
    std::array<FabricNodeId, 2> nodes = {
        plane.get_fabric_node_id_from_physical_chip_id(devices[0]->get_devices()[0]->id()),
        plane.get_fabric_node_id_from_physical_chip_id(devices[1]->get_devices()[0]->id())};
    std::array<tt_metal::Program, 2> programs = {tt_metal::CreateProgram(), tt_metal::CreateProgram()};
    const auto address = devices[0]->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1) + 45056;
    const uint32_t send = address, receive = address + 64, semaphore = address + 128, result = address + 160;
    nlohmann::json raw = {{"schema", "issue199-raw-v2"}, {"clock_mhz", nlohmann::json::array()},
                         {"clock_mhz_after", nlohmann::json::array()},
                         {"channels", nlohmann::json::array()}, {"nodes", nlohmann::json::array()},
                         {"workers", nlohmann::json::array()}, {"words", nlohmann::json::array()}};
    for (uint32_t role = 0; role < 2; ++role) {
        auto* device = devices[role]->get_devices()[0];
        // This API reads current AICLK telemetry; it is not a fixed-frequency clock.
        const auto aiclk = device->get_clock_rate_mhz();
        ASSERT_GT(aiclk, 0);
        ASSERT_EQ(devices[role]->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1) + 45056, address);
        ASSERT_LE(result + 314 * 4, device->l1_size_per_core());
        auto channels = plane.get_forwarding_eth_chans_to_chip(nodes[role], nodes[1 - role]);
        ASSERT_FALSE(channels.empty());
        const auto channel = *std::min_element(channels.begin(), channels.end());
        ASSERT_GE(channel, 4); ASSERT_LE(channel, 7);
        const auto peer = devices[1 - role]->worker_core_from_logical_core(cores[1 - role]);
        const auto own = devices[role]->worker_core_from_logical_core(cores[role]);
        auto& program = programs[role];
        auto kernel = tt_metal::CreateKernel(program, "/harness/enodia/tt/bench/issue199/echo.cpp", cores[role],
            tt_metal::DataMovementConfig{.processor = tt_metal::DataMovementProcessor::RISCV_0,
                                        .noc = tt_metal::NOC::RISCV_0_default, .compile_args = {role}});
        std::vector<uint32_t> args = {result, send, receive, semaphore, peer.x, peer.y};
        const auto teardown = tt_metal::CreateSemaphore(program, cores[role], 0);
        const auto buffer_index = tt_metal::CreateSemaphore(program, cores[role], 0);
        append_worker_to_fabric_edm_sender_rt_args(channel, teardown, buffer_index, args);
        tt_metal::SetRuntimeArgs(program, kernel, cores[role], args);
        std::vector<uint32_t> zeros(40 + 314, 0);
        ASSERT_TRUE(tt_metal::detail::WriteToDeviceL1(device, cores[role], address, zeros));
        raw["clock_mhz"].push_back(aiclk);
        raw["channels"].push_back(channel);
        raw["nodes"].push_back({*nodes[role].mesh_id, nodes[role].chip_id});
        raw["workers"].push_back({cores[role].x, cores[role].y, own.x, own.y});
    }
    // Role 1 is the receiver: launch it before role 0, then finish both queues
    // before reading either result. Fabric1DFixture owns device close/fabric disable.
    issue199::compile_then_launch(
        [&](unsigned role) { tt_metal::detail::CompileProgram(devices[role].get(), programs[role]); },
        [&](unsigned role) { RunProgramNonblocking(devices[role], programs[role]); },
        [&](unsigned role) { WaitForSingleProgramDone(devices[role], programs[role]); });
    for (uint32_t role = 0; role < 2; ++role) {
        const auto aiclk = devices[role]->get_devices()[0]->get_clock_rate_mhz();
        ASSERT_GT(aiclk, 0);
        raw["clock_mhz_after"].push_back(aiclk);
        std::vector<uint32_t> data;
        ASSERT_TRUE(tt_metal::detail::ReadFromDeviceL1(devices[role]->get_devices()[0], cores[role], result, 314 * 4, data));
        raw["words"].push_back(data);
        EXPECT_EQ(data.at(3), 1u);
        EXPECT_EQ(data.at(4), 18u);
        EXPECT_EQ(data.at(5), 0u);
        EXPECT_EQ(data.at(6), 18u);
    }
    // Publish even nonpassing raw tables; Python validates every row and payload.
    issue120::publish_result("/capture", target, attempt, raw.dump());
}
}  // namespace tt::tt_fabric::fabric_router_tests

int main(int argc, char** argv) {
    if (argc < 2) { return 2; }
    attempt = argv[1];
    target = std::filesystem::path("/capture") / ("native-" + attempt) / "result/result.json";
    try {
        issue120::validate_result_target("/capture", target, attempt);
        // Consume only the wrapper-owned identity, before fixture/device setup.
        for (int i = 1; i + 1 < argc; ++i) { argv[i] = argv[i + 1]; }
        --argc;
        ::testing::InitGoogleTest(&argc, argv);
        return RUN_ALL_TESTS();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
