// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace issue199 {
// Callbacks make the launch ordering testable without a runtime or device.
// A failed compile unwinds before either worker can start.
template <typename Compile, typename Launch, typename Wait>
void compile_then_launch(Compile compile, Launch launch, Wait wait) {
    compile(0);
    compile(1);
    launch(1);
    launch(0);
    wait(0);
    wait(1);
}
}  // namespace issue199
