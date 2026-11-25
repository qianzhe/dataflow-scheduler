//===-------------------------------------------------------------*- c++ -*-==//
//
// Part of the Dataflow Scheduler project.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// The hardware limits the auto-tuner has to respect, other than the memory
// capacities, which come from the memory tracker.
//
//===----------------------------------------------------------------------===//

#ifndef DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_TARGETINFO_H_
#define DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_TARGETINFO_H_

#include <cstdint>
#include <optional>

namespace scheduler::autotuner {

/// The hardware limits the auto-tuner asks about.
class TargetInfo {
 public:
  virtual ~TargetInfo() = default;

  /// The largest number of iterations a loop may have, if the hardware limits
  /// it (for example, an 8-bit trip-count register gives 255). nullopt means
  /// no limit.
  [[nodiscard]] virtual std::optional<int64_t> getMaxLoopTripCount() const = 0;
};

/// The limits of the device the module is compiled for.
///
/// The device spec defines no trip-count limit yet, so there is none. When
/// the spec gains one, this reads it from the ktdf_arch.device.
class DeviceTargetInfo : public TargetInfo {
 public:
  [[nodiscard]] std::optional<int64_t> getMaxLoopTripCount() const override {
    return std::nullopt;
  }
};

/// Fixed limits, for tests.
class FixedTargetInfo : public TargetInfo {
 public:
  explicit FixedTargetInfo(std::optional<int64_t> max_loop_trip_count)
      : max_loop_trip_count_(max_loop_trip_count) {}

  [[nodiscard]] std::optional<int64_t> getMaxLoopTripCount() const override {
    return max_loop_trip_count_;
  }

 private:
  std::optional<int64_t> max_loop_trip_count_;
};

}  // namespace scheduler::autotuner

#endif  // DATAFLOW_SCHEDULER_TRANSFORMS_AUTOTUNER_TARGETINFO_H_
