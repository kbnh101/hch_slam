#pragma once

#include <rclcpp/rclcpp.hpp>

#include "hch_slam/common/params.hpp"

namespace hch
{
/// Declares every core parameter on `node` (defaults from SystemParams) and returns the values.
SystemParams DeclareSystemParams(rclcpp::Node& node);

}  // namespace hch
