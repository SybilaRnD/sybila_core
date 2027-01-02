#pragma once

// ============================================================================
// sybila_core: Compile-Time Bool & Int Dispatch Templates (Zero ISA Overhead)
// Replaces deeply nested runtime-to-template switch/if-else ladders!
// ============================================================================

#include <type_traits>
#include <utility>

namespace sybila::kernels::core {

template <typename Fn>
inline void dispatch_bool(bool v, Fn&& fn) {
    if (v) fn(std::true_type{});
    else   fn(std::false_type{});
}

template <int... Vs, typename Fn>
inline bool dispatch_int(int v, Fn&& fn) {
    bool matched = false;
    ((!matched && v == Vs ? (fn(std::integral_constant<int, Vs>{}), matched = true) : false), ...);
    return matched;
}

} // namespace sybila::kernels::core
