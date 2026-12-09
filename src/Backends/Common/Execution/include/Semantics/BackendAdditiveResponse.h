#ifndef GUNDAM_BACKEND_ADDITIVE_RESPONSE_H
#define GUNDAM_BACKEND_ADDITIVE_RESPONSE_H
#ifndef __METAL_VERSION__
#include "Semantics/BackendDeviceGradient.h"
#define GUNDAM_ADDITIVE_DEVICE
#define GUNDAM_ADDITIVE_INLINE __device__ inline
#else
#define GUNDAM_ADDITIVE_DEVICE device
#define GUNDAM_ADDITIVE_INLINE inline
#endif

namespace Backends::AdditiveSemantics {
  template<typename S> struct DestinationMoments { S sum, square; };

  template<typename S> GUNDAM_ADDITIVE_INLINE DestinationMoments<S> gatherDestination(
      DeviceIndex bin_, DeviceIndex lane_, DeviceIndex width_,
      GUNDAM_ADDITIVE_DEVICE const DeviceIndex* offsets_,
      GUNDAM_ADDITIVE_DEVICE const DeviceIndex* indices_, GUNDAM_ADDITIVE_DEVICE const DeviceAdditiveEdge* edges_,
      GUNDAM_ADDITIVE_DEVICE const S* coefficients_, GUNDAM_ADDITIVE_DEVICE const S* sums_,
      GUNDAM_ADDITIVE_DEVICE const S* squares_) {
    DestinationMoments<S> moments{S(0), S(0)};
    const auto first = offsets_[bin_], end = offsets_[bin_ + 1];
    for( DeviceIndex i = lane_; i < end - first; ){
      const auto edge = indices_[first + i], source = edges_[edge].source;
      const S coefficient = coefficients_[edge];
      moments.sum += coefficient * sums_[source];
      moments.square += coefficient * coefficient * squares_[source];
      if( end - first - i <= width_ ){ break; }
      i += width_;
    }
    return moments;
  }

  template<typename S> GUNDAM_ADDITIVE_INLINE void pullbackSource(
      DeviceIndex index_, GUNDAM_ADDITIVE_DEVICE const DeviceIndex* offsets_,
      GUNDAM_ADDITIVE_DEVICE const DeviceAdditiveEdge* edges_, GUNDAM_ADDITIVE_DEVICE const S* coefficients_,
      GUNDAM_ADDITIVE_DEVICE const S* sums_, GUNDAM_ADDITIVE_DEVICE const S* squares_,
      GUNDAM_ADDITIVE_DEVICE const GradientSemantics::DialEvaluation<S>* scales_,
      GUNDAM_ADDITIVE_DEVICE GradientSemantics::DialEvaluation<S>* sourceScales_,
      GUNDAM_ADDITIVE_DEVICE S* coefficientAdjoints_) {
    const auto first = offsets_[index_], end = offsets_[index_+1];
    const auto source = edges_[first].source;
    const S sum = sums_[source], square = squares_[source];
    GradientSemantics::DialEvaluation<S> scale{S(0), S(0)};
    for( DeviceIndex i = first; i < end; ++i ){
      const auto destination = scales_[edges_[i].destination];
      const S coefficient = coefficients_[i];
      scale.value += destination.value * coefficient;
      scale.derivative += destination.derivative * coefficient * coefficient;
      coefficientAdjoints_[i] = destination.value * sum + destination.derivative * coefficient * square;
    }
    sourceScales_[index_] = scale;
  }
}
#undef GUNDAM_ADDITIVE_DEVICE
#undef GUNDAM_ADDITIVE_INLINE
#endif
