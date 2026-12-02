#ifndef GUNDAM_CPU_DIAL_DESCRIPTOR_H
#define GUNDAM_CPU_DIAL_DESCRIPTOR_H

#include "EngineDescriptors.h"

#include <cstdint>
#include <limits>

namespace Backends {
  // The value evaluator reads the same fields as the generic evaluator.
  // Gradient-only metadata stays in the generic model when it is needed.
  struct CpuDialDescriptor {
    ResponseSmoothing<double> smoothing;
    double minResponse, maxResponse;
    std::uint32_t firstInput, inputCount, payloadOffset, payloadSize;
    std::uint32_t externalBlockIndex, externalWeightIndex, compositeProgram;
    std::uint32_t firstTableTerm, tableTermCount;
    BackendDialType type;
    bool allowExtrapolation, hasMinResponse, hasMaxResponse;

    [[nodiscard]] static bool canPack(const BackendDialDescriptor& dial_){
      constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
      return dial_.firstInput <= limit and dial_.inputCount <= limit - dial_.firstInput
          and dial_.payloadOffset <= limit and dial_.payloadSize <= limit
          and dial_.externalBlockIndex <= limit and dial_.externalWeightIndex <= limit
          and dial_.compositeProgram <= limit and dial_.firstTableTerm <= limit and dial_.tableTermCount <= limit;
    }

    explicit CpuDialDescriptor(const BackendDialDescriptor& dial_)
        : smoothing(dial_.smoothing), minResponse(dial_.minResponse), maxResponse(dial_.maxResponse),
          firstInput(dial_.firstInput), inputCount(dial_.inputCount),
          payloadOffset(dial_.payloadOffset), payloadSize(dial_.payloadSize),
          externalBlockIndex(dial_.externalBlockIndex), externalWeightIndex(dial_.externalWeightIndex),
          compositeProgram(dial_.compositeProgram), firstTableTerm(dial_.firstTableTerm), tableTermCount(dial_.tableTermCount),
          type(dial_.type), allowExtrapolation(dial_.allowExtrapolation),
          hasMinResponse(dial_.hasMinResponse), hasMaxResponse(dial_.hasMaxResponse) {}
  };
  static_assert(sizeof(CpuDialDescriptor) < sizeof(BackendDialDescriptor));
}

#endif
