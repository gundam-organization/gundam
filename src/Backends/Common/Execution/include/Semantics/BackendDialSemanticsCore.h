#ifndef GUNDAM_BACKEND_DIAL_SEMANTICS_CORE_H
#define GUNDAM_BACKEND_DIAL_SEMANTICS_CORE_H

#include "Semantics/BackendSemanticsQualifiers.h"

#include "EngineDescriptors.h"

#include "CalculateCompactSpline.h"
#include "CalculateGeneralSpline.h"
#include "CalculateGraph.h"
#include "CalculateMonotonicSpline.h"
#include "CalculateUniformSpline.h"
// The Calculate headers establish CUDA qualifiers before SharedSplineCommon.
#include "DeviceMath/SharedSurface.h"

#include <cstddef>
#include <cstdint>
#include <cmath>

namespace Backends::Semantics {

  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double clampValue(double value_, double low_, double high_) {
    return value_ < low_ ? low_ : (value_ > high_ ? high_ : value_);
  }

  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double transformDialInput(const BackendDialInputDescriptor& inputRef_, double rawValue_) {
    if( not inputRef_.useMirror ){ return rawValue_; }

    double transformed = ::fabs(::fmod(
        rawValue_ - inputRef_.mirrorMin,
        2 * inputRef_.mirrorRange
    ));

    if( transformed > inputRef_.mirrorRange ){
      transformed -= 2 * inputRef_.mirrorRange;
      transformed = -transformed;
    }

    return transformed + inputRef_.mirrorMin;
  }

  template<typename Dial>
  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double clampDialResponse(const Dial& dialRef_, double response_) {
    if( dialRef_.hasMinResponse and response_ < dialRef_.minResponse ){
      return processLowerResponse(response_, dialRef_.minResponse, dialRef_.smoothing);
    }
    if( dialRef_.hasMaxResponse and response_ > dialRef_.maxResponse ){
      return processUpperResponse(response_, dialRef_.maxResponse, dialRef_.smoothing);
    }
    return response_;
  }

  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double loadParameterValue(const BackendDialInputDescriptor& inputRef_, const double* parameterValues_) {
    GUNDAM_BACKEND_SEMANTICS_ASSERT(parameterValues_ != nullptr);
    GUNDAM_BACKEND_SEMANTICS_ASSERT(inputRef_.source.value == DialInputSource::Parameter);
    return parameterValues_[inputRef_.parameterIndex];
  }

  template<typename Dial>
  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  const double* getDialPayload(const double* dialPayloads_, const Dial& dialRef_) {
    GUNDAM_BACKEND_SEMANTICS_ASSERT(dialPayloads_ != nullptr or dialRef_.payloadSize == 0);
    return dialPayloads_ + dialRef_.payloadOffset;
  }

  template<typename Dial>
  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double evalDialResponseFromInput(const Dial& dialRef_,
                                   double inputValue_,
                                   const double* payload_) {
    switch( dialRef_.type ){
      case BackendDialType::Formula:
      case BackendDialType::Composite:
      case BackendDialType::Bilinear:
      case BackendDialType::Bicubic:
      case BackendDialType::Tabulated:
      case BackendDialType::Kriged:
      case BackendDialType::ExternalWeight:
        GUNDAM_BACKEND_SEMANTICS_ASSERT(false);
        return 1.;

      case BackendDialType::Norm:
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.inputCount == 1);
        return clampDialResponse(dialRef_, inputValue_);

      case BackendDialType::Shift:
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 1);
        return clampDialResponse(dialRef_, payload_[0]);

      case BackendDialType::CompactSpline: {
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 3);
        double x = inputValue_;
        if( not dialRef_.allowExtrapolation ){
          x = clampValue(x, payload_[0], payload_[0] + payload_[1] * double(dialRef_.payloadSize - 3));
        }
        return clampDialResponse(dialRef_, CalculateCompactSpline(x, -1E20, 1E20, payload_, int(dialRef_.payloadSize - 2)));
      }

      case BackendDialType::UniformSpline: {
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 4);
        double x = inputValue_;
        if( not dialRef_.allowExtrapolation ){
          x = clampValue(x, payload_[0], payload_[0] + payload_[1] * double((dialRef_.payloadSize - 2) / 2 - 1));
        }
        return clampDialResponse(dialRef_, CalculateUniformSpline(x, -1E20, 1E20, payload_, int(dialRef_.payloadSize)));
      }

      case BackendDialType::MonotonicSpline: {
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 3);
        double x = inputValue_;
        if( not dialRef_.allowExtrapolation ){
          x = clampValue(x, payload_[0], payload_[0] + payload_[1] * double(dialRef_.payloadSize - 3));
        }
        return clampDialResponse(dialRef_, CalculateMonotonicSpline(x, -1E20, 1E20, payload_, int(dialRef_.payloadSize - 2)));
      }

      case BackendDialType::GeneralSpline: {
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 5);
        double x = inputValue_;
        if( not dialRef_.allowExtrapolation ){
          x = clampValue(x, payload_[0], payload_[0] + payload_[1] * double((dialRef_.payloadSize - 2) / 3 - 1));
        }
        return clampDialResponse(dialRef_, CalculateGeneralSpline(x, -1E20, 1E20, payload_, int(dialRef_.payloadSize)));
      }

      case BackendDialType::Graph: {
        GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.payloadSize >= 2);
        double x = inputValue_;
        if( not dialRef_.allowExtrapolation ){
          x = clampValue(x, payload_[1], payload_[dialRef_.payloadSize - 1]);
        }
        return clampDialResponse(dialRef_, CalculateGraph(x, -1E20, 1E20, payload_, int(dialRef_.payloadSize)));
      }
    }

    GUNDAM_BACKEND_SEMANTICS_ASSERT(false);
    return 1.;
  }

  template<typename Dial>
  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double evalDialResponse(const Dial& dialRef_,
                          const BackendDialInputDescriptor* dialInputs_,
                          const double* dialPayloads_,
                          const double* parameterValues_) {
    GUNDAM_BACKEND_SEMANTICS_ASSERT(dialInputs_ != nullptr or dialRef_.inputCount == 0);
    const double* payload = getDialPayload(dialPayloads_, dialRef_);

    if( dialRef_.type == BackendDialType::Shift ){
      return evalDialResponseFromInput(dialRef_, 0., payload);
    }

    GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.inputCount >= 1);
    const auto& inputRef = dialInputs_[dialRef_.firstInput];
    const double inputValue = transformDialInput(inputRef, loadParameterValue(inputRef, parameterValues_));
    if( dialRef_.type == BackendDialType::Bilinear or dialRef_.type == BackendDialType::Bicubic ){
      GUNDAM_BACKEND_SEMANTICS_ASSERT(dialRef_.inputCount == 2);
      const auto& secondInput = dialInputs_[dialRef_.firstInput + 1];
      const double y = transformDialInput(secondInput, loadParameterValue(secondInput, parameterValues_));
      return clampDialResponse(dialRef_, GundamDeviceMath::EvaluateSurface(
          inputValue, y, payload, dialRef_.type == BackendDialType::Bicubic, dialRef_.allowExtrapolation));
    }
    return evalDialResponseFromInput(dialRef_, inputValue, payload);
  }

  GUNDAM_BACKEND_FORCE_INLINE GUNDAM_BACKEND_HOST_DEVICE
  double evalEventWeight(const BackendEventWeightDescriptor& eventRef_,
                         const std::uint32_t* eventDialIndices_,
                         const BackendDialDescriptor* dials_,
                         const BackendDialInputDescriptor* dialInputs_,
                         const double* dialPayloads_,
                         const double* parameterValues_) {
    GUNDAM_BACKEND_SEMANTICS_ASSERT(eventDialIndices_ != nullptr or eventRef_.dialCount == 0);
    GUNDAM_BACKEND_SEMANTICS_ASSERT(dials_ != nullptr or eventRef_.dialCount == 0);

    double weight = eventRef_.baseWeight;
    for( std::size_t iDial = 0 ; iDial < eventRef_.dialCount ; iDial++ ){
      const auto& dialRef = dials_[eventDialIndices_[eventRef_.firstDial + iDial]];
      weight *= evalDialResponse(dialRef, dialInputs_, dialPayloads_, parameterValues_);
    }
    return weight;
  }

}

#endif // GUNDAM_BACKEND_DIAL_SEMANTICS_CORE_H
