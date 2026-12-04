#ifndef GUNDAM_DIAL_PROGRAM_VALIDATION_H
#define GUNDAM_DIAL_PROGRAM_VALIDATION_H
#include "EngineView.h"
#include "Semantics/BackendDialSemantics.h"
#include <limits>
#include <stdexcept>
namespace Backends {
  struct PackedCompositeOutputs {
    std::vector<DeviceCompositeOutputRange> ranges;
    std::vector<DeviceCompositeOutput> outputs;

    [[nodiscard]] std::size_t slot(std::size_t dial_, std::size_t fallback_) const {
      if( ranges.empty() or ranges[dial_].first == DeviceIndex(-1) ){ return fallback_; }
      return outputs[ranges[dial_].first].slot;
    }
  };

  // Pack once per graph, keeping original indices for Metal and gradients,
  // or remapping to the CUDA value executor's sorted dial order.
  inline PackedCompositeOutputs packCompositeOutputs(const PropagationView& model_,
      const std::vector<DeviceIndex>& destinations_ = {}){
    PackedCompositeOutputs packed;
    if( model_.compositeOutputGroups.empty() ){ return packed; }
    const auto limit = std::numeric_limits<DeviceIndex>::max();
    if( model_.dials.size() >= limit or model_.compositeOutputSlots.size() >= limit
        or (not destinations_.empty() and destinations_.size() != model_.dials.size()) ){
      throw std::runtime_error("Invalid device composite output layout size.");
    }
    packed.ranges.resize(model_.dials.size());
    packed.outputs.reserve(model_.compositeOutputSlots.size());
    for( const auto& group : model_.compositeOutputGroups ){
      const auto& program = model_.compositePrograms.at(group.programIndex);
      if( group.outputCount == 0 or group.firstDial > model_.dials.size()
          or group.outputCount > model_.dials.size() - group.firstDial
          or group.firstSlot > model_.compositeOutputSlots.size()
          or group.outputCount > model_.compositeOutputSlots.size() - group.firstSlot
          or group.outputCount >= limit - packed.outputs.size() ){
        throw std::runtime_error("Invalid device composite output range.");
      }
      const auto& leader = model_.dials[group.firstDial];
      for( std::size_t i = 0; i < group.outputCount; ++i ){
        const auto original = group.firstDial + i;
        const auto& dial = model_.dials[original];
        const auto destination = destinations_.empty() ? original : destinations_[original];
        const auto slot = model_.compositeOutputSlots[group.firstSlot + i];
        auto& range = packed.ranges.at(destination);
        if( range.first != DeviceIndex(-1) or dial.type != BackendDialType::Composite
            or dial.compositeProgram != group.programIndex or dial.firstInput != leader.firstInput
            or dial.inputCount != leader.inputCount or slot < program.inputCount
            or slot >= program.scratchSize() or slot >= limit ){
          throw std::runtime_error("Invalid device composite output dial or scratch slot.");
        }
        range = {DeviceIndex(packed.outputs.size()), i == 0 ? DeviceIndex(group.outputCount) : DeviceIndex(0)};
        packed.outputs.push_back({DeviceIndex(destination), DeviceIndex(slot)});
      }
    }
    return packed;
  }

  inline void validateFormulaDial(const PropagationView& model_, const BackendDialDescriptor& dial_,
                                   std::size_t availableInputs_ = std::size_t(-1)) {
    if( dial_.type != BackendDialType::Formula ){ return; }
    if( availableInputs_ == std::size_t(-1) ){ availableInputs_ = model_.dialInputs.size(); }
    if( dial_.formulaProgramIndex >= model_.formulaPrograms.size()
        or dial_.firstInput > availableInputs_
        or dial_.inputCount > availableInputs_ - dial_.firstInput ){
      throw std::runtime_error("Invalid backend formula dial descriptor");
    }
    const auto count = model_.formulaPrograms[dial_.formulaProgramIndex].inputCount;
    if( dial_.firstFormulaInput > model_.formulaInputs.size()
        or count > model_.formulaInputs.size() - dial_.firstFormulaInput ){
      throw std::runtime_error("Invalid backend formula input range");
    }
    for( std::size_t i = 0; i < count; ++i ){
      const auto index = model_.formulaInputs[dial_.firstFormulaInput + i].parameterIndex;
      if( index < -1 or (index >= 0 and std::size_t(index) >= dial_.inputCount) ){
        throw std::runtime_error("Invalid backend formula input binding");
      }
    }
  }

  inline void validateCompositePrograms(const PropagationView& model_) {
    for( const auto& program : model_.compositePrograms ){
      if( program.firstInstruction > model_.compositeInstructions.size()
          or program.instructionCount > model_.compositeInstructions.size() - program.firstInstruction
          or program.instructionCount > std::size_t(-1) - program.inputCount
          or program.outputSlot >= program.scratchSize() ){
        throw std::runtime_error("Invalid backend composite program range.");
      }
      for( std::size_t i = 0; i < program.instructionCount; ++i ){
        const auto& dial = model_.compositeInstructions[program.firstInstruction + i].dial;
        const bool surface = dial.type == BackendDialType::Bilinear or dial.type == BackendDialType::Bicubic;
        std::size_t minimumPayload{0};
        switch( dial.type ){
          case BackendDialType::Norm: break;
          case BackendDialType::Formula: break;
          case BackendDialType::Shift: minimumPayload = 1; break;
          case BackendDialType::Graph: minimumPayload = 2; break;
          case BackendDialType::CompactSpline:
          case BackendDialType::MonotonicSpline: minimumPayload = 3; break;
          case BackendDialType::UniformSpline: minimumPayload = 4; break;
          case BackendDialType::GeneralSpline: minimumPayload = 5; break;
          case BackendDialType::Bilinear:
          case BackendDialType::Bicubic: minimumPayload = 10; break;
          default: throw std::runtime_error("Unsupported backend composite instruction type.");
        }
        if( dial.firstInput > model_.compositeInputs.size()
            or dial.inputCount > model_.compositeInputs.size() - dial.firstInput
            or (dial.type != BackendDialType::Shift and dial.type != BackendDialType::Formula
                and dial.inputCount != (surface ? 2u : 1u))
            or dial.payloadOffset > model_.dialPayloads.size()
            or dial.payloadSize > model_.dialPayloads.size() - dial.payloadOffset
            or dial.payloadSize < minimumPayload ){
          throw std::runtime_error("Invalid backend composite instruction layout.");
        }
        for( std::size_t j = 0; j < dial.inputCount; ++j ){
          const auto& input = model_.compositeInputs[dial.firstInput + j];
          if( input.source != DialInputSource::Parameter or input.parameterIndex >= program.inputCount + i ){
            throw std::runtime_error("backend composite inputs must reference earlier scratch slots.");
          }
        }
        Semantics::validateSurfaceDial(model_, dial, model_.compositeInputs.size());
        validateFormulaDial(model_, dial, model_.compositeInputs.size());
      }
    }
    for( const auto& dial : model_.dials ){
      if( dial.type != BackendDialType::Composite ){ continue; }
      if( dial.compositeProgram >= model_.compositePrograms.size()
          or dial.inputCount != model_.compositePrograms[dial.compositeProgram].inputCount
          or dial.firstInput > model_.dialInputs.size()
          or dial.inputCount > model_.dialInputs.size() - dial.firstInput ){
        throw std::runtime_error("Invalid backend composite root.");
      }
    }
  }

}
#endif
