#include "DevicePropagationModel.h"
#include "DeviceAdditiveResponse.h"
#include "DialProgramValidation.h"
#include "ResponseSmoothingPacking.h"
#include "Semantics/BackendDialSemantics.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {
  // The packed Metal ABI stores only 32-bit words. Template identity includes
  // exact packed floating-point bits, including signed zero and NaN settings.
  static_assert(sizeof(Backends::DeviceCompositeProgram) == 4 * sizeof(Backends::DeviceIndex));
  static_assert(sizeof(Backends::DeviceCompositeInstruction) == 37 * sizeof(Backends::DeviceIndex));
  static_assert(sizeof(Backends::DeviceProgramInput) == 9 * sizeof(Backends::DeviceIndex));

  Backends::DeviceIndex index(std::size_t value_) {
    if( value_ >= std::numeric_limits<Backends::DeviceIndex>::max() ){
      throw std::runtime_error("Device propagation exceeds the 32-bit indexing limit.");
    }
    return Backends::DeviceIndex(value_);
  }
  Backends::DeviceIndex floatBits(const float& value_) {
    Backends::DeviceIndex bits;
    static_assert(sizeof(bits) == sizeof(value_));
    std::memcpy(&bits, &value_, sizeof(bits));
    return bits;
  }
  Backends::ObservableScalar scalar(double value_) {
    float result = float(value_);
    if( std::isfinite(value_) and not std::isfinite(result) ){
      throw std::runtime_error("Observable propagation value exceeds device float range.");
    }
    return Backends::ObservableScalar(value_);
  }
  std::size_t contributionBound(const Backends::BinningGeometry& layout_, const Backends::BinningIndex& index_) {
    if( not layout_.isSmoothed ){ return 1; }
    std::size_t largest{0};
    auto dimension = layout_.variableNames.size();
    auto bounds = index_.getBinBounds();
    for( auto& bound : bounds ){
      bound.lower = std::nextafter(float(bound.lower), -std::numeric_limits<float>::infinity());
      bound.upper = std::nextafter(float(bound.upper), std::numeric_limits<float>::infinity());
    }
    if( dimension == 1 or dimension == 2 ){
      // An overlap is maximal at some lower endpoint on each axis. Sweep the
      // second axis among boxes covering each first-axis lower endpoint.
      std::vector<std::pair<float, bool>> edges;
      edges.reserve(2 * layout_.bins.size());
      for( std::size_t a = 0; a < layout_.bins.size(); ++a ){
        edges.clear();
        const auto start = bounds[a * dimension].lower;
        std::size_t active{0};
        for( std::size_t b = 0; b < layout_.bins.size(); ++b ){
          const auto& first = bounds[b * dimension];
          if( start < first.lower or start > first.upper ){ continue; }
          if( dimension == 1 ){ ++active; }
          else{
            const auto& second = bounds[b * dimension + 1];
            edges.emplace_back(second.lower, false);
            edges.emplace_back(second.upper, true);
          }
        }
        std::sort(edges.begin(), edges.end()); // Open before closing at equal bounds.
        for( const auto& edge : edges ){
          if( edge.second ){ --active; }
          else{ largest = std::max(largest, ++active); }
        }
        largest = std::max(largest, active);
      }
      return largest + 1;
    }
    // Supports sharing a point necessarily intersect pairwise. Maximum degree
    // gives a conservative capacity without a dense event x bin allocation.
    for( std::size_t a = 0; a < layout_.bins.size(); ++a ){
      std::size_t count{0};
      for( std::size_t b = 0; b < layout_.bins.size(); ++b ){
        bool intersects{true};
        for( std::size_t axis = 0; axis < dimension; ++axis ){
          const auto& first = bounds[a * dimension + axis];
          const auto& second = bounds[b * dimension + axis];
          if( first.upper < second.lower or second.upper < first.lower ){ intersects = false; break; }
        }
        count += intersects;
      }
      largest = std::max(largest, count);
    }
    return largest + 1; // Includes the fraction outside the domain.
  }
}

void Backends::DevicePropagationModel::build(
    const PropagationView& model_, const std::function<void(Section)>& emit_) {
  *this = DevicePropagationModel();
  const auto sourceOffset = std::size_t(model_.totalBins) + model_.samples.size();
  histogramBins = index(DeviceAdditiveResponse::momentCount(model_, sourceOffset));
  const auto emit = [&](Section section_){ if( emit_ ){ emit_(section_); } };
  validateCompositePrograms(model_);
  auto outputs = packCompositeOutputs(model_);
  compositeOutputRanges = std::move(outputs.ranges);
  compositeOutputs = std::move(outputs.outputs);
  for( const auto& program : model_.formulaPrograms ){
    program.validate();
    formulaPrograms.push_back({index(formulaInstructions.size()), index(program.instructions.size()),
                               index(formulaConstants.size()), index(program.inputCount), index(program.stackSize)});
    formulaInstructions.insert(formulaInstructions.end(), program.instructions.begin(), program.instructions.end());
    for( double value : program.constants ){ formulaConstants.push_back(scalar(value)); }
  }
  auto packDial = [&](const BackendDialDescriptor& dial_) {
    DevicePropagationDial packed{};
    packed.type = DeviceIndex(dial_.type);
    packed.payloadOffset = index(dial_.payloadOffset);
    packed.payloadSize = index(dial_.payloadSize);
    packed.allowExtrapolation = dial_.allowExtrapolation;
    packResponseLimits(dial_, packed, scalar);
    return packed;
  };
  auto packInput = [&](const BackendDialInputDescriptor& input_, bool scratch_) {
    return DeviceProgramInput{scratch_ ? ProgramInputSource::Scratch : ProgramInputSource::Parameter, index(input_.parameterIndex),
                              DeviceIndex(input_.useMirror), {}, scalar(input_.mirrorMin), scalar(input_.mirrorRange)};
  };
  auto packFormula = [&](const BackendDialDescriptor& dial_, DevicePropagationDial& packed_, bool composite_) {
    packed_.programIndex = index(dial_.formulaProgramIndex);
    packed_.firstProgramInput = index(programInputs.size());
    const auto& inputs = composite_ ? model_.compositeInputs : model_.dialInputs;
    for( std::size_t i = 0; i < model_.formulaPrograms.at(dial_.formulaProgramIndex).inputCount; ++i ){
      const auto& binding = model_.formulaInputs.at(dial_.firstFormulaInput + i);
      if( binding.parameterIndex < 0 ){ programInputs.push_back({ProgramInputSource::Constant, 0, 0, scalar(binding.constant), {}, {}}); }
      else{ programInputs.push_back(packInput(inputs.at(dial_.firstInput + binding.parameterIndex), composite_)); }
    }
  };
  struct CompositeInstance {
    DeviceIndex program;
    DeviceIndex firstBinding;
    std::size_t stackSize;
  };
  std::vector<CompositeInstance> compositeInstances;
  compositeInstances.reserve(model_.compositePrograms.size());
  compositeBindings.reserve(model_.compositeInstructions.size());
  std::unordered_map<std::string, DeviceIndex> templates;
  for( const auto& program : model_.compositePrograms ){
    const auto firstInstruction = compositeInstructions.size();
    const auto firstInput = programInputs.size();
    const auto firstBinding = compositeBindings.size();
    compositeBindings.resize(firstBinding + program.instructionCount);
    std::size_t stackSize{0};
    for( std::size_t i = 0; i < program.instructionCount; ++i ){
      const auto& source = model_.compositeInstructions[program.firstInstruction + i];
      DeviceCompositeInstruction packed{};
      packed.dial = packDial(source.dial);
      compositeBindings[firstBinding + i] = packed.dial.payloadOffset;
      packed.dial.payloadOffset = 0;
      packed.firstInput = index(programInputs.size() - firstInput);
      packed.inputCount = index(source.dial.inputCount);
      packed.inputMin = scalar(source.inputMin);
      packed.inputMax = scalar(source.inputMax);
      if( source.dial.type == BackendDialType::Formula ){
        packFormula(source.dial, packed.dial, true);
        for( auto j = packed.dial.firstProgramInput; j < programInputs.size(); ++j ){
          auto& input = programInputs[j];
          if( input.source != ProgramInputSource::Constant ){ continue; }
          input.source = ProgramInputSource::InstanceConstant;
          input.index = index(compositeBindings.size() - firstBinding);
          compositeBindings.push_back(floatBits(input.value.high));
          compositeBindings.push_back(floatBits(input.value.low));
          input.value = {};
        }
        packed.dial.firstProgramInput = packed.firstInput;
        stackSize = std::max(stackSize, model_.formulaPrograms[source.dial.formulaProgramIndex].stackSize);
      }
      else{
        for( std::size_t j = 0; j < source.dial.inputCount; ++j ){
          programInputs.push_back(packInput(model_.compositeInputs[source.dial.firstInput + j], true));
        }
      }
      compositeInstructions.push_back(packed);
    }
    DeviceCompositeProgram descriptor{0, index(program.instructionCount),
                                       index(program.inputCount), index(program.outputSlot)};
    std::string key(reinterpret_cast<const char*>(&descriptor), sizeof(descriptor));
    if( program.instructionCount != 0 ){
      key.append(reinterpret_cast<const char*>(compositeInstructions.data() + firstInstruction),
                 program.instructionCount * sizeof(DeviceCompositeInstruction));
    }
    if( programInputs.size() != firstInput ){
      key.append(reinterpret_cast<const char*>(programInputs.data() + firstInput),
                 (programInputs.size() - firstInput) * sizeof(DeviceProgramInput));
    }
    const auto result = templates.try_emplace(std::move(key), index(compositePrograms.size()));
    if( result.second ){
      descriptor.firstInstruction = index(firstInstruction);
      compositePrograms.push_back(descriptor);
      for( auto i = firstInstruction; i < compositeInstructions.size(); ++i ){
        auto& instruction = compositeInstructions[i];
        instruction.firstInput = index(firstInput + instruction.firstInput);
        if( BackendDialType(instruction.dial.type) == BackendDialType::Formula ){
          instruction.dial.firstProgramInput = instruction.firstInput;
        }
      }
    }
    else{
      compositeInstructions.resize(firstInstruction);
      programInputs.resize(firstInput);
    }
    compositeInstances.push_back({result.first->second, index(firstBinding), stackSize});
  }
  decltype(templates){}.swap(templates);
  index(compositeBindings.size());
  std::size_t payloadCount = model_.dialPayloads.size();
  const bool hasInputRanges = std::any_of(model_.dials.begin(), model_.dials.end(), [](const auto& dial_){
    return dial_.type == BackendDialType::Bilinear or dial_.type == BackendDialType::Bicubic
        or dial_.type == BackendDialType::Composite;
  });
  if( hasInputRanges ){ dialInputRanges.reserve(model_.dials.size()); }
  dials.reserve(model_.dials.size());
  for( const auto& dial : model_.dials ){
    const auto outputRange = compositeOutputRanges.empty() ? DeviceCompositeOutputRange{} : compositeOutputRanges[dials.size()];
    const bool followsComposite = outputRange.first != DeviceIndex(-1) and outputRange.count == 0;
    Semantics::validateSurfaceDial(model_, dial);
    validateFormulaDial(model_, dial);
    DevicePropagationDial packed = packDial(dial);
    const bool surface = dial.type == BackendDialType::Bilinear or dial.type == BackendDialType::Bicubic;
    const bool composite = dial.type == BackendDialType::Composite;
    const bool formula = dial.type == BackendDialType::Formula;
    DeviceDialInputRange range{index(dialInputs.size()), index(dial.inputCount)};
    for( std::size_t i = 0; i < dial.inputCount and dial.type != BackendDialType::ExternalWeight; ++i ){
      const auto& input = model_.dialInputs.at(dial.firstInput + i);
      if( input.source != DialInputSource::Parameter ){
        throw std::runtime_error("Event-variable dial inputs require an event-context evaluator.");
      }
      if( input.parameterIndex >= model_.parameterCount ){ throw std::runtime_error("Dial parameter input is out of range."); }
      if( surface or (composite and not followsComposite) ){
        dialInputs.push_back({DeviceIndex(DialInputSource::Parameter), index(input.parameterIndex), DeviceIndex(input.useMirror),
                              scalar(input.mirrorMin), scalar(input.mirrorRange)});
      }
    }
    if( hasInputRanges ){ dialInputRanges.push_back((surface or (composite and not followsComposite)) ? range : DeviceDialInputRange{0, 0}); }
    if( formula or composite ){
      std::size_t scratchSize{0};
      packed.scratchOffset = index(programScratchSize);
      if( formula ){
        packFormula(dial, packed, false);
        scratchSize = model_.formulaPrograms[dial.formulaProgramIndex].stackSize;
      }
      else{
        const auto& instance = compositeInstances[dial.compositeProgram];
        packed.programIndex = instance.program;
        // Composite roots use this offset for the instance binding words.
        packed.firstProgramInput = instance.firstBinding;
        const auto& program = model_.compositePrograms[dial.compositeProgram];
        packed.stackOffset = index(program.scratchSize());
        if( not followsComposite ){ scratchSize = program.scratchSize() + instance.stackSize; }
      }
      programScratchSize = index(programScratchSize + scratchSize);
    }
    else if( isTableDial(dial.type) ){
      Semantics::validateTableDial(model_, dial);
      packed.externalIndex = index(model_.externalWeightBlocks.at(dial.externalBlockIndex).offset);
      packed.payloadOffset = index(payloadCount);
      packed.payloadSize = index(2*dial.tableTermCount);
      payloadCount += packed.payloadSize;
    }
    else if( dial.type == BackendDialType::ExternalWeight ){
      const auto& block = model_.externalWeightBlocks.at(dial.externalBlockIndex);
      if( dial.externalWeightIndex >= block.count ){ throw std::runtime_error("Invalid external observable dial index."); }
      packed.externalIndex = index(block.offset + dial.externalWeightIndex);
    }
    else if( dial.type != BackendDialType::Shift and not surface ){
      if( dial.inputCount != 1 ){ throw std::runtime_error("Device observable dials require exactly one parameter input."); }
      const auto& input = model_.dialInputs.at(dial.firstInput);
      packed.parameterIndex = index(input.parameterIndex);
      packed.useMirror = input.useMirror;
      packed.mirrorMin = scalar(input.mirrorMin);
      packed.mirrorRange = scalar(input.mirrorRange);
    }
    dials.push_back(packed);
  }
  emit(Section::Dials);

  // Table terms are appended in dial order. Descriptor offsets are computed
  // above so the large descriptor and payload arrays can be packed separately.
  payloads.reserve(payloadCount);
  for( double value : model_.dialPayloads ){ payloads.push_back(scalar(value)); }
  if( payloadCount != payloads.size() ){
    for( const auto& dial : model_.dials ){
      if( not isTableDial(dial.type) ){ continue; }
      for( std::size_t j = 0; j < dial.tableTermCount; ++j ){
        const auto& term = model_.tableTerms.at(dial.firstTableTerm+j);
        payloads.push_back(scalar(double(index(term.index))));
        payloads.push_back(scalar(term.coefficient));
      }
    }
  }
  emit(Section::Payloads);

  variables.reserve(model_.variableValues.size());
  for( double value : model_.variableValues ){ variables.push_back(scalar(value)); }
  emit(Section::Variables);

  weightDialIndices = model_.eventDialIndices;
  variableDialIndices = model_.variableDialIndices;
  emit(Section::DialIndices);

  for( const auto& response : model_.variableResponses ){
    variableResponses.push_back({index(response.variableIndex), scalar(response.referenceValue),
      response.overrideDial == std::size_t(-1) ? DeviceIndex(-1) : index(response.overrideDial),
      index(response.firstMultiplyDial), index(response.multiplyDialCount), index(response.firstAddDial), index(response.addDialCount)});
  }
  emit(Section::Targets);

  reusableBins.assign(histogramBins, DeviceIndex(-1));
  std::vector<std::size_t> capacities;
  for( const auto& sample : model_.samples ){
    const auto& layout = sample.binning;
    BinningIndex search;
    search.build(layout);
    capacities.push_back(contributionBound(layout, search));
    DeviceBinningSample packed{index(sample.binOffset), index(sample.binCount), index(nodes.size()),
      index(search.getNodes().size()), index(layout.variableNames.size()), DeviceIndex(layout.isSmoothed),
      DeviceIndex(sample.useDynamicBinning), DeviceIndex(sample.readHostVariables), index(model_.totalBins + samples.size())};
    std::size_t binOffset = bins.size();
    for( const auto& bin : layout.bins ){
      bins.push_back({bin.binIndex, index(intervals.size()), index(bin.intervalCount), index(bins.size() - binOffset)});
      for( std::size_t i = bin.firstInterval; i < bin.firstInterval + bin.intervalCount; ++i ){
        const auto& interval = layout.intervals.at(i);
        auto lower = scalar(interval.lowerBound), upper = scalar(interval.upperBound);
        auto lowerWidth = scalar(interval.lowerInverseWidth), upperWidth = scalar(interval.upperInverseWidth);
        if( (interval.lowerBound != interval.upperBound and lower == upper)
            or (interval.lowerBound == interval.upperBound and (double(lower.high) + lower.low) != interval.lowerBound)
            or (interval.lowerInverseWidth != 0 and (lowerWidth == ObservableScalar(0.f) or upperWidth == ObservableScalar(0.f))) ){
          throw std::runtime_error("Bin geometry cannot be represented with compensated observable precision.");
        }
        intervals.push_back({index(interval.variableIndex), lower, upper, lowerWidth, upperWidth});
      }
    }
    if( sample.useDynamicBinning and not layout.isSmoothed ){
      auto positions = search.buildReusableBinPositions(layout, sample.binCount);
      for( std::size_t bin = 0; bin < positions.size(); ++bin ){
        if( positions[bin] != std::size_t(-1) ){
          reusableBins.at(sample.binOffset + bin) = index(binOffset + positions[bin]);
        }
      }
    }
    std::size_t nodeOffset = nodes.size(), boundOffset = bounds.size(), positionOffset = nodeBins.size();
    for( auto position : search.getBinPositions() ){ nodeBins.push_back(index(binOffset + position)); }
    for( const auto& bound : search.getNodeBounds() ){
      bounds.push_back({std::nextafter(float(scalar(bound.lower)), -std::numeric_limits<float>::infinity()),
                        std::nextafter(float(scalar(bound.upper)), std::numeric_limits<float>::infinity())});
    }
    for( const auto& node : search.getNodes() ){
      nodes.push_back({index(boundOffset + (nodes.size() - nodeOffset) * layout.variableNames.size()),
                       index(positionOffset + node.first), node.left < 0 ? index(node.count) : 0, 0});
    }
    std::function<void(int, std::size_t)> setSkip = [&](int node_, std::size_t skip_){
      nodes[nodeOffset + node_].skip = index(skip_);
      const auto& node = search.getNodes()[node_];
      if( node.left >= 0 ){
        setSkip(node.left, nodeOffset + node.right);
        setSkip(node.right, skip_);
      }
    };
    if( not search.getNodes().empty() ){ setSkip(0, nodes.size()); }
    samples.push_back(packed);
  }
  // Fixed-bin standalone views need not carry SampleView bindings.
  samples.push_back({0, index(model_.totalBins), 0, 0, 0, 0, 0, 0, 0});
  emit(Section::Binning);

  events.reserve(model_.events.size());
  for( const auto& event : model_.events ){
    if( event.additiveResponseSource >= 0 and
        std::size_t(event.additiveResponseSource) >= model_.additiveResponseSources.size() ){
      throw std::runtime_error("Invalid Metal Additive RF source index.");
    }
    std::size_t sample = event.samplePosition < model_.samples.size() ? event.samplePosition : model_.samples.size();
    std::size_t capacity = sample < capacities.size() ? capacities[sample] : 1;
    DevicePropagationEvent packed{index(model_.eventWeights.at(event.resultIndex).firstDial), index(model_.eventWeights.at(event.resultIndex).dialCount), index(event.firstVariable),
      index(event.variableCount), index(event.firstVariableResponse), index(event.variableResponseCount), index(sample),
      contributionCapacity, index(capacity), sample == model_.samples.size() ? event.globalBinIndex : event.binIndex,
      event.additiveResponseSource < 0 ? -1 : int(sourceOffset) + event.additiveResponseSource,
      scalar(model_.eventWeights.at(event.resultIndex).baseWeight)};
    contributionCapacity = index(std::size_t(contributionCapacity) + capacity);
    // Device outputs are indexed consistently with resultIndex on every backend.
    if( event.resultIndex != events.size() ){ throw std::runtime_error("Device propagation requires contiguous event result indices."); }
    events.push_back(packed);
  }
  histogramChunkCapacity = index(std::size_t(contributionCapacity) / 256 + histogramBins + 1);
  emit(Section::Events);
}
