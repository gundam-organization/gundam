#include "CpuBackend.h"
#include "CpuFormulaProgram.h"
#include "GradientValidation.h"

#include "Semantics/BackendDialGradient.h"
#include "Semantics/BackendDialSemantics.h"
#include "Semantics/BackendLikelihood.h"
#include "CalculateBilinearInterpolation.h"
#include "CalculateBicubicSpline.h"

#include "Logger.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
  std::array<double, 2> surfaceGradient(const Backends::BackendDialDescriptor& dial_,
      const Backends::BackendDialInputDescriptor* inputs_, const double* data_, const double* parameters_) {
    const int nx = int(data_[0]), ny = int(data_[1]);
    const double* axes[]{data_ + 2, data_ + 2 + nx};
    const int sizes[]{nx, ny};
    double coordinates[2], factors[2]{1., 1.};
    for( int axis = 0; axis < 2; ++axis ){
      const auto& input = inputs_[axis];
      const double raw = parameters_[input.parameterIndex];
      coordinates[axis] = Backends::Semantics::transformDialInput(input, raw);
      if( input.useMirror ){
        const double folded = std::fmod(raw - input.mirrorMin, 2. * input.mirrorRange);
        factors[axis] = Backends::Semantics::mirrorSlopeFromFolded(folded,input.mirrorRange);
      }
      if( not dial_.allowExtrapolation ){
        const double low = axes[axis][0], high = axes[axis][sizes[axis] - 1];
        if( coordinates[axis] <= low or coordinates[axis] >= high ){ factors[axis] = 0.; }
        coordinates[axis] = std::max(low, std::min(high, coordinates[axis]));
      }
    }
    std::array<double, 2> gradient{};
    const auto* knots = axes[1] + ny;
    const double response = dial_.type == Backends::BackendDialType::Bilinear
        ? CalculateBilinearInterpolation(gradient.data(), coordinates[0], coordinates[1], -1E20, 1E20,
                                        knots, nx, ny, axes[0], nx, axes[1], ny)
        : CalculateBicubicSpline(gradient.data(), coordinates[0], coordinates[1], -1E20, 1E20,
                                knots, nx, ny, axes[0], nx, axes[1], ny);
    if( (dial_.hasMinResponse and response < dial_.minResponse)
        or (dial_.hasMaxResponse and response > dial_.maxResponse) ){ return {}; }
    for( int axis = 0; axis < 2; ++axis ){ gradient[axis] *= factors[axis]; }
    return gradient;
  }
  double mirrorSlope(const Backends::BackendDialInputDescriptor& input_, double raw_) {
    if( not input_.useMirror ){ return 1.; }
    const double folded = std::fmod(raw_ - input_.mirrorMin, 2. * input_.mirrorRange);
    return Backends::Semantics::mirrorSlopeFromFolded(folded,input_.mirrorRange);
  }

  struct DialGradient {
    double value{0.};
    std::vector<double> slopes;
  };

  // Forward differentiation of the formula bytecode. Zero tangents avoid
  // evaluating singular partials belonging to constant operands (e.g. x^2).
  double formulaSlope(const Backends::FormulaProgram& program_, const std::vector<double>& values_,
                      std::size_t input_) {
#define GUNDAM_FORMULA_GRADIENT_MATH NativeFormulaMath
#define GUNDAM_FORMULA_GRADIENT_INV_SQRT_PI (1./std::sqrt(std::acos(-1.)))
    using S = double;
    using namespace Backends;
    struct Dual { double value, slope; };
    std::vector<Dual> stack;
    for( const auto& instruction : program_.instructions ){
      const auto op = instruction.opcode;
      if( op == FormulaOpcode::LoadInput ){
        stack.push_back({values_.at(instruction.operand), instruction.operand == input_ ? 1. : 0.}); continue;
      }
      if( op == FormulaOpcode::LoadConstant ){
        stack.push_back({program_.constants.at(instruction.operand), 0.}); continue;
      }
      if( op == FormulaOpcode::Select ){
        const auto size = stack.size();
        const auto selected = stack[size - 3].value != 0. ? stack[size - 2] : stack[size - 1];
        stack.resize(size - 2); stack.back() = selected; continue;
      }
      if( op >= FormulaOpcode::Less and op <= FormulaOpcode::LogicalOr ){
        stack.back().slope = 0.;
        if( op != FormulaOpcode::LogicalNot ){ stack[stack.size() - 2].slope = 0.; }
      }
      auto& a = stack.back();
      const double x = a.value;
      double partial = 0.;
      bool unary = true;
      switch( op ){
#define GUNDAM_FORMULA_UNARY_GRADIENT(opcode, operation) \
        case FormulaOpcode::opcode: partial = operation; break;
#include "DeviceMath/SharedFormulaGradientOperations.h"
#undef GUNDAM_FORMULA_UNARY_GRADIENT
        default: unary = false;
      }
      if( unary ){
        a.slope = a.slope == 0. ? 0. : a.slope * partial;
        switch( op ){
#define GUNDAM_FORMULA_UNARY(opcode, operation) \
          case FormulaOpcode::opcode: a.value = NativeFormulaMath::operation(x); break;
#include "DeviceMath/SharedFormulaOperations.h"
#undef GUNDAM_FORMULA_UNARY
          default: throw std::runtime_error("Invalid formula gradient opcode");
        }
        continue;
      }
      const auto right = a;
      stack.pop_back();
      auto& left = stack.back();
      const double l = left.value, r = right.value;
      double dl = 0., dr = 0.;
      switch( op ){
#define GUNDAM_FORMULA_BINARY_GRADIENT(opcode, left, right) \
        case FormulaOpcode::opcode: dl = left; dr = right; break;
#include "DeviceMath/SharedFormulaGradientOperations.h"
#undef GUNDAM_FORMULA_BINARY_GRADIENT
        default: throw std::runtime_error("Invalid formula gradient opcode");
      }
      left.slope = (left.slope == 0. ? 0. : left.slope*dl) + (right.slope == 0. ? 0. : right.slope*dr);
      switch( op ){
#define GUNDAM_FORMULA_BINARY(opcode, operation) \
        case FormulaOpcode::opcode: left.value = NativeFormulaMath::operation(l, r); break;
#include "DeviceMath/SharedFormulaOperations.h"
#undef GUNDAM_FORMULA_BINARY
        default: throw std::runtime_error("Invalid formula gradient opcode");
      }
    }
#undef GUNDAM_FORMULA_GRADIENT_MATH
#undef GUNDAM_FORMULA_GRADIENT_INV_SQRT_PI
    return stack.back().slope;
  }

  DialGradient nodeGradient(const Backends::PropagationView& model_, const Backends::BackendDialDescriptor& dial_,
                            const Backends::BackendDialInputDescriptor* inputs_, const double* parameters_) {
    using namespace Backends;
    DialGradient result;
    result.slopes.resize(dial_.inputCount);
    const double* payload = dial_.payloadSize ? model_.dialPayloads.data() + dial_.payloadOffset : nullptr;
    if( dial_.type == BackendDialType::Formula ){
      const auto& program = model_.formulaPrograms.at(dial_.formulaProgramIndex);
      std::vector<double> values(program.inputCount), scratch(program.stackSize + program.inputCount);
      for( std::size_t i = 0; i < values.size(); ++i ){
        const auto& binding = model_.formulaInputs.at(dial_.firstFormulaInput + i);
        values[i] = binding.parameterIndex < 0 ? binding.constant : Semantics::transformDialInput(
            inputs_[binding.parameterIndex], parameters_[inputs_[binding.parameterIndex].parameterIndex]);
      }
      result.value = evaluateBoundFormula(program, [&](std::size_t i_){ return values[i_]; }, scratch.data());
      for( std::size_t i = 0; i < values.size(); ++i ){
        const int input = model_.formulaInputs[dial_.firstFormulaInput+i].parameterIndex;
        if( input >= 0 ){
          result.slopes[input] += formulaSlope(program, values, i)
              * mirrorSlope(inputs_[input], parameters_[inputs_[input].parameterIndex]);
        }
      }
    }
    else {
      auto local = dial_;
      local.firstInput = 0;
      local.hasMinResponse = local.hasMaxResponse = false;
      result.value = Semantics::evalDialResponse(local, inputs_, model_.dialPayloads.data(), parameters_);
      if( dial_.type == BackendDialType::Bilinear or dial_.type == BackendDialType::Bicubic ){
        const auto slopes = surfaceGradient(local, inputs_, payload, parameters_);
        result.slopes.assign(slopes.begin(), slopes.end());
      }
      else if( dial_.type != BackendDialType::Shift ){
        result.slopes[0] = Semantics::evalWeightDialGradient(local, inputs_[0], payload, parameters_[inputs_[0].parameterIndex]);
      }
    }
    const double responseSlope = Semantics::dialResponseSlope(dial_, result.value);
    for( auto& slope : result.slopes ){ slope = responseSlope == 0. ? 0. : slope * responseSlope; }
    result.value = Semantics::clampDialResponse(dial_, result.value);
    return result;
  }

  DialGradient compositeGradient(const Backends::PropagationView& model_, const Backends::BackendDialDescriptor& root_,
                                 const double* parameters_, const std::size_t* outputSlot_) {
    using namespace Backends;
    const auto& program = model_.compositePrograms.at(root_.compositeProgram);
    std::vector<double> values(program.scratchSize()), adjoints(program.scratchSize());
    std::vector<DialGradient> nodes;
    for( std::size_t i = 0; i < program.inputCount; ++i ){
      const auto& input = model_.dialInputs[root_.firstInput+i];
      values[i] = Semantics::transformDialInput(input, parameters_[input.parameterIndex]);
    }
    for( std::size_t i = 0; i < program.instructionCount; ++i ){
      const auto& dial = model_.compositeInstructions[program.firstInstruction+i].dial;
      nodes.push_back(nodeGradient(model_, dial, model_.compositeInputs.data()+dial.firstInput, values.data()));
      values[program.inputCount+i] = nodes.back().value;
    }
    const auto outputSlot = outputSlot_ == nullptr ? program.outputSlot : *outputSlot_;
    const double raw = values.at(outputSlot);
    adjoints[outputSlot] = Semantics::dialResponseSlope(root_, raw);
    for( std::size_t i = program.instructionCount; i-- > 0; ){
      const auto& dial = model_.compositeInstructions[program.firstInstruction+i].dial;
      const double scale = adjoints[program.inputCount+i];
      if( scale == 0. ){ continue; }
      for( std::size_t j = 0; j < dial.inputCount; ++j ){
        adjoints[model_.compositeInputs[dial.firstInput+j].parameterIndex] += scale*nodes[i].slopes[j];
      }
    }
    DialGradient result{Semantics::clampDialResponse(root_, raw), std::vector<double>(program.inputCount)};
    for( std::size_t i = 0; i < result.slopes.size(); ++i ){
      const auto& input = model_.dialInputs[root_.firstInput+i];
      result.slopes[i] = adjoints[i]*mirrorSlope(input, parameters_[input.parameterIndex]);
    }
    return result;
  }

  struct FractionGradient {
    int binIndex;
    double fraction;
    std::vector<double> slopes;
  };

  // Differentiate the same compact-support geometry used by propagation.
  // Strict selection coordinates are constant; moving them is rejected below.
  std::vector<FractionGradient> binningGradient(const Backends::BinningGeometry& layout_,
      const Backends::BinningIndex& index_, const double* values_, std::vector<std::size_t>& candidates_) {
    index_.findCandidates(values_, candidates_);
    std::vector<FractionGradient> rows;
    std::vector<double> factors, slopes, prefix;
    double total = 0.;
    std::size_t largest = 0;
    for( auto position : candidates_ ){
      const auto& bin = layout_.bins[position];
      factors.resize(bin.intervalCount); slopes.assign(bin.intervalCount, 0.);
      prefix.assign(bin.intervalCount+1, 1.);
      for( std::size_t j = 0; j < bin.intervalCount; ++j ){
        const auto& interval = layout_.intervals[bin.firstInterval+j];
        const double value = values_[interval.variableIndex];
        factors[j] = GundamBinningMath::intervalFraction(interval.lowerBound, interval.upperBound,
            interval.lowerInverseWidth, interval.upperInverseWidth, value);
        if( factors[j] > 0. and interval.lowerInverseWidth > 0. ){
          slopes[j] = GundamBinningMath::cumulativeKernelSlope((interval.lowerBound-value)*interval.lowerInverseWidth)*interval.lowerInverseWidth
              - GundamBinningMath::cumulativeKernelSlope((interval.upperBound-value)*interval.upperInverseWidth)*interval.upperInverseWidth;
        }
        prefix[j+1] = prefix[j]*factors[j];
      }
      if( prefix.back() == 0. ){ continue; }
      rows.push_back({bin.binIndex, prefix.back(), std::vector<double>(layout_.variableNames.size(), 0.)});
      auto& row = rows.back();
      double suffix = 1.;
      for( std::size_t j = bin.intervalCount; j-- > 0; ){
        row.slopes[layout_.intervals[bin.firstInterval+j].variableIndex] += prefix[j]*slopes[j]*suffix;
        suffix *= factors[j];
      }
      total += row.fraction;
      if( row.fraction > rows[largest].fraction ){ largest = rows.size()-1; }
    }
    // Propagation removes tiny excesses from the largest contribution. Apply
    // the same correction to its Jacobian; the outside remainder has no LLH.
    if( total > 1. and not rows.empty() ){
      rows[largest].fraction -= total-1.;
      for( std::size_t j = 0; j < layout_.variableNames.size(); ++j ){
        double sum = 0.;
        for( const auto& row : rows ){ sum += row.slopes[j]; }
        rows[largest].slopes[j] -= sum;
      }
    }
    return rows;
  }

}

void Backends::CpuBackend::validateLikelihoodGradient() const {
  LogThrowIf(not _isBuilt_, "CPU gradient requires a built backend.");
  const auto& model = _engineView_->propagation;
  LogThrowIf(not _compactDials_.empty()
          or (model.compositePrograms.empty() and not _nativePrograms_.compositeInstances.empty())
          or (model.formulaPrograms.empty() and not _nativePrograms_.formulaPrograms.empty()),
             "CPU gradient requires rebuilding the released dial programs.");
  if( _isGradientValidated_ ){ return; }
  validateGradientModel(*_engineView_);
  validateAdditiveGradient();
  _isGradientValidated_ = true;
}

std::vector<double> Backends::CpuBackend::getLikelihoodGradient(const PropagationToken& token_) {
  validateLikelihoodGradient();
  LogThrowIf(not isCurrentToken(token_), "Invalid CPU gradient propagation token.");
  LogThrowIf(not std::isfinite(getLikelihood(token_)), "Cannot differentiate a non-finite backend likelihood.");
  if( not _eventWeightsValid_ ){ materialize(token_, OutputRequest::EventWeights); }
  const auto& model = _engineView_->propagation;
  LogThrowIf(_lastParameterValues_.size() != model.parameterCount, "CPU gradient parameter snapshot is unavailable.");
  std::vector<double> predictionScales(model.totalBins, 0.), uncertaintyScales(model.totalBins, 0.);
  for( const auto& sample : _engineView_->likelihood.samples ){
    for( std::size_t i = 0; i < sample.dataSums.size(); ++i ){
      if( i < sample.ignoredBins.size() and sample.ignoredBins[i] ){ continue; }
      const auto bin = sample.binOffset + i;
      const double sigma = std::sqrt(_lastResult_.histSumSquares.at(bin));
      const auto profile = LikelihoodSemantics::evaluateGradient<LikelihoodSemantics::DoubleMath>(
          sample.dataSums[i], _lastResult_.histSums.at(bin), sigma, sample.portableOptions);
      LogThrowIf(not std::isfinite(profile.predictionGradient) or not std::isfinite(profile.uncertaintyGradient),
                 "Non-finite CPU backend bin gradient.");
      predictionScales.at(bin) = profile.predictionGradient;
      uncertaintyScales.at(bin) = sigma > 0. ? profile.uncertaintyGradient / sigma : 0.;
    }
  }
  const auto threadCount = _threadPool_.getNbThreads();
  std::vector<std::vector<double>> partials(threadCount, std::vector<double>(model.parameterCount, 0.));
  const auto sourceScales = calculateAdditiveGradient(predictionScales, uncertaintyScales, partials);
  // The resident responses are already available for static additive models.
  // Cache scalar derivatives by parameter; only the exceptional rows need
  // separate storage (e.g. the external oscillation Jacobian).
  const bool useScalarCache = not sourceScales.empty() and not _requiresEventBinning_
      and _allWeightResponsesCached_ and model.parameterCount + model.dials.size() < std::numeric_limits<std::uint32_t>::max();
  auto evaluateDial = [&](std::size_t i_, std::size_t& externalPosition_){
    const auto& dial = model.dials[i_];
    if( dial.type == BackendDialType::ExternalWeight or isTableDial(dial.type) ){
      const auto position = externalPosition_++;
      const double raw = _externalGradientResponses_.at(position);
      LogThrowIf(not _externalGradientPublished_.at(position),
                 "CPU external/table gradient is missing, non-finite or has invalid dimensions; publish it with propagation.");
      DialGradient row{Semantics::clampDialResponse(dial, raw), _externalDialGradients_[position]};
      const double responseSlope = Semantics::dialResponseSlope(dial, raw);
      for( std::size_t j = 0; j < dial.inputCount; ++j ){
        const auto& input = model.dialInputs[dial.firstInput+j];
        row.slopes[j] = responseSlope == 0. ? 0. : row.slopes[j] * responseSlope
            * mirrorSlope(input, _lastParameterValues_[input.parameterIndex]);
      }
      return row;
    }
    const auto* group = dial.type == BackendDialType::Composite ? getCompositeOutputGroup(dial.compositeProgram) : nullptr;
    const auto* outputSlot = group == nullptr ? nullptr
        : &model.compositeOutputSlots.at(group->firstSlot + i_ - group->firstDial);
    auto row = dial.type == BackendDialType::Composite
        ? compositeGradient(model, dial, _lastParameterValues_.data(), outputSlot)
        : nodeGradient(model, dial, model.dialInputs.data()+dial.firstInput, _lastParameterValues_.data());
    if( _isCachedDial_[i_] ){ row.value = _cachedDialResponses_[i_]; }
    return row;
  };

  std::vector<double> temporaryResponses;
  std::vector<std::vector<double>> derivatives;
  std::size_t externalPosition = 0;
  if( useScalarCache ){
    updateScalarGradient();
    derivatives.reserve(_specialGradientDials_.size());
    for( auto dial : _specialGradientDials_ ){
      derivatives.emplace_back(evaluateDial(dial, externalPosition).slopes);
    }
  }
  else{
    temporaryResponses.reserve(model.dials.size());
    derivatives.reserve(model.dials.size());
    for( std::size_t dial = 0; dial < model.dials.size(); ++dial ){
      auto row = evaluateDial(dial, externalPosition);
      temporaryResponses.push_back(row.value);
      derivatives.push_back(std::move(row.slopes));
    }
  }
  const auto& responses = useScalarCache ? _cachedDialResponses_ : temporaryResponses;
  std::vector<MomentGradient> slotScales;
  if( useScalarCache and not _additiveHistogramSlots_.empty() ){
    const auto sourceOffset = model.totalBins + model.samples.size();
    slotScales.resize(sourceOffset);
    for( int bin = 0; bin < model.totalBins; ++bin ){
      slotScales[bin] = {predictionScales[bin], uncertaintyScales[bin]};
    }
    slotScales.insert(slotScales.end(), sourceScales.begin(), sourceScales.end());
  }
  _threadPool_.runJob([&](int thread_){
    auto& sums = partials[thread_];
    std::vector<double> prefix, observableScales;
    std::vector<std::size_t> candidates;
    const auto addDial = [&](std::size_t index_, double scale_){
      if( scale_ == 0. ){ return; }
      auto derivativeIndex = index_;
      if( useScalarCache ){
        const auto& cached = _scalarGradients_[index_];
        if( cached.parameter < model.parameterCount ){
          sums[cached.parameter] += scale_ * cached.slope;
          return;
        }
        if( cached.parameter == std::numeric_limits<std::uint32_t>::max() ){ return; }
        derivativeIndex = cached.parameter - model.parameterCount;
      }
      const auto& dial = model.dials[index_];
      for( std::size_t j = 0; j < dial.inputCount; ++j ){
        sums[model.dialInputs[dial.firstInput+j].parameterIndex] += scale_*derivatives[derivativeIndex][j];
      }
    };
    auto addWeight = [&](std::size_t event_, double scale_){
      if( scale_ == 0. ){ return; }
      const auto& weight = model.eventWeights[event_];
      if( weight.dialCount == 0 ){ return; }
      if( prefix.size() <= weight.dialCount ){ prefix.resize(weight.dialCount + 1); }
      prefix[0] = 1.;
      const auto* indices = model.eventDialIndices.data() + weight.firstDial;
      for( std::size_t j = 0; j < weight.dialCount; ++j ){
        prefix[j+1] = prefix[j] * responses[indices[j]];
      }
      // A weight cap suppresses weight derivatives, but never migration.
      if( model.hasReweightCap and prefix[weight.dialCount] > model.maxReweight ){ return; }
      double suffix = 1.;
      const double scale = weight.baseWeight * scale_;
      for( std::size_t j = weight.dialCount; j-- > 0; ){
        const auto dial = indices[j];
        addDial(dial, scale * prefix[j] * suffix);
        suffix *= responses[dial];
      }
    };
    const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(thread_, threadCount, model.events.size());
    if( not slotScales.empty() ){
      const auto range = _weightRanges_.size() == std::size_t(threadCount)
          ? _weightRanges_[thread_] : EventRange{bounds.beginIndex, bounds.endIndex, 0};
      for( auto i = range.begin; i < range.end; ++i ){
        const auto slot = _additiveHistogramSlots_[i];
        if( slot == std::numeric_limits<std::uint32_t>::max() ){ continue; }
        const auto& scales = slotScales[slot];
        addWeight(i, scales.sum + _lastResult_.eventWeights[i] * scales.varianceTwice);
      }
      return;
    }
    for( auto i = bounds.beginIndex; i < bounds.endIndex; ++i ){
      const auto& event = model.events[i];
      const double eventWeight = _lastResult_.eventWeights[event.resultIndex];
      double weightScale = 0.;
      const bool smoothed = event.samplePosition < model.samples.size()
          and model.samples[event.samplePosition].binning.isSmoothed;
      if( event.additiveResponseSource >= 0 ){
        const auto& scales = sourceScales[event.additiveResponseSource];
        weightScale = scales.sum + eventWeight * scales.varianceTwice;
      }
      else if( smoothed ){
        const auto& sample = model.samples[event.samplePosition];
        observableScales.assign(sample.binning.variableNames.size(), 0.);
        const auto rows = binningGradient(sample.binning, _binningIndices_[event.samplePosition],
            _eventState_.variables.data()+event.firstVariable, candidates);
        for( const auto& row : rows ){
          if( row.binIndex < 0 ){ continue; }
          const auto bin = sample.binOffset+row.binIndex;
          const double scale = predictionScales[bin]+eventWeight*row.fraction*uncertaintyScales[bin];
          weightScale += scale*row.fraction;
          for( std::size_t j = 0; j < observableScales.size(); ++j ){
            observableScales[j] += scale*eventWeight*row.slopes[j];
          }
        }
        for( std::size_t j = 0; j < event.variableResponseCount; ++j ){
          const auto& target = model.variableResponses[event.firstVariableResponse+j];
          const auto column = target.variableIndex-event.firstVariable;
          if( column >= observableScales.size() ){ continue; }
          const double scale = observableScales[column];
          // (override or reference) * product(multipliers) + sum(additions).
          // Prefix/suffix products preserve zero and repeated multipliers.
          prefix.resize(target.multiplyDialCount+1);
          prefix[0] = target.overrideDial == std::size_t(-1) ? target.referenceValue : responses[target.overrideDial];
          for( std::size_t k = 0; k < target.multiplyDialCount; ++k ){
            prefix[k+1] = prefix[k]*responses[model.variableDialIndices[target.firstMultiplyDial+k]];
          }
          double suffix = 1.;
          for( std::size_t k = target.multiplyDialCount; k-- > 0; ){
            const auto dial = model.variableDialIndices[target.firstMultiplyDial+k];
            addDial(dial, scale*prefix[k]*suffix);
            suffix *= responses[dial];
          }
          if( target.overrideDial != std::size_t(-1) ){ addDial(target.overrideDial, scale*suffix); }
          for( std::size_t k = 0; k < target.addDialCount; ++k ){
            addDial(model.variableDialIndices[target.firstAddDial+k], scale);
          }
        }
      }
      else if( event.globalBinIndex >= 0 ){
        weightScale = predictionScales[event.globalBinIndex]+eventWeight*uncertaintyScales[event.globalBinIndex];
      }
      addWeight(event.resultIndex, weightScale);
    }
  });
  std::vector<double> gradient(model.parameterCount, 0.);
  for( const auto& partial : partials ){
    for( std::size_t i = 0; i < gradient.size(); ++i ){ gradient[i] += partial[i]; }
  }
  for( const auto value : gradient ){ LogThrowIf(not std::isfinite(value), "Non-finite CPU backend parameter gradient."); }
  return gradient;
}

void Backends::CpuBackend::updateScalarGradient() {
  const auto& model = _engineView_->propagation;
  const auto isScalar = [](BackendDialType type_){
    switch( type_ ){
      case BackendDialType::Norm: case BackendDialType::Graph:
      case BackendDialType::CompactSpline: case BackendDialType::UniformSpline:
      case BackendDialType::MonotonicSpline: case BackendDialType::GeneralSpline: return true;
      default: return false;
    }
  };
  if( _scalarGradients_.size() != model.dials.size() ){
    _scalarGradients_.resize(model.dials.size());
    _specialGradientDials_.clear();
    for( std::size_t i = 0; i < model.dials.size(); ++i ){
      const auto& dial = model.dials[i];
      if( isScalar(dial.type) ){
        _scalarGradients_[i].parameter = model.dialInputs[dial.firstInput].parameterIndex;
      }
      else if( dial.type != BackendDialType::Shift and (dial.inputCount != 0 or isPublishedWeightDial(dial)) ){
        _scalarGradients_[i].parameter = model.parameterCount + _specialGradientDials_.size();
        _specialGradientDials_.push_back(i);
      }
    }
  }

  const auto& parameters = _lastParameterValues_;
  std::vector<std::size_t> offsets(parameters.size() + 1);
  for( std::size_t p = 0; p < parameters.size(); ++p ){
    const bool changed = _lastScalarGradientParameterValues_.empty() or parameters[p] != _lastScalarGradientParameterValues_[p];
    offsets[p + 1] = offsets[p] + (changed ? _cachedDialsByParameter_[p].size() : 0);
  }
  if( offsets.back() == 0 ){ return; }
  const auto threads = _threadPool_.getNbThreads();
  _threadPool_.runJob([&](int thread_){
    const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(thread_, threads, offsets.back());
    for( std::size_t p = 0; p < parameters.size(); ++p ){
      const auto begin = std::max(offsets[p], bounds.beginIndex);
      const auto end = std::min(offsets[p+1], bounds.endIndex);
      for( auto i = begin; i < end; ++i ){
        const auto dialIndex = _cachedDialsByParameter_[p][i - offsets[p]];
        auto& gradient = _scalarGradients_[dialIndex];
        if( gradient.parameter >= model.parameterCount ){ continue; }
        const auto& dial = model.dials[dialIndex];
        const auto* payload = dial.payloadSize == 0 ? nullptr : model.dialPayloads.data() + dial.payloadOffset;
        // An unsupervised cached response is already the raw response.
        const auto* raw = dial.hasMinResponse or dial.hasMaxResponse ? nullptr : &_cachedDialResponses_[dialIndex];
        gradient.slope = Semantics::evalWeightDialGradient(
            dial, model.dialInputs[dial.firstInput], payload, parameters[p], raw);
      }
    }
  });
  _lastScalarGradientParameterValues_ = parameters;
}
