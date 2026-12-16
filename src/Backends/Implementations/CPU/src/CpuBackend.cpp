#include "CpuBackend.h"
#include "CpuWeightKernels.h"
#include "CpuCompositeProgram.h"
#include "CpuFormulaProgram.h"
#include "DialDependencies.h"
#include "ProducerGradientPublications.h"

#include "Semantics/BackendHostPropagation.h"
#include "GundamGlobals.h"
#include "Logger.h"

#include <algorithm>
#include <map>
#include <array>
#include <cstring>
#include <unordered_map>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>

std::vector<std::pair<std::string, std::string>> Backends::CpuBackend::getMonitorColumns() const {
  const auto timing = getLastTimingSummary();
  auto formatTime = [](double seconds_){ return GenericToolbox::parseTimeUnit(seconds_*1E6); };
  return {
      {"Dial cache", formatTime(timing.cachedDialStageSeconds)},
      {"Event weights", formatTime(timing.eventWeightsStageSeconds)},
      {"histograms fill", formatTime(timing.histogramStageSeconds)},
      {"Stat LLH", formatTime(timing.likelihoodHostSeconds)},
  };
}

void Backends::CpuBackend::configureImpl() {
  _config_.clearFields();
  _config_.defineFields({{"profileOutputPath"}, {"profileSampleInterval"}, {"profileMaxSamples"},
                         {"weightScheduling"}, {"enableBinFactorization"}});
  _config_.checkConfiguration();
  _config_.fillValue(_profileOutputPath_, "profileOutputPath");
  _config_.fillValue(_profileSampleInterval_, "profileSampleInterval");
  _config_.fillValue(_profileMaxSamples_, "profileMaxSamples");
  _config_.fillEnum(_weightScheduling_, "weightScheduling");
  _config_.fillValue(_enableBinFactorization_, "enableBinFactorization");
  _residualHistogramsValid_ = false;
  LogThrowIf(_profileSampleInterval_ <= 0 or _profileMaxSamples_ <= 0,
             "CPU profiling interval and maximum sample count must be strictly positive.");
}

Backends::BackendCapabilities Backends::CpuBackend::getCapabilities() const {
  BackendCapabilities out;
  out.supportsCpu = true;
  out.supportsEventWeights = true;
  out.supportsHistograms = true;
  out.supportsLikelihood = true;
  out.supportsLikelihoodGradient = true;
  out.supportsDynamicBinning = true;
  out.supportsObservableTransforms = true;
  out.deviceName = "host";
  return out;
}

void Backends::CpuBackend::build(const EngineView& engineView_) {
  buildShared(std::make_shared<EngineView>(engineView_));
}

void Backends::CpuBackend::buildShared(std::shared_ptr<const EngineView> engineView_) {
  buildImpl(std::move(engineView_), nullptr);
}

void Backends::CpuBackend::buildWithNativePrograms(std::shared_ptr<const EngineView> engineView_,
                                                NativeDialProgramModel nativePrograms_) {
  buildImpl(std::move(engineView_), &nativePrograms_);
}

void Backends::CpuBackend::buildImpl(std::shared_ptr<const EngineView> engineView_,
                                   NativeDialProgramModel* nativePrograms_) {
  _isBuilt_ = false;
  _isGradientValidated_ = false;
  std::vector<ScalarGradient>{}.swap(_scalarGradients_);
  _specialGradientDials_.clear();
  _lastScalarGradientParameterValues_.clear();
  _profiler_.reset();
  std::vector<CpuDialDescriptor>{}.swap(_compactDials_);
  LogThrowIf(engineView_ == nullptr, "CpuBackend requires a model.");
  _engineView_ = std::move(engineView_);
  LogThrowIf(_engineView_->propagation.eventWeights.size() != _engineView_->propagation.events.size(),
             "CpuBackend event weight layout size mismatch.");
  _lastResult_ = Result();
  LogInfo << "Preparing CPU execution programs and dial-response caches..." << std::endl;
  initializeThreads();
  if( nativePrograms_ != nullptr ){
    _nativePrograms_ = std::move(*nativePrograms_);
    _nativePrograms_.dialInputs = _engineView_->propagation.dialInputs.data();
    _nativePrograms_.payloads = _engineView_->propagation.dialPayloads.data();
    // Folding can expand the binding table, so its final size is only known
    // after compilation. Tighten excess capacity after the packing maps die.
    auto& bindings = _nativePrograms_.formulaInputs;
    if( bindings.capacity() - bindings.size() > bindings.capacity() / 8 ){
      bindings.shrink_to_fit();
    }
  }
  else{ _nativePrograms_.build(_engineView_->propagation, _engineView_->propagation.dials); }
  const auto& propagation = _engineView_->propagation;
  _compositeOutputGroups_.clear();
  if( not propagation.compositeOutputGroups.empty() ){
    _compositeOutputGroups_.resize(_nativePrograms_.compositeInstances.size(), nullptr);
    for( const auto& group : propagation.compositeOutputGroups ){
      const auto& instance = _nativePrograms_.compositeInstances.at(group.programIndex);
      const auto& program = _nativePrograms_.compositePrograms.at(instance.programIndex);
      LogThrowIf(group.outputCount == 0 or group.firstDial >= propagation.dials.size()
                 or group.outputCount > propagation.dials.size() - group.firstDial,
                 "Invalid CPU composite output group.");
      for( std::size_t i = 0; i < group.outputCount; ++i ){
        const auto& dial = propagation.dials[group.firstDial + i];
        const auto slot = propagation.compositeOutputSlots.at(group.firstSlot + i);
        LogThrowIf(dial.type != BackendDialType::Composite or dial.compositeProgram != group.programIndex
                   or slot < program.inputCount or slot >= program.scratchSize(),
                   "Invalid CPU composite output dial or scratch slot.");
      }
      LogThrowIf(_compositeOutputGroups_[group.programIndex] != nullptr, "Duplicate CPU composite output group.");
      _compositeOutputGroups_[group.programIndex] = &group;
    }
  }
  if( not _nativePrograms_.formulaInputs.empty() ){
    LogInfo << "CPU native formula bindings: " << _nativePrograms_.formulaInputs.size() << " entries, "
            << _nativePrograms_.formulaInputs.capacity() * sizeof(FormulaInput) << " bytes reserved." << std::endl;
  }
  std::size_t compositeScratchSize{0};
  for( const auto& program : _nativePrograms_.compositePrograms ){
    compositeScratchSize = std::max(compositeScratchSize, program.scratchSize());
  }
  _compositeScratch_.assign(_threadPool_.getNbThreads(), std::vector<double>(compositeScratchSize));
  std::size_t formulaScratchSize{0};
  for( const auto& program : _engineView_->propagation.formulaPrograms ){
    program.validate();
    LogThrowIf(program.inputCount > std::numeric_limits<std::size_t>::max() - program.stackSize,
               "CPU formula scratch size overflow.");
    formulaScratchSize = std::max(formulaScratchSize, program.stackSize + program.inputCount);
  }
  for( const auto& program : _nativePrograms_.formulaPrograms ){
    formulaScratchSize = std::max(formulaScratchSize, program.stackSize + program.inputCount);
  }
  _formulaScratch_.assign(_threadPool_.getNbThreads(), std::vector<double>(formulaScratchSize));
  initializeDialResponseCache(nativePrograms_ != nullptr);
  initializeWeightExecution();
  initializeBinFactorization();
  initializeWeightScheduling();
  _timingTotals_ = BackendTimingTotals();
  const auto& model = _engineView_->propagation;
  _externalGradientDials_.clear();
  for( std::size_t i = 0; i < model.dials.size(); ++i ){
    if( model.dials[i].type == BackendDialType::ExternalWeight or isTableDial(model.dials[i].type) ){
      _externalGradientDials_.push_back(i);
    }
  }
  _externalDialGradients_.assign(_externalGradientDials_.size(), {});
  _externalGradientResponses_.assign(_externalGradientDials_.size(), 0.);
  _externalGradientPublished_.assign(_externalGradientDials_.size(), false);
  _eventState_ = EventState();
  _requiresEventBinning_ = model.requiresEventBinning();
  if( _requiresEventBinning_ ){
    _eventState_.variables = model.variableValues;
    _eventState_.sampleRevisions.assign(model.samples.size(), 1);
    _eventState_.bins.resize(model.events.size(), -1);
    _eventState_.contributions.resize(model.events.size());
  }
  _validBinning_.assign(_requiresEventBinning_ ? model.events.size() : 0, false);
  LogInfo << "Preparing CPU histogram indices and event-state caches..." << std::endl;
  initializeBinning();
  initializeAdditiveResponse();
  _binningWorkers_.assign(_threadPool_.getNbThreads(), {});
  _workerErrors_.resize(_threadPool_.getNbThreads());
  _eventStateCache_.build(model);
  _cachedContributionCount_ = 0;
  if( nativePrograms_ == nullptr ){ initializeProfiler(); }
  _isBuilt_ = true;
  LogInfo << "CPU execution ready: " << model.events.size() << " events, "
          << model.dials.size() << " dials, " << model.totalBins << " bins in host memory." << std::endl;
}

bool Backends::CpuBackend::releaseHostDialDescriptors(EngineView& view_, bool prepareGradient_) {
  if( not _isBuilt_ or prepareGradient_ or &view_ != _engineView_.get() ){ return false; }
  auto& model = view_.propagation;
  const bool releasedPrograms = not model.compositePrograms.empty() or not model.formulaPrograms.empty();

  // Value propagation uses the native programs. The manager rebuilds the
  // generic programs if an analytic gradient is requested later.
  const auto bytes = model.compositePrograms.capacity() * sizeof(CompositeProgram)
      + model.compositeInstructions.capacity() * sizeof(CompositeInstruction)
      + model.compositeInputs.capacity() * sizeof(BackendDialInputDescriptor)
      + model.formulaPrograms.capacity() * sizeof(FormulaProgram)
      + model.formulaInputs.capacity() * sizeof(FormulaInput);
  std::vector<CompositeProgram>{}.swap(model.compositePrograms);
  std::vector<CompositeInstruction>{}.swap(model.compositeInstructions);
  std::vector<BackendDialInputDescriptor>{}.swap(model.compositeInputs);
  std::vector<FormulaProgram>{}.swap(model.formulaPrograms);
  std::vector<FormulaInput>{}.swap(model.formulaInputs);
  if( releasedPrograms ){
    LogInfo << "Released " << bytes << " bytes of generic CPU dial program buffers." << std::endl;
  }
  if( not model.dials.empty() and std::all_of(model.dials.begin(), model.dials.end(), CpuDialDescriptor::canPack) ){
    _compactDials_.reserve(model.dials.size());
    for( const auto& dial : model.dials ){ _compactDials_.emplace_back(dial); }
    const auto saved = model.dials.capacity() * sizeof(BackendDialDescriptor)
        - _compactDials_.capacity() * sizeof(CpuDialDescriptor);
    std::vector<BackendDialDescriptor>{}.swap(model.dials);
    LogInfo << "CPU dial descriptors: " << sizeof(CpuDialDescriptor) << " bytes per dial (was "
            << sizeof(BackendDialDescriptor) << "), saved " << saved << " bytes." << std::endl;
  }
  if( _profiler_ == nullptr ){ initializeProfiler(); }
  return releasedPrograms or not _compactDials_.empty()
      or not _nativePrograms_.compositeInstances.empty() or not _nativePrograms_.formulaPrograms.empty();
}

void Backends::CpuBackend::updateDataHistograms(std::shared_ptr<const EngineView> engineView_) {
  LogThrowIf(not _isBuilt_ or engineView_.get() != _engineView_.get(),
             "CPU data updates require the existing shared engine layout.");
  _lastResult_.token.isValid = false;
  _lastResult_.status = {};
  _isGradientValidated_ = false;
  // dataSums are shared with the manager. Keep all response/propagation caches.
}

Backends::PropagationToken Backends::CpuBackend::requestPropagation(const PropagationInputs& inputs_) {

  LogThrowIf(not _isBuilt_, "CpuBackend has not been built.");
  const auto propagationStart = std::chrono::steady_clock::now();
  const auto& model = _engineView_->propagation;
  const auto& likelihoodModel = _engineView_->likelihood;
  withDials([&](const auto& dials_){
    inputs_.validate(model, dials_.size(), [&](std::size_t index_){
      const auto type = dials_[index_].type;
      return type == BackendDialType::ExternalWeight or isTableDial(type);
    });
    if( not _compactDials_.empty() ){ return; } // A gradient request rebuilds the generic layout.
    visitProducerGradientPublications(model, inputs_, _externalGradientDials_,
        [&](std::size_t i_, std::size_t dialIndex_, const std::vector<double>* row_, bool valid_){
      _externalGradientPublished_[i_] = valid_;
      if( row_ == nullptr ){ _externalDialGradients_[i_].clear(); return; }
      _externalDialGradients_[i_] = *row_;
      auto unclamped = model.dials[dialIndex_];
      unclamped.hasMinResponse = unclamped.hasMaxResponse = false;
      _externalGradientResponses_[i_] = Semantics::evalDialResponse(model, unclamped, inputs_);
    });
  });

  if( _profiler_ ){
    _profiler_->begin(_timingTotals_.propagationCount + 1, inputs_.parameters.values,
                      _lastParameterValues_, _isDialResponseCachePrimed_);
  }

  resetResult();
  _lastTiming_ = BackendTimingSummary();

  if( _profiler_ ){ _profiler_->beginStage(CpuBackendProfiler::Stage::Cache); }
  updateCachedDialResponses(inputs_);
  if( _profiler_ ){ _profiler_->endStage(CpuBackendProfiler::Stage::Cache); }
  const bool factored = calculateFactoredHistograms(inputs_);
  const bool canReuseMoments = not model.additiveResponseSources.empty()
      and not _requiresEventBinning_ and _allWeightResponsesCached_;
  const bool reuseMoments = canReuseMoments and _additiveMomentsValid_;
  // A data histogram update can reuse the prediction, but still needs a new likelihood.
  const bool reusePrediction = reuseMoments and additiveParametersUnchanged(inputs_.parameters);
  if( not factored and not reuseMoments ){
    _additiveMomentsValid_ = false;
    calculateEventWeights(_lastResult_, inputs_);
  }
  _eventWeightsValid_ = not factored;
  _lastResult_.status.eventWeights = OutputState::ReadyOnDevice;

  if( _requiresEventBinning_ ){
    try{ updateEventState(inputs_); }
    catch( ... ){
      // A failed parallel pass may have touched only part of the state.
      // Retry from host/reference values rather than publishing partial caches.
      _eventStateCache_.invalidate();
      std::fill(_validBinning_.begin(), _validBinning_.end(), false);
      _activeInputs_ = nullptr;
      _lastResult_.status.backend = BackendStatus::Failed;
      _lastResult_.token.isValid = false;
      throw;
    }
    _lastResult_.status.eventState = OutputState::ReadyOnDevice;
  }

  if( not factored and not reusePrediction ){
    calculateHistograms(_lastResult_, inputs_, reuseMoments);
    _additiveMomentsValid_ = canReuseMoments;
    _lastTiming_.histogramStageSeconds += _histogramStageTimer_.eval().count();
  }
  _lastResult_.status.histograms = OutputState::ReadyOnDevice;

  _lastResult_.status.sampleLikelihoods = OutputState::Failed;
  if( likelihoodModel.empty() ){
    _lastResult_.status.statLikelihood = OutputState::Failed;
  }
  else{
    calculateLikelihood(_lastResult_);
    _lastResult_.status.statLikelihood = OutputState::ReadyOnDevice;
  }
  _lastResult_.status.backend = BackendStatus::Ready;

  _lastTiming_.cachedDialStageSeconds = _cachedDialStageTimer_.eval().count();
  _lastTiming_.likelihoodHostSeconds = likelihoodModel.empty() ? 0. : _likelihoodHostTimer_.eval().count();
  _lastTiming_.uniqueDialCount = _cachedDialResponses_.size();
  _lastTiming_.cachedDialCount = _cachedDialCount_;
  _lastTiming_.eventDialIndexCount = model.eventDialIndices.size();
  _lastTiming_.splineScalarCount = model.dialPayloads.size();

  ++_timingTotals_.propagationCount;
  _timingTotals_.propagationSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - propagationStart).count();
  _timingTotals_.cachedDialSeconds += _lastTiming_.cachedDialStageSeconds;
  _timingTotals_.eventWeightsSeconds += _lastTiming_.eventWeightsStageSeconds;
  _timingTotals_.histogramSeconds += _lastTiming_.histogramStageSeconds;
  _timingTotals_.likelihoodSeconds += _lastTiming_.likelihoodHostSeconds;

  if( _profiler_ ){ _profiler_->end(_lastTiming_); }

  return _lastResult_.token;
}

Backends::PropagationStatus Backends::CpuBackend::getStatus(const PropagationToken& token_) const {
  if( not isCurrentToken(token_) ){
    PropagationStatus out;
    out.backend = BackendStatus::Failed;
    return out;
  }
  return _lastResult_.status;
}

bool Backends::CpuBackend::isReady(const PropagationToken& token_) const {
  return isCurrentToken(token_) and _lastResult_.status.backend == BackendStatus::Ready;
}

void Backends::CpuBackend::wait(const PropagationToken& token_) {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
}

void Backends::CpuBackend::materialize(const PropagationToken& token_, OutputRequest output_) {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  LogThrowIf(_lastResult_.status.state(output_) != OutputState::ReadyOnDevice
             and _lastResult_.status.state(output_) != OutputState::ReadyOnHost,
             "Requested backend output is not ready.");

  if( output_ == OutputRequest::EventState ){
    _lastResult_.status.eventState = OutputState::ReadyOnHost;
  }
  else if( output_ == OutputRequest::EventWeights ){
    if( not _eventWeightsValid_ ){
      // The factorized path is only enabled with fully resident dial responses.
      calculateEventWeights(_lastResult_, {});
      _eventWeightsValid_ = true;
    }
    _lastResult_.status.eventWeights = OutputState::ReadyOnHost;
  }
  else if( output_ == OutputRequest::Histograms ){
    _lastResult_.status.histograms = OutputState::ReadyOnHost;
  }
  else if( output_ == OutputRequest::SampleLikelihoods ){
    LogThrow("CpuBackend cannot materialize sample likelihoods yet.");
  }
  else if( output_ == OutputRequest::StatLikelihood ){
    _lastResult_.status.statLikelihood = OutputState::ReadyOnHost;
  }
  else{
    LogThrow("CpuBackend cannot materialize requested output yet.");
  }
}

double Backends::CpuBackend::getLikelihood(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  LogThrowIf(_lastResult_.status.statLikelihood != OutputState::ReadyOnDevice
             and _lastResult_.status.statLikelihood != OutputState::ReadyOnHost,
             "Backend likelihood is not ready.");
  return _lastResult_.likelihood;
}

const std::vector<double>& Backends::CpuBackend::getEventWeightsHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  ensureEventWeights();
  return _lastResult_.eventWeights;
}

const std::vector<double>& Backends::CpuBackend::getHistogramSumsHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  return _lastResult_.histSums;
}

const std::vector<double>& Backends::CpuBackend::getHistogramSumSquaresHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  return _lastResult_.histSumSquares;
}

bool Backends::CpuBackend::isCurrentToken(const PropagationToken& token_) const {
  return token_.isValid and _lastResult_.token.isValid and token_.id == _lastResult_.token.id;
}

void Backends::CpuBackend::initializeThreads() {
  if( _threadPool_.getJobPtr("CpuBackend::calculateEventWeights") != nullptr ){ return; }

  _threadPool_.setNThreads(std::max(1, GundamGlobals::getNbCpuThreads()));
  _threadPool_.setCpuTimeSaverIsEnabled(false);
  _threadPool_.addJob(
      "CpuBackend::calculateEventWeights",
      [this](int iThread_){
        if( std::size_t(iThread_) >= _weightRanges_.size() ){ return; }
        auto* counters = _diagnosticWeightCounters_ ? _weightProbes_[iThread_].get() : nullptr;
        if( counters ){ counters->begin(); }
        const auto start = _diagnosticWeightTiming_ ? std::chrono::steady_clock::now()
                                                  : std::chrono::steady_clock::time_point{};
        CpuBackendProfiler::WorkerScope probe(_profiler_.get(), CpuBackendProfiler::Stage::Weights, iThread_);
        calculateEventWeightsThread(iThread_);
        if( _diagnosticWeightTiming_ ){
          _weightWorkerStats_[iThread_].wallSeconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        if( counters ){ counters->end(); }
        if( auto* record = probe.get() ){
          record->weightEvents = _weightWorkerStats_[iThread_].events;
          record->weightBlocks = _weightWorkerStats_[iThread_].blocks;
        }
      }
  );
  _threadPool_.addJob(
      "CpuBackend::calculateHistograms",
      [this](int iThread_){
        CpuBackendProfiler::WorkerScope probe(_profiler_.get(), CpuBackendProfiler::Stage::Histograms, iThread_);
        calculateHistogramsThread(iThread_);
      }
  );
  // ParallelWorker does not forward worker exceptions. Capture them so every
  // thread can finish its job before an error is rethrown on the caller.
  _threadPool_.addJob("CpuBackend::updateEventVariables", [this](int iThread_){
    try{ updateEventVariablesThread(iThread_); }
    catch( ... ){ _workerErrors_[iThread_] = std::current_exception(); }
  });
  _threadPool_.addJob("CpuBackend::updateEventBinning", [this](int iThread_){
    try{ updateEventBinningThread(iThread_); }
    catch( ... ){ _workerErrors_[iThread_] = std::current_exception(); }
  });
  _threadPool_.addJob(
      "CpuBackend::updateCachedDialResponses",
      [this](int iThread_){ updateCachedDialResponsesThread(iThread_); }
  );
}

void Backends::CpuBackend::initializeDialResponseCache(bool usePreparedPrograms_) {
  const auto& propagation = _engineView_->propagation;
  _parameterDependentCachedDialCount_ = 0;
  _multiInputCacheGroups_.clear();
  std::map<std::vector<std::size_t>, std::size_t> multiGroups;
  _changedCacheParameters_.assign(propagation.parameterCount, false);
  _cachedDialsByParameter_.assign(propagation.parameterCount, {});
  _cachedDialResponses_.assign(propagation.dials.size(), 1.);
  _isCachedDial_.assign(propagation.dials.size(), false);
  _isCachedDialResponseValid_.assign(propagation.dials.size(), false);
  _lastParameterValues_.clear();
  _isDialResponseCachePrimed_ = false;
  _additivePublishedDials_.clear();

  for( std::uint32_t iDial = 0 ; iDial < propagation.dials.size() ; iDial++ ){
    const auto& dial = propagation.dials[iDial];
    Semantics::validateSurfaceDial(propagation, dial);
    Semantics::validateTableDial(propagation, dial);
    if( not usePreparedPrograms_ ){ validateFormulaDial(propagation, dial); }
    if( dial.type == BackendDialType::Formula and dial.inputCount == 0 ){
      _isCachedDial_[iDial] = true;
      _cachedDialResponses_[iDial] = usePreparedPrograms_
          ? evaluatePackedFormula(_nativePrograms_, dial, iDial, nullptr, _formulaScratch_[0].data())
          : evaluateFormulaDial(propagation, dial, nullptr, _formulaScratch_[0].data());
      _isCachedDialResponseValid_[iDial] = true;
      continue;
    }
    if( dial.type == BackendDialType::Shift ){
      // Shift responses depend only on immutable payload and response bounds.
      // Keep their product position, but evaluate them only once per build.
      LogThrowIf(dial.payloadSize == 0 or dial.payloadOffset >= propagation.dialPayloads.size(),
                 "Invalid CPU constant dial payload.");
      _isCachedDial_[iDial] = true;
      _cachedDialResponses_[iDial] = Semantics::evalDialResponseFromInput(
          dial, 0., Semantics::getDialPayload(propagation.dialPayloads.data(), dial));
      _isCachedDialResponseValid_[iDial] = true;
      continue;
    }
    if( isPublishedWeightDial(dial) ){
      if( not propagation.additiveResponseSources.empty() ){
        _additivePublishedDials_.push_back(iDial);
        _isCachedDial_[iDial] = true;
      }
      continue;
    }
    if( dial.firstInput > propagation.dialInputs.size()
        or dial.inputCount > propagation.dialInputs.size() - dial.firstInput ){ continue; }
    visitDialDependencies(propagation, dial, [&](const auto& input_){
      LogThrowIf(input_.source != DialInputSource::Parameter,
                 "Event-variable dial inputs require an event-context evaluator.");
      LogThrowIf(input_.parameterIndex >= propagation.parameterCount, "Dial parameter input is out of range.");
    }, [](std::size_t){});
    if( dial.inputCount > 1 or dial.type == BackendDialType::Composite or dial.type == BackendDialType::Formula ){
      _isCachedDial_[iDial] = true;
      // Repeated input references must create only one dependency edge.
      std::vector<std::size_t> parameters;
      for( std::size_t i = 0; i < dial.inputCount; ++i ){
        parameters.push_back(propagation.dialInputs[dial.firstInput + i].parameterIndex);
      }
      std::sort(parameters.begin(), parameters.end());
      parameters.erase(std::unique(parameters.begin(), parameters.end()), parameters.end());
      const auto found = multiGroups.emplace(parameters, _multiInputCacheGroups_.size());
      if( found.second ){ _multiInputCacheGroups_.push_back({std::move(parameters), {}, 0, false}); }
      auto& group = _multiInputCacheGroups_[found.first->second];
      group.dials.push_back(iDial); group.inputTransforms += dial.inputCount;
      ++_parameterDependentCachedDialCount_;
      continue;
    }
    const bool canCacheSingleInputResponse = dial.type != BackendDialType::Shift
                                             and dial.type != BackendDialType::ExternalWeight
                                             and dial.inputCount == 1
                                             and dial.firstInput < propagation.dialInputs.size();
    if( not canCacheSingleInputResponse ){
      continue;
    }

    const auto parameterIndex = propagation.dialInputs[dial.firstInput].parameterIndex;
    if( parameterIndex >= propagation.parameterCount ){ continue; }
    _isCachedDial_[iDial] = true;
    _cachedDialsByParameter_[parameterIndex].emplace_back(iDial);
    ++_parameterDependentCachedDialCount_;
  }
  initializeCachedInputGroups();
}

void Backends::CpuBackend::initializeCachedInputGroups() {
  const auto& model = _engineView_->propagation;
  std::vector<double>{}.swap(_cachedDialInputs_);
  std::vector<CachedInputGroup>{}.swap(_cachedInputGroups_);
  std::vector<std::uint32_t>{}.swap(_cachedDialInputGroups_);
  std::vector<std::vector<std::uint32_t>>{}.swap(_cachedInputGroupsByParameter_);
  if( _parameterDependentCachedDialCount_ == 0 ){ return; }
  auto fallback = [&]{
    std::vector<CachedInputGroup>{}.swap(_cachedInputGroups_);
    std::vector<std::uint32_t>{}.swap(_cachedDialInputGroups_);
    std::vector<std::vector<std::uint32_t>>{}.swap(_cachedInputGroupsByParameter_);
    _cachedDialInputs_.assign(model.dials.size(), 0.);
  };
  if( model.dials.size() < 8 ){ fallback(); return; }
  using Key = std::array<std::uint64_t, 4>;
  struct KeyHash {
    std::size_t operator()(const Key& key_) const {
      std::size_t hash{0};
      for( auto item : key_ ){ hash ^= std::hash<std::uint64_t>{}(item) + 0x9e3779b9 + (hash << 6) + (hash >> 2); }
      return hash;
    }
  };
  // Bitwise keys preserve signed zero and NaN settings conservatively. Unused
  // mirror bounds do not distinguish inputs when mirroring is disabled.
  auto bits = [](double value_){ std::uint64_t result; std::memcpy(&result, &value_, sizeof(result)); return result; };
  std::unordered_map<Key, std::uint32_t, KeyHash> groups;
  _cachedDialInputGroups_.assign(model.dials.size(), std::numeric_limits<std::uint32_t>::max());
  _cachedInputGroupsByParameter_.resize(model.parameterCount);
  for( std::size_t dial = 0; dial < model.dials.size(); ++dial ){
    const auto& descriptor = model.dials[dial];
    if( not _isCachedDial_[dial] or isPublishedWeightDial(descriptor)
        or descriptor.inputCount != 1 or descriptor.type == BackendDialType::Shift
        or descriptor.type == BackendDialType::Composite or descriptor.type == BackendDialType::Formula ){ continue; }
    const auto firstInput = descriptor.firstInput;
    const auto& input = model.dialInputs[firstInput];
    const Key key{std::uint64_t(input.parameterIndex), std::uint64_t(input.useMirror),
                  input.useMirror ? bits(input.mirrorMin) : 0, input.useMirror ? bits(input.mirrorRange) : 0};
    auto found = groups.find(key);
    if( found == groups.end() ){
      // Stop early on models without enough reuse. Also check actual retained
      // capacities below; shared metadata must replace, not augment, the old
      // per-dial last-input buffer at a higher memory cost.
      if( _cachedInputGroups_.size() >= model.dials.size() / 8 ){ groups.clear(); groups.rehash(0); fallback(); return; }
      const auto index = std::uint32_t(_cachedInputGroups_.size());
      found = groups.emplace(key, index).first;
      _cachedInputGroups_.push_back({firstInput});
      _cachedInputGroupsByParameter_[input.parameterIndex].push_back(index);
    }
    _cachedDialInputGroups_[dial] = found->second;
  }
  if( getCachedInputStorageBytes() >= model.dials.size() * sizeof(double) ){
    groups.clear(); groups.rehash(0); fallback();
  }
}

std::size_t Backends::CpuBackend::getCachedInputStorageBytes() const {
  std::size_t bytes = _cachedDialInputs_.capacity() * sizeof(double)
      + _cachedDialInputGroups_.capacity() * sizeof(std::uint32_t)
      + _cachedInputGroups_.capacity() * sizeof(CachedInputGroup)
      + _cachedInputGroupsByParameter_.capacity() * sizeof(std::vector<std::uint32_t>);
  for( const auto& indices : _cachedInputGroupsByParameter_ ){ bytes += indices.capacity() * sizeof(std::uint32_t); }
  return bytes;
}

void Backends::CpuBackend::resetResult() {
  _lastResult_.token.id = _nextTokenId_++;
  _lastResult_.token.isValid = true;
  _lastResult_.status = PropagationStatus();
  _lastResult_.status.backend = BackendStatus::Running;
  _lastResult_.likelihood = 0;
  _lastResult_.status.eventWeights = OutputState::Scheduled;
  _lastResult_.status.histograms = OutputState::Scheduled;
  _lastResult_.status.sampleLikelihoods = OutputState::Scheduled;
  _lastResult_.status.statLikelihood = OutputState::Scheduled;
}

void Backends::CpuBackend::calculateEventWeights(Result& result_, const PropagationInputs& inputs_) {
  const auto& propagation = _engineView_->propagation;
  result_.eventWeights.resize(propagation.events.size());
  _activeResult_ = &result_;
  _activeInputs_ = &inputs_;
  {
    auto timerScope = _eventWeightsStageTimer_.scopeTime();
    if( _usesDynamicWeights_ ){ _nextWeightBlock_.store(0, std::memory_order_relaxed); }
    if( _profiler_ ){ _profiler_->beginStage(CpuBackendProfiler::Stage::Weights); }
    _threadPool_.runJob("CpuBackend::calculateEventWeights");
    if( _profiler_ ){ _profiler_->endStage(CpuBackendProfiler::Stage::Weights); }
  }
  _activeInputs_ = nullptr;
  _activeResult_ = nullptr;
  if( result_.status.backend == BackendStatus::Running ){
    _lastTiming_.eventWeightsStageSeconds += _eventWeightsStageTimer_.eval().count();
  }
}

void Backends::CpuBackend::ensureEventWeights() const {
  if( _eventWeightsValid_ ){ return; }
  const auto& model = _engineView_->propagation;
  auto& weights = _lastResult_.eventWeights;
  weights.resize(model.eventWeights.size());
  if( weights.empty() ){ _eventWeightsValid_ = true; return; }
  // A caller may request the host view directly, without materialize().
  CpuWeightKernels::reweightInterleaved<true, false>(model.eventWeights.data(), model.eventDialIndices.data(),
      _cachedDialResponses_.data(), weights.data(), 0, weights.size(), 0., [](std::uint32_t){ return 1.; });
  _eventWeightsValid_ = true;
}

void Backends::CpuBackend::setDiagnosticCacheTraversal(CpuCacheTraversal traversal_) {
  LogThrowIf(not _isBuilt_, "Build the CPU backend before changing diagnostic cache traversal.");
  LogThrowIf(traversal_ != CpuCacheTraversal::Auto and traversal_ != CpuCacheTraversal::Indexed,
             "Invalid CPU diagnostic cache traversal.");
  _cacheTraversal_ = traversal_;
  initializeProfiler();
}

void Backends::CpuBackend::setDiagnosticInputEvaluation(CpuInputEvaluation evaluation_) {
  LogThrowIf(not _isBuilt_, "Build the CPU backend before changing input evaluation.");
  LogThrowIf(evaluation_ != CpuInputEvaluation::Shared and evaluation_ != CpuInputEvaluation::PerDial,
             "Invalid CPU diagnostic input evaluation.");
  _inputEvaluation_ = evaluation_;
  initializeProfiler();
}

void Backends::CpuBackend::updateCachedDialResponses(const PropagationInputs& inputs_) {
  auto timerScope = _cachedDialStageTimer_.scopeTime();
  const auto preparationStart = std::chrono::steady_clock::now();
  const auto& values = inputs_.parameters.values;
  const auto& propagation = _engineView_->propagation;
  // Published blocks are borrowed. Retain only the evaluated responses needed
  // for lazy event-weight materialization and residual-cache invalidation.
  for( const auto& dial : _binFactorExternalDials_ ){
    const double response = withDials([&](const auto& dials_){
      return Semantics::evalDialResponse(propagation, dials_[dial.index], inputs_);
    });
    if( dial.affectsResidual and response != _cachedDialResponses_[dial.index] ){ _residualHistogramsValid_ = false; }
    _cachedDialResponses_[dial.index] = response;
  }
  // Producer blocks may be republished even when their responses stay fixed.
  // Read each response once and compare it before reusing the source moments.
  if( not _additivePublishedDials_.empty() ){
    withDials([&](const auto& dials_){
      for( auto index : _additivePublishedDials_ ){
        const double response = Semantics::evalDialResponse(propagation, dials_[index], inputs_);
        if( response != _cachedDialResponses_[index] ){ _additiveMomentsValid_ = false; }
        _cachedDialResponses_[index] = response;
        _isCachedDialResponseValid_[index] = true;
      }
    });
  }
  _dirtyCachedDialIndices_.clear();
  _dirtyCachedDialCount_ = 0;
  std::fill(_changedCacheParameters_.begin(), _changedCacheParameters_.end(), false);
  const bool initial = not _isDialResponseCachePrimed_ or _lastParameterValues_.size() != values.size();
  if( initial ){
    // All parameter-dependent entries start invalid; immutable shifts were
    // already evaluated during build and never enter the update list.
    _dirtyCachedDialCount_ = _parameterDependentCachedDialCount_;
    std::fill(_changedCacheParameters_.begin(), _changedCacheParameters_.end(), true);
  }
  else{
    for( std::size_t parameter = 0; parameter < values.size(); ++parameter ){
      if( values[parameter] != _lastParameterValues_[parameter] ){
        _changedCacheParameters_[parameter] = true;
        _dirtyCachedDialCount_ += _cachedDialsByParameter_[parameter].size();
      }
    }
  }
  std::size_t multiInputTransforms{0}, dirtyMultiInputDials{0};
  for( auto& group : _multiInputCacheGroups_ ){
    group.changed = initial or std::any_of(group.parameters.begin(), group.parameters.end(),
        [&](std::size_t parameter_){ return _changedCacheParameters_[parameter_]; });
    if( not group.changed ){ continue; }
    multiInputTransforms += group.inputTransforms;
    dirtyMultiInputDials += group.dials.size();
    if( not initial ){ _dirtyCachedDialCount_ += group.dials.size(); }
  }
  // Stream the model when at least half the descriptors need an update.
  // Keep the targeted path otherwise. This avoids scanning a huge
  // external-weight/constant-only model for a handful of changing responses.
  _usesLinearCacheTraversal_ = _cacheTraversal_ == CpuCacheTraversal::Auto
      and _dirtyCachedDialCount_ != 0
      and _dirtyCachedDialCount_ >= _cachedDialResponses_.size() - _dirtyCachedDialCount_;
  if( not _usesLinearCacheTraversal_ and _dirtyCachedDialCount_ != 0 ){
    if( initial ){
      for( std::uint32_t dial = 0; dial < _isCachedDial_.size(); ++dial ){
        if( _isCachedDial_[dial] and not _isCachedDialResponseValid_[dial] ){
          _dirtyCachedDialIndices_.push_back(dial);
        }
      }
    }
    else{
      for( const auto& group : _multiInputCacheGroups_ ){
        if( group.changed ){ _dirtyCachedDialIndices_.insert(_dirtyCachedDialIndices_.end(), group.dials.begin(), group.dials.end()); }
      }
      for( std::size_t parameter = 0; parameter < values.size(); ++parameter ){
        if( not _changedCacheParameters_[parameter] ){ continue; }
        const auto& dials = _cachedDialsByParameter_[parameter];
        _dirtyCachedDialIndices_.insert(_dirtyCachedDialIndices_.end(), dials.begin(), dials.end());
      }
    }
  }
  const bool grouped = not _cachedInputGroups_.empty();
  _lastTiming_.sharedCacheInputs = grouped and _inputEvaluation_ == CpuInputEvaluation::Shared;
  if( grouped ){
    for( std::size_t parameter = 0; parameter < values.size(); ++parameter ){
      if( not _changedCacheParameters_[parameter] ){ continue; }
      for( auto index : _cachedInputGroupsByParameter_[parameter] ){
        auto& group = _cachedInputGroups_[index];
        const auto& input = propagation.dialInputs[group.firstInput];
        group.value = Semantics::transformDialInput(input, values[parameter]);
        group.changed = not group.valid or group.value != group.previousValue;
        ++_lastTiming_.cacheInputTransformCount;
      }
    }
  }
  _lastTiming_.cacheInputTransformCount += multiInputTransforms;
  if( not _lastTiming_.sharedCacheInputs ){
    _lastTiming_.cacheInputTransformCount += _dirtyCachedDialCount_ - dirtyMultiInputDials;
  }
  _lastParameterValues_ = values;
  _isDialResponseCachePrimed_ = true;
  _lastTiming_.cacheCandidateCount = _dirtyCachedDialCount_;
  _lastTiming_.linearCacheTraversal = _usesLinearCacheTraversal_;
  _lastTiming_.cachePreparationSeconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - preparationStart).count();
  if( _profiler_ ){ _profiler_->cachePrepared(_dirtyCachedDialCount_); }
  if( _dirtyCachedDialCount_ == 0 ){ return; }
  _additiveMomentsValid_ = false;
  const auto executionStart = std::chrono::steady_clock::now();
  _activeInputs_ = &inputs_;
  _threadPool_.runJob("CpuBackend::updateCachedDialResponses");
  _activeInputs_ = nullptr;
  if( grouped ){
    for( std::size_t parameter = 0; parameter < values.size(); ++parameter ){
      if( not _changedCacheParameters_[parameter] ){ continue; }
      for( auto index : _cachedInputGroupsByParameter_[parameter] ){
        auto& group = _cachedInputGroups_[index];
        group.previousValue = group.value;
        group.valid = true;
        group.changed = false;
      }
    }
  }
  _lastTiming_.cacheExecutionSeconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - executionStart).count();
}

const Backends::CompositeOutputGroup* Backends::CpuBackend::getCompositeOutputGroup(std::size_t program_) const {
  if( _compositeOutputGroups_.empty() ){ return nullptr; }
  return _compositeOutputGroups_[program_];
}

void Backends::CpuBackend::updateCachedDialResponsesThread(int iThread_) {
  CpuBackendProfiler::WorkerScope probe(_profiler_.get(), CpuBackendProfiler::Stage::Cache, iThread_);
  const auto& propagation = _engineView_->propagation;
  const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      iThread_, _threadPool_.getNbThreads(),
      _usesLinearCacheTraversal_ ? _cachedDialResponses_.size() : _dirtyCachedDialIndices_.size()
  );
  const double* parameterValues = _activeInputs_->parameters.values.data();
  auto update = [&](const auto& dials_, auto sampled_, auto linear_, auto shared_, auto grouped_, auto multi_){
    for( std::size_t iDirtyDial = bounds.beginIndex ; iDirtyDial < bounds.endIndex ; iDirtyDial++ ){
      const auto dialIndex = [&](){
        if constexpr( decltype(linear_)::value ){ return iDirtyDial; }
        else{ return std::size_t(_dirtyCachedDialIndices_[iDirtyDial]); }
      }();
      if constexpr( decltype(linear_)::value ){
        if( not _isCachedDial_[dialIndex] or isPublishedWeightDial(dials_[dialIndex])
            or dials_[dialIndex].type == BackendDialType::Shift
            or (dials_[dialIndex].type == BackendDialType::Formula
                and dials_[dialIndex].inputCount == 0) ){ continue; }
      }
      const auto& dial = dials_[dialIndex];
      if constexpr( decltype(multi_)::value ){
        if( dial.inputCount > 1 or dial.type == BackendDialType::Composite or dial.type == BackendDialType::Formula ){
          const auto* outputs = dial.type == BackendDialType::Composite
              ? getCompositeOutputGroup(dial.compositeProgram) : nullptr;
          // Only the first output may read or update this group's cached responses.
          if( outputs != nullptr and dialIndex != outputs->firstDial ){ continue; }
          bool changed = not _isCachedDialResponseValid_[dialIndex];
          for( std::size_t i = 0; i < dial.inputCount and not changed; ++i ){
            changed = _changedCacheParameters_[propagation.dialInputs[dial.firstInput + i].parameterIndex];
          }
          if( not changed ){ continue; }
          if( outputs != nullptr ){
            auto* scratch = _compositeScratch_[iThread_].data();
            evaluatePackedCompositeNodes(_nativePrograms_, dial, parameterValues, scratch, _formulaScratch_[iThread_].data());
            for( std::size_t i = 0; i < outputs->outputCount; ++i ){
              const auto outputDial = outputs->firstDial + i;
              const auto slot = propagation.compositeOutputSlots[outputs->firstSlot + i];
              _cachedDialResponses_[outputDial] = Semantics::clampDialResponse(dials_[outputDial], scratch[slot]);
              _isCachedDialResponseValid_[outputDial] = true;
            }
          }
          else{
            _cachedDialResponses_[dialIndex] = dial.type == BackendDialType::Composite
                ? evaluatePackedComposite(_nativePrograms_, dial, parameterValues, _compositeScratch_[iThread_].data(),
                                    _formulaScratch_[iThread_].data())
                : dial.type == BackendDialType::Formula
                    ? evaluatePackedFormula(_nativePrograms_, dial, dialIndex, parameterValues, _formulaScratch_[iThread_].data())
                    : Semantics::evalDialResponse(propagation, dial, *_activeInputs_);
            _isCachedDialResponseValid_[dialIndex] = true;
          }
          if constexpr( decltype(sampled_)::value ){
            ++probe.get()->evaluatedDials;
            ++probe.get()->evaluatedDialTypes[std::size_t(dial.type)];
          }
          continue;
        }
      }
      const auto* group = [&](){
        if constexpr( decltype(grouped_)::value ){ return &_cachedInputGroups_[_cachedDialInputGroups_[dialIndex]]; }
        else{ return static_cast<const CachedInputGroup*>(nullptr); }
      }();
      const auto firstInput = [&](){
        if constexpr( decltype(shared_)::value ){ return group->firstInput; }
        else{ return dial.firstInput; }
      }();
      const auto& input = propagation.dialInputs[firstInput];
      if constexpr( decltype(linear_)::value ){
        if( not _changedCacheParameters_[input.parameterIndex] ){ continue; }
      }
      double inputValue;
      bool unchanged;
      if constexpr( decltype(shared_)::value ){
        inputValue = group->value;
        unchanged = not group->changed;
      }
      else{
        inputValue = Semantics::transformDialInput(input, Semantics::loadParameterValue(input, parameterValues));
        const double previous = [&](){
          if constexpr( decltype(grouped_)::value ){ return group->previousValue; }
          else{ return _cachedDialInputs_[dialIndex]; }
        }();
        unchanged = inputValue == previous;
      }
      if( _isCachedDialResponseValid_[dialIndex] and unchanged ){
        if constexpr( decltype(sampled_)::value ){ ++probe.get()->unchangedInputs; }
        continue;
      }
      const auto* payload = Semantics::getDialPayload(propagation.dialPayloads.data(), dial);
      _cachedDialResponses_[dialIndex] = Semantics::evalDialResponseFromInput(dial, inputValue, payload);
      if constexpr( not decltype(grouped_)::value ){ _cachedDialInputs_[dialIndex] = inputValue; }
      _isCachedDialResponseValid_[dialIndex] = true;
      if constexpr( decltype(sampled_)::value ){
        ++probe.get()->evaluatedDials;
        ++probe.get()->evaluatedDialTypes[std::size_t(dial.type)];
      }
    }
  };
  auto dispatch = [&](const auto& dials_, auto sampled_, auto shared_, auto grouped_){
    auto selectArity = [&](auto multi_){
      if( _usesLinearCacheTraversal_ ){ update(dials_, sampled_, std::true_type{}, shared_, grouped_, multi_); }
      else{ update(dials_, sampled_, std::false_type{}, shared_, grouped_, multi_); }
    };
    if( _multiInputCacheGroups_.empty() ){ selectArity(std::false_type{}); }
    else{ selectArity(std::true_type{}); }
  };
  auto select = [&](const auto& dials_, auto sampled_){
    if( _lastTiming_.sharedCacheInputs ){ dispatch(dials_, sampled_, std::true_type{}, std::true_type{}); }
    else if( not _cachedInputGroups_.empty() ){ dispatch(dials_, sampled_, std::false_type{}, std::true_type{}); }
    else{ dispatch(dials_, sampled_, std::false_type{}, std::false_type{}); }
  };
  withDials([&](const auto& dials_){
    if( probe.get() != nullptr ){ select(dials_, std::true_type{}); }
    else{ select(dials_, std::false_type{}); }
  });
}

void Backends::CpuBackend::initializeWeightExecution() {
  const auto& model = _engineView_->propagation;
  _cachedDialCount_ = std::count(_isCachedDial_.begin(), _isCachedDial_.end(), std::uint8_t(true));
  bool allCached{true};
  // Every result slot is populated directly by the hot descriptor array.
  for( const auto& event : model.events ){
    LogThrowIf(event.resultIndex >= model.eventWeights.size(), "Invalid CPU event result index.");
    LogThrowIf(event.additiveResponseSource >= 0 and
               std::size_t(event.additiveResponseSource) >= model.additiveResponseSources.size(),
               "Invalid CPU Additive RF source index.");
  }
  for( auto dial : model.eventDialIndices ){
    LogThrowIf(dial >= model.dials.size(), "Invalid CPU event dial index.");
    allCached = allCached and _isCachedDial_[dial];
  }
  std::size_t work{0};
  for( const auto& event : model.eventWeights ){
    LogThrowIf(event.firstDial > model.eventDialIndices.size()
               or event.dialCount > model.eventDialIndices.size() - event.firstDial,
               "Invalid CPU event dial range.");
    work += 1 + event.dialCount;
  }
  const auto threads = std::size_t(_threadPool_.getNbThreads());
  _weightBlocksPerThread_ = 2;
  // Diagnostic-only override for controlled benchmarks; normal fits retain
  // the automatic policy without a numeric configuration option.
  if( const auto* diagnostic = std::getenv("GUNDAM_CPU_DIAGNOSTIC_BLOCKS_PER_THREAD") ){
    const std::string value(diagnostic);
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), _weightBlocksPerThread_);
    LogThrowIf(parsed.ec != std::errc{} or parsed.ptr != value.data() + value.size()
               or _weightBlocksPerThread_ == 0
               or _weightBlocksPerThread_ > std::numeric_limits<std::size_t>::max() / threads,
               "GUNDAM_CPU_DIAGNOSTIC_BLOCKS_PER_THREAD must be a positive integer without overflow.");
    LogWarning << "CPU diagnostic block factor override: " << _weightBlocksPerThread_ << std::endl;
  }
  _weightWork_ = work;
  _allWeightResponsesCached_ = allCached;
}

void Backends::CpuBackend::initializeBinFactorization() {
  const auto& model = _engineView_->propagation;
  _residualHistogramsValid_ = false;
  _eventWeightsValid_ = true;
  _binFactors_ = {};
  _factoredDials_.clear();
  _factorResponses_.clear();
  _residualSums_.clear();
  _residualSquares_.clear();
  _binFactorExternalDials_.clear();
  // Factors extracted from a reco bin do not apply to incoming migrations.
  if( not _enableBinFactorization_ or not model.additiveResponseSources.empty() ){ return; }
  _binFactors_ = findBinFactors(model, model.totalBins, [](const EventView& event_){
    return event_.globalBinIndex < 0 ? std::size_t(-1) : std::size_t(event_.globalBinIndex);
  }, [&](std::uint32_t index_){
    const auto& dial = model.dials[index_];
    return canFactorWeightDial(dial) and (_isCachedDial_[index_] or isPublishedWeightDial(dial));
  });
  if( _binFactors_.dials.empty() ){ return; }
  std::vector<BinFactorExternalDial> publishedDials;
  std::size_t publishedFactorCount{0};
  auto dependencies = classifyBinFactorDependencies(model, _binFactors_, [&](std::uint32_t dial_, bool residual_){
    if( _isCachedDial_[dial_] ){ return true; }
    if( not isPublishedWeightDial(model.dials[dial_]) ){ return false; }
    publishedDials.push_back({dial_, residual_});
    publishedFactorCount += not residual_;
    return true;
  });
  if( dependencies.factoredBins == 0 or (dependencies.reusableParameters == 0 and publishedFactorCount == 0) ){ return; }
  _factoredDials_ = _binFactors_.dials;
  std::sort(_factoredDials_.begin(), _factoredDials_.end());
  _factoredDials_.erase(std::unique(_factoredDials_.begin(), _factoredDials_.end()), _factoredDials_.end());
  _residualWeightParameters_ = std::move(dependencies.residualParameters);
  _binFactorExternalDials_ = std::move(publishedDials);
  _allWeightResponsesCached_ = true;
  _factorResponses_.resize(_factoredDials_.size());
  LogInfo << "CPU bin factorization: " << dependencies.factoredBins << " fixed bins ("
          << dependencies.multiFactorBins << " with multiple factors), "
          << dependencies.reusableParameters << " parameters and " << publishedFactorCount
          << " published dial responses can reuse cached histogram sums." << std::endl;
}

bool Backends::CpuBackend::calculateFactoredHistograms(const PropagationInputs& inputs_) {
  if( not _enableBinFactorization_ or _factoredDials_.empty() ){ return false; }
  for( std::size_t i = 0; i < _changedCacheParameters_.size(); ++i ){
    if( _changedCacheParameters_[i] and _residualWeightParameters_[i] ){ _residualHistogramsValid_ = false; break; }
  }
  if( not _residualHistogramsValid_ ){
    // Factor dials have no occurrences outside their selected bins. Mask their
    // responses during the joined weight job so the hot kernels stay the same.
    {
      const auto mask = GenericToolbox::ScopedGuard(
          [this]{
            for( std::size_t i = 0; i < _factoredDials_.size(); ++i ){
              _factorResponses_[i] = std::exchange(_cachedDialResponses_[_factoredDials_[i]], 1.);
            }
          },
          [this]{
            for( std::size_t i = 0; i < _factoredDials_.size(); ++i ){
              _cachedDialResponses_[_factoredDials_[i]] = _factorResponses_[i];
            }
          });
      calculateEventWeights(_lastResult_, inputs_);
    }
    calculateHistograms(_lastResult_, inputs_);
    _lastTiming_.histogramStageSeconds += _histogramStageTimer_.eval().count();
    _residualSums_.swap(_lastResult_.histSums);
    _residualSquares_.swap(_lastResult_.histSumSquares);
    _residualHistogramsValid_ = true;
  }
  const auto start = std::chrono::steady_clock::now();
  const auto binCount = _binFactors_.offsets.size() - 1;
  _lastResult_.histSums.resize(binCount);
  _lastResult_.histSumSquares.resize(binCount);
  for( std::size_t bin = 0; bin < binCount; ++bin ){
    double factor{1.};
    for( auto i = _binFactors_.offsets[bin]; i < _binFactors_.offsets[bin + 1]; ++i ){
      const double response = _cachedDialResponses_[_binFactors_.dials[i]];
      const double product = factor * response;
      if( product == 0. and factor != 0. and response != 0. ){ return false; }
      factor = product;
    }
    const double sum = _residualSums_[bin] * factor;
    const double square = (_residualSquares_[bin] * factor) * factor;
    // Reassociation can overflow in a residual even when the original product
    // is representable. Preserve the ordinary path in such cases.
    if( not std::isfinite(sum) or not std::isfinite(square)
        or (factor != 0. and square == 0. and sum != 0.) ){ return false; }
    _lastResult_.histSums[bin] = sum;
    _lastResult_.histSumSquares[bin] = square;
  }
  _lastTiming_.histogramStageSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return true;
}

void Backends::CpuBackend::setDiagnosticWeightScheduling(CpuWeightScheduling scheduling_, std::size_t blocksPerThread_) {
  LogThrowIf(not _isBuilt_, "Build the CPU backend before changing diagnostic scheduling.");
  LogThrowIf(scheduling_ != CpuWeightScheduling::Fixed and scheduling_ != CpuWeightScheduling::Dynamic,
             "Invalid CPU diagnostic scheduling mode.");
  LogThrowIf(blocksPerThread_ == 0
             or blocksPerThread_ > std::numeric_limits<std::size_t>::max() / _threadPool_.getNbThreads(),
             "CPU diagnostic block factor must be a positive integer without overflow.");
  _weightScheduling_ = scheduling_;
  _weightBlocksPerThread_ = blocksPerThread_;
  initializeWeightScheduling();
  // If probes were requested, start a new run with the new layout metadata.
  initializeProfiler();
}

void Backends::CpuBackend::setDiagnosticWeightCounters(bool enabled_) {
  LogThrowIf(not _isBuilt_, "Build the CPU backend before enabling weight counters.");
  if( enabled_ and _weightProbes_.empty() ){
    for( int thread = 0; thread < _threadPool_.getNbThreads(); ++thread ){
      _weightProbes_.emplace_back(std::make_unique<CpuWeightProbe>());
    }
  }
  _diagnosticWeightCounters_ = enabled_;
  if( not enabled_ ){ _weightProbes_.clear(); }
}

void Backends::CpuBackend::setDiagnosticWeightWorkers(std::size_t workers_, bool timing_) {
  LogThrowIf(not _isBuilt_, "Build the CPU backend before changing weight workers.");
  LogThrowIf(workers_ == 0 or workers_ > std::size_t(_threadPool_.getNbThreads()),
             "Weight workers must be between one and the resident pool size.");
  _diagnosticWeightWorkers_ = workers_;
  _diagnosticWeightTiming_ = timing_;
  initializeWeightScheduling();
}

void Backends::CpuBackend::initializeWeightScheduling() {
  const auto& model = _engineView_->propagation;
  const auto threads = _diagnosticWeightWorkers_ != 0 ? _diagnosticWeightWorkers_
                                                        : std::size_t(_threadPool_.getNbThreads());
  const auto work = _weightWork_;
  const auto blockTarget = _weightBlocksPerThread_ * threads;
  _usesDynamicWeights_ = _weightScheduling_ == CpuWeightScheduling::Dynamic
                        and threads > 1 and model.eventWeights.size() >= blockTarget;
  _weightWorkerStats_.assign(threads, {});
  auto makeRanges = [&](std::size_t count_, bool keepNonempty_){
    std::vector<EventRange> ranges(count_);
    std::size_t cursor{0}, completed{0};
    for( std::size_t part = 0; part < count_; ++part ){
      auto& range = ranges[part];
      range.begin = cursor;
      const auto initialWork = completed;
      const auto target = (work / count_) * (part + 1) + (work % count_) * (part + 1) / count_;
      // A very expensive event cannot be split. Still leave at least one
      // event for every subsequent dynamic block, avoiding empty queue entries.
      const auto limit = model.eventWeights.size() - (keepNonempty_ ? count_ - part - 1 : 0);
      while( cursor < limit and (part + 1 == count_ or completed < target
                                 or (keepNonempty_ and cursor == range.begin)) ){
        completed += 1 + model.eventWeights[cursor++].dialCount;
      }
      range.end = cursor;
      range.dialReferences = completed - initialWork - (range.end - range.begin);
    }
    return ranges;
  };
  _weightRanges_ = makeRanges(threads, false);
  _weightBlocks_ = _usesDynamicWeights_ ? makeRanges(blockTarget, true) : std::vector<EventRange>{};
  if( _allWeightResponsesCached_ ){
    if( _usesDynamicWeights_ ){
      _weightJob_ = model.hasReweightCap ? &CpuBackend::calculateEventWeightsKernel<true, true, true>
                                       : &CpuBackend::calculateEventWeightsKernel<true, false, true>;
    }
    else{
      _weightJob_ = model.hasReweightCap ? &CpuBackend::calculateEventWeightsKernel<true, true, false>
                                       : &CpuBackend::calculateEventWeightsKernel<true, false, false>;
    }
  }
  else{
    if( _usesDynamicWeights_ ){
      _weightJob_ = model.hasReweightCap ? &CpuBackend::calculateEventWeightsKernel<false, true, true>
                                       : &CpuBackend::calculateEventWeightsKernel<false, false, true>;
    }
    else{
      _weightJob_ = model.hasReweightCap ? &CpuBackend::calculateEventWeightsKernel<false, true, false>
                                       : &CpuBackend::calculateEventWeightsKernel<false, false, false>;
    }
  }
  LogInfo << "CPU reweight layout: " << model.eventWeights.size() << " events, "
          << model.eventWeights.size() * sizeof(BackendEventWeightDescriptor) << " hot descriptor bytes, "
          << model.eventDialIndices.size() * sizeof(std::uint32_t) << " dial index bytes, "
          << _cachedDialCount_ << "/" << model.dials.size() << " cached dials, "
          << "all event responses cached=" << _allWeightResponsesCached_ << ", shared model owners=" << _engineView_.use_count()
          << "." << std::endl;
  LogInfo << "CPU weight scheduling: " << (_usesDynamicWeights_ ? "Dynamic" : "Fixed")
          << " (requested " << _weightScheduling_ << ", " << _weightBlocks_.size()
          << " automatic dynamic blocks)." << std::endl;
}

void Backends::CpuBackend::calculateEventWeightsThread(int iThread_) {
  (this->*_weightJob_)(iThread_);
}

template<bool allResponsesCached, bool useReweightCap, bool dynamicScheduling>
void Backends::CpuBackend::calculateEventWeightsKernel(int iThread_) {
  const auto& model = _engineView_->propagation;
  auto reweightRange = [&](std::size_t begin_, std::size_t end_){
    auto reweight = [&](const auto& dials_){
      auto evaluate = [this, &model, &dials_](std::uint32_t dial_){
        return _isCachedDial_[dial_] ? _cachedDialResponses_[dial_]
            : Semantics::evalDialResponse(model, dials_[dial_], *_activeInputs_);
      };
      if( _useInterleavedWeights_ ){
        CpuWeightKernels::reweightInterleaved<allResponsesCached, useReweightCap>(
            model.eventWeights.data(), model.eventDialIndices.data(), _cachedDialResponses_.data(),
            _activeResult_->eventWeights.data(), begin_, end_, model.maxReweight, evaluate);
        return;
      }
      CpuWeightKernels::reweight<allResponsesCached, useReweightCap>(
        model.eventWeights.data(), model.eventDialIndices.data(), _cachedDialResponses_.data(),
        _activeResult_->eventWeights.data(), begin_, end_, model.maxReweight, evaluate);
    };
    if constexpr( allResponsesCached ){ reweight(model.dials); }
    else{ withDials(reweight); }
  };
  WeightWorkerStats stats;
  if constexpr( dynamicScheduling ){
    while( true ){
      // Only block ownership is shared. Inputs are immutable during the job;
      // workers write disjoint result slots and the pool joins before use.
      const auto block = _nextWeightBlock_.fetch_add(1, std::memory_order_relaxed);
      if( block >= _weightBlocks_.size() ){ break; }
      const auto& range = _weightBlocks_[block];
      reweightRange(range.begin, range.end);
      stats.events += range.end - range.begin;
      stats.dialReferences += range.dialReferences;
      ++stats.blocks;
    }
  }
  else{
    const auto& range = _weightRanges_[iThread_];
    reweightRange(range.begin, range.end);
    stats.events = range.end - range.begin;
    stats.dialReferences = range.dialReferences;
    stats.blocks = stats.events != 0;
  }
  _weightWorkerStats_[iThread_] = stats;
}

void Backends::CpuBackend::calculateHistograms(Result& result_, const PropagationInputs& inputs_, bool reuseMoments_) {
  auto timerScope = _histogramStageTimer_.scopeTime();

  const auto& propagation = _engineView_->propagation;
  const int nThreads = _threadPool_.getNbThreads();
  if( not reuseMoments_ ){
    const auto binCount = propagation.totalBins + propagation.samples.size() + propagation.additiveResponseSources.size();
    _threadHistogramSums_.resize(nThreads);
    _threadHistogramSumSquares_.resize(nThreads);
    for( int iThread = 0; iThread < nThreads; ++iThread ){
      _threadHistogramSums_[iThread].assign(binCount, 0.);
      _threadHistogramSumSquares_[iThread].assign(binCount, 0.);
    }
    _activeResult_ = &result_;
    if( _profiler_ ){ _profiler_->beginStage(CpuBackendProfiler::Stage::Histograms); }
    _threadPool_.runJob("CpuBackend::calculateHistograms");
    if( _profiler_ ){ _profiler_->endStage(CpuBackendProfiler::Stage::Histograms); }
    _activeResult_ = nullptr;
  }

  result_.outsideSums.assign(propagation.samples.size(), 0.);
  result_.outsideSumSquares.assign(propagation.samples.size(), 0.);
  result_.histSums.assign(propagation.totalBins, 0.);
  result_.histSumSquares.assign(propagation.totalBins, 0.);
  for( int iBin = 0 ; iBin < propagation.totalBins ; iBin++ ){
    for( int iThread = 0 ; iThread < nThreads ; iThread++ ){
      result_.histSums[iBin] += _threadHistogramSums_[iThread][iBin];
      result_.histSumSquares[iBin] += _threadHistogramSumSquares_[iThread][iBin];
    }
  }
  for( std::size_t iSample = 0; iSample < propagation.samples.size(); ++iSample ){
    for( int iThread = 0; iThread < nThreads; ++iThread ){
      result_.outsideSums[iSample] += _threadHistogramSums_[iThread][propagation.totalBins + iSample];
      result_.outsideSumSquares[iSample] += _threadHistogramSumSquares_[iThread][propagation.totalBins + iSample];
    }
  }
  if( not propagation.additiveResponseSources.empty() ){ applyAdditiveResponse(result_, inputs_.parameters); }
}

void Backends::CpuBackend::calculateHistogramsThread(int iThread_) {
  const auto& propagation = _engineView_->propagation;
  const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      iThread_, _threadPool_.getNbThreads(), propagation.events.size()
  );
  auto& histSums = _threadHistogramSums_[iThread_];
  auto& histSumSquares = _threadHistogramSumSquares_[iThread_];
  const auto additiveOffset = propagation.totalBins + propagation.samples.size();
  const auto& weights = _activeResult_->eventWeights;
  if( not _additiveHistogramSlots_.empty() ){
    for( auto i = bounds.beginIndex; i < bounds.endIndex; ++i ){
      const auto slot = _additiveHistogramSlots_[i];
      if( slot == std::numeric_limits<std::uint32_t>::max() ){ continue; }
      const double weight = weights[i];
      histSums[slot] += weight;
      histSumSquares[slot] += weight * weight;
    }
    return;
  }
  if( not _requiresEventBinning_ and propagation.additiveResponseSources.empty() ){
    for( auto i = bounds.beginIndex; i < bounds.endIndex; ++i ){
      const auto& event = propagation.events[i];
      if( event.globalBinIndex < 0 ){ continue; }
      const double weight = weights[event.resultIndex];
      histSums[event.globalBinIndex] += weight;
      histSumSquares[event.globalBinIndex] += weight * weight;
    }
    return;
  }
  for( auto i = bounds.beginIndex; i < bounds.endIndex; ++i ){
    const auto& event = propagation.events[i];
    const double weight = weights[event.resultIndex];
    if( event.additiveResponseSource >= 0 ){
      const auto slot = additiveOffset + event.additiveResponseSource;
      histSums[slot] += weight;
      histSumSquares[slot] += weight * weight;
      continue;
    }
    if( event.samplePosition < propagation.samples.size() ){
      const auto& sample = propagation.samples[event.samplePosition];
      if( sample.useDynamicBinning or sample.binning.isSmoothed ){
        if( not sample.binning.isSmoothed ){
          const int bin = _eventState_.bins[event.resultIndex];
          if( bin >= 0 ){
            histSums[sample.binOffset + bin] += weight;
            histSumSquares[sample.binOffset + bin] += weight * weight;
          }
          continue;
        }
        for( const auto& contribution : _eventState_.contributions[event.resultIndex] ){
          const std::size_t bin = contribution.binIndex < 0 ? propagation.totalBins + event.samplePosition
              : sample.binOffset + contribution.binIndex;
          double value = weight * contribution.fraction;
          histSums[bin] += value;
          histSumSquares[bin] += value * value;
        }
        continue;
      }
    }
    if( event.globalBinIndex < 0 ){ continue; }
    histSums[event.globalBinIndex] += weight;
    histSumSquares[event.globalBinIndex] += weight * weight;
  }
}

void Backends::CpuBackend::calculateHistogramsFromEvents(Result& result_, const PropagationInputs& inputs_) {
  Semantics::calculateHistograms(
      result_.histSums,
      result_.histSumSquares,
      _engineView_->propagation,
      inputs_
  );
}

void Backends::CpuBackend::calculateLikelihood(Result& result_) {
  auto timerScope = _likelihoodHostTimer_.scopeTime();

  result_.likelihood = Semantics::calculateLikelihood(
      _engineView_->likelihood,
      result_.histSums,
      result_.histSumSquares
  );
}

const Backends::EventState& Backends::CpuBackend::getEventStateHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  return _eventState_;
}

const std::vector<double>& Backends::CpuBackend::getOutsideSumsHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  return _lastResult_.outsideSums;
}

const std::vector<double>& Backends::CpuBackend::getOutsideSumSquaresHostView(const PropagationToken& token_) const {
  LogThrowIf(not isCurrentToken(token_), "Invalid CpuBackend propagation token.");
  return _lastResult_.outsideSumSquares;
}
