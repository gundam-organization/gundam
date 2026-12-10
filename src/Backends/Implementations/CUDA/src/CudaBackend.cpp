#include "CudaBackend.h"
#include "CudaWeightModel.h"
#include "PropagationResult.h"
#include "LikelihoodModel.h"
#include "CudaGradientModel.h"
#include "ProducerGradientPublications.h"
#include "Semantics/BackendHostPropagation.h"

#ifdef GUNDAM_USING_CUDA
#include "CudaDeviceContext.h"
#include "CudaWorkerBuffer.h"

#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
  using Clock = std::chrono::steady_clock;
  double elapsed(Clock::time_point start_) { return std::chrono::duration<double>(Clock::now() - start_).count(); }
}

struct Backends::CudaBackendImpl {
  std::shared_ptr<const EngineView> engineView{};
  PropagationResult result{};
  EventState eventState{};
  bool hasEventState{false};
  mutable bool gradientValidated{false};
  bool hostDialBuffersReleased{false};
  std::size_t dialCount{0}, payloadCount{0};
  std::vector<std::size_t> producerDials{};
  std::vector<std::size_t> producerInputCounts{};
  std::vector<double> producerSlopes{};
  bool producerSlopesValid{false};
  bool hasSmoothedBinning{false};
  BackendTimingSummary timing{};
  BackendTimingSummary buildTiming{};
  BackendTimingTotals totals{};
  JsonType diagnostics{{"available", false}};
#ifdef GUNDAM_USING_CUDA
  std::unique_ptr<CudaDeviceContext> context{};
#endif
};

Backends::CudaBackend::CudaBackend() : _impl_(std::make_unique<CudaBackendImpl>()) {}
Backends::CudaBackend::~CudaBackend() = default;

bool Backends::CudaBackend::isCompiled() {
#ifdef GUNDAM_USING_CUDA
  return true;
#else
  return false;
#endif
}

bool Backends::CudaBackend::isAvailable() {
#ifdef GUNDAM_USING_CUDA
  int deviceCount = 0;
  return cudaGetDeviceCount(&deviceCount) == cudaSuccess and deviceCount > 0;
#else
  return false;
#endif
}

WorkerBufferFactory Backends::CudaBackend::getWorkerBufferFactory() const {
#ifdef GUNDAM_USING_CUDA
  const int deviceIndex = _deviceIndex_;
  return [deviceIndex](std::size_t count_){ return makeCudaWorkerBuffer(count_, deviceIndex); };
#else
  return {};
#endif
}

std::string Backends::CudaBackend::getName() const { return "CUDA/" + _propagationMode_.toString(); }

void Backends::CudaBackend::configureImpl() {
  _impl_ = std::make_unique<CudaBackendImpl>();
  _deviceIndex_ = 0;
  _likelihoodBlockSize_ = 0;
  _reusePrediction_ = true;
  _enableBinFactorization_ = true;
  _compactDials_ = true;
  _eventWeightMode_ = CudaEventWeightMode::sparseGroups;
  _eventWeightSparseFraction_ = 0.25;
  _propagationMode_ = CudaPropagationMode::cachedResponses;
  _weightLayout_ = CudaWeightLayout::warpInterleaved;
  _config_.clearFields();
  _config_.defineFields({{"name"}, {"deviceIndex"}, {"propagationMode"}, {"weightLayout"}, {"likelihoodBlockSize"}, {"reusePrediction"}, {"compactDials"}, {"eventWeightMode"}, {"eventWeightSparseFraction"}, {"enableBinFactorization"}});
  _config_.checkConfiguration();
  // fillValue tolerates conversion errors; explicit device/mode selections must
  // not silently fall back to defaults when they are malformed.
  if( const auto* deviceIndex = _config_.getJsonEntry("deviceIndex") ){
    if( not deviceIndex->is_number_integer() or *deviceIndex < 0
        or *deviceIndex > std::numeric_limits<int>::max() ){
      throw std::runtime_error("CudaBackend: deviceIndex must be a nonnegative integer within the int range.");
    }
  }
  if( const auto* mode = _config_.getJsonEntry("propagationMode") ){
    if( not mode->is_string() ){ throw std::runtime_error("CudaBackend: propagationMode must be a string."); }
  }
  if( const auto* size = _config_.getJsonEntry("likelihoodBlockSize") ){
    if( not size->is_number_integer() or (*size != 0 and *size != 32 and *size != 64 and *size != 128 and *size != 256) ){
      throw std::runtime_error("CudaBackend: likelihoodBlockSize must be 0 (automatic), 32, 64, 128 or 256.");
    }
  }
  if( const auto* reuse = _config_.getJsonEntry("reusePrediction") ){
    if( not reuse->is_boolean() ){ throw std::runtime_error("CudaBackend: reusePrediction must be a boolean."); }
  }
  if( const auto* factor = _config_.getJsonEntry("enableBinFactorization") ){
    if( not factor->is_boolean() ){ throw std::runtime_error("CudaBackend: enableBinFactorization must be a boolean."); }
  }
  if( const auto* compact = _config_.getJsonEntry("compactDials") ){
    if( not compact->is_boolean() ){ throw std::runtime_error("CudaBackend: compactDials must be a boolean."); }
  }
  if( const auto* mode = _config_.getJsonEntry("eventWeightMode") ){
    if( not mode->is_string() ){ throw std::runtime_error("CudaBackend: eventWeightMode must be a string."); }
  }
  _config_.fillEnum(_eventWeightMode_, "eventWeightMode");
  if( _eventWeightMode_ != CudaEventWeightMode::dense and _eventWeightMode_ != CudaEventWeightMode::coverage
      and _eventWeightMode_ != CudaEventWeightMode::sparseGroups ){
    throw std::runtime_error("CudaBackend: eventWeightMode must be dense, coverage or sparseGroups.");
  }
  if( const auto* fraction = _config_.getJsonEntry("eventWeightSparseFraction") ){
    if( not fraction->is_number() or not std::isfinite(fraction->get<double>())
        or fraction->get<double>() <= 0. or fraction->get<double>() > 1. ){
      throw std::runtime_error("CudaBackend: eventWeightSparseFraction must be in (0,1].");
    }
  }
  _config_.fillValue(_eventWeightSparseFraction_, "eventWeightSparseFraction");
  _config_.fillValue(_compactDials_, "compactDials");
  _config_.fillValue(_likelihoodBlockSize_, "likelihoodBlockSize");
  _config_.fillValue(_reusePrediction_, "reusePrediction");
  _config_.fillValue(_enableBinFactorization_, "enableBinFactorization");
  _config_.fillValue(_deviceIndex_, "deviceIndex");
  _config_.fillEnum(_propagationMode_, "propagationMode");
  if( const auto* layout = _config_.getJsonEntry("weightLayout") ){
    if( not layout->is_string() ){ throw std::runtime_error("CudaBackend: weightLayout must be a string."); }
  }
  _config_.fillEnum(_weightLayout_, "weightLayout");
  if( _weightLayout_ != CudaWeightLayout::eventMajor and _weightLayout_ != CudaWeightLayout::warpInterleaved ){
    throw std::runtime_error("CudaBackend: weightLayout must be eventMajor or warpInterleaved.");
  }
  if( _propagationMode_ != CudaPropagationMode::cachedResponses and _propagationMode_ != CudaPropagationMode::recomputeResponses ){
    throw std::runtime_error("CudaBackend: propagationMode must be cachedResponses or recomputeResponses.");
  }
}

void Backends::CudaBackend::initializeDevice() {
#ifdef GUNDAM_USING_CUDA
  if( not _impl_->context ){ _impl_->context = std::make_unique<CudaDeviceContext>(_deviceIndex_); }
#else
  throw std::runtime_error("CUDA support was not compiled. Configure GUNDAM with -DWITH_CUDA_LIB=ON and a CUDA toolkit.");
#endif
}

void Backends::CudaBackend::initializeImpl() { initializeDevice(); }

Backends::BackendCapabilities Backends::CudaBackend::getCapabilities() const {
  BackendCapabilities out;
  out.supportsGpu = isCompiled();
  out.supportsEventWeights = isCompiled();
  out.supportsHistograms = isCompiled();
  out.supportsLikelihood = isCompiled();
  out.supportsLikelihoodGradient = isCompiled();
  out.supportsObservableTransforms = isCompiled();
  out.supportsDynamicBinning = isCompiled();
  out.deviceName = isCompiled() ? "CUDA not initialized" : "CUDA support not compiled";
#ifdef GUNDAM_USING_CUDA
  if( _impl_->context ){ out.deviceName = _impl_->context->getDeviceName(); }
#endif
  return out;
}

const Backends::EngineView& Backends::CudaBackend::getEngineView() const {
  if( not _impl_->engineView ){ throw std::runtime_error("CudaBackend has not been built."); }
  return *_impl_->engineView;
}

void Backends::CudaBackend::build(const EngineView& engineView_) { buildShared(std::make_shared<EngineView>(engineView_)); }

void Backends::CudaBackend::buildShared(std::shared_ptr<const EngineView> engineView_) {
  _impl_->gradientValidated = false;
  _impl_->hostDialBuffersReleased = false;
  _impl_->dialCount = _impl_->payloadCount = 0;
  _impl_->producerInputCounts.clear();
  _impl_->producerDials.clear(); _impl_->producerSlopes.clear(); _impl_->producerSlopesValid = false;
  invalidateResult();
  _impl_->engineView.reset();
  _impl_->hasEventState = false;
  _impl_->hasSmoothedBinning = false;
  _impl_->eventState = {};
  _impl_->buildTiming = {};
  _impl_->timing = {};
  _impl_->totals = {};
  _impl_->diagnostics = {{"available", false}};
  if( not engineView_ ){ throw std::runtime_error("CudaBackend requires a model."); }
  const auto& model = engineView_->propagation;
  _impl_->dialCount = model.dials.size();
  _impl_->payloadCount = model.dialPayloads.size();
  for( std::size_t i = 0; i < model.dials.size(); ++i ){
    const auto& dial = model.dials[i];
    if( dial.type != BackendDialType::ExternalWeight and not isTableDial(dial.type) ){ continue; }
    _impl_->producerDials.push_back(i);
    _impl_->producerInputCounts.push_back(dial.inputCount);
  }
  const auto start = Clock::now();
  LogInfo << "Packing CUDA event model and execution indices on CPU..." << std::endl;
  const bool factorBins = _enableBinFactorization_ and _reusePrediction_ and _propagationMode_ == CudaPropagationMode::cachedResponses;
  const auto packed = makeCudaWeightModel(*engineView_, _weightLayout_ == CudaWeightLayout::warpInterleaved,
      _compactDials_, _eventWeightMode_ != CudaEventWeightMode::dense, factorBins);
  _impl_->buildTiming.buildCompatibilityScanSeconds = elapsed(start);
  // Smaller blocks expose more independent work for short binned likelihoods.
  // This is a starting policy, not a V100 performance claim; benchmark overrides
  // allow measuring occupancy/register tradeoffs without changing arithmetic.
  const unsigned int likelihoodBlockSize = _likelihoodBlockSize_ != 0 ? _likelihoodBlockSize_
      : (engineView_->propagation.totalBins <= 8192 ? 64u : 256u);
  initializeDevice();
#ifdef GUNDAM_USING_CUDA
  LogInfo << "Allocating CUDA buffers and uploading events, dials, binning and likelihood to GPU..." << std::endl;
  const auto uploadStart = Clock::now();
  _impl_->context->build(packed, engineView_->propagation, engineView_->likelihood, likelihoodBlockSize, static_cast<int>(_eventWeightMode_.value), _eventWeightSparseFraction_);
  _impl_->buildTiming.buildBufferUploadSeconds = elapsed(uploadStart);
  LogInfo << "CUDA buffers ready: " << engineView_->propagation.events.size() << " events, "
          << engineView_->propagation.dials.size() << " dials, "
          << engineView_->propagation.totalBins << " bins ("
          << _impl_->buildTiming.buildBufferUploadSeconds << " s)." << std::endl;
#endif
  _impl_->engineView = std::move(engineView_);
  _impl_->hasEventState = packed.hasEventState;
  _impl_->hasSmoothedBinning = packed.hasSmoothedBinning;
  _impl_->result.outsideSums.assign(packed.samples.size(), 0.);
  _impl_->result.outsideSumSquares.assign(packed.samples.size(), 0.);
  std::vector<std::size_t> parameterEventGroupCounts;
  if( packed.eventUpdateIndex.available() ){
    const auto& offsets = packed.eventUpdateIndex.offsets;
    parameterEventGroupCounts.reserve(offsets.size() - 1);
    for( std::size_t i = 1; i < offsets.size(); ++i ){ parameterEventGroupCounts.push_back(offsets[i] - offsets[i - 1]); }
  }
  _impl_->diagnostics = {
      {"likelihoodExecution", hasPortableLikelihood(getEngineView().likelihood) ? "device" : "host"},
      {"requestedLikelihoodBlockSize", _likelihoodBlockSize_}, {"likelihoodBlockSize", likelihoodBlockSize},
      {"likelihoodReduction", "parallel256"}, {"reusePrediction", _reusePrediction_},
      {"binFactorizationEnabled", not packed.binFactors.dials.empty()},
      {"factoredBinCount", packed.binFactorDependencies.factoredBins},
      {"multiFactorBinCount", packed.binFactorDependencies.multiFactorBins},
      {"factoredParameterCount", packed.binFactorDependencies.reusableParameters},
      {"factoredExternalBlockCount", packed.binFactorDependencies.reusableExternalBlocks},
      {"eventWeightMode", _eventWeightMode_.toString()},
      {"eventWeightSparseFraction", _eventWeightSparseFraction_},
      {"eventUpdateIndexAvailable", packed.eventUpdateIndex.available()},
      {"eventUpdateIndexBytes", packed.eventUpdateIndex.bytes()},
      {"eventUpdateIndexBuildSeconds", packed.eventUpdateIndex.buildSeconds},
      {"parameterEventGroupCounts", parameterEventGroupCounts},
      {"eventUpdateIndexFallback", packed.eventUpdateIndex.fallback},
      {"parameterEventCounts", packed.eventUpdateIndex.parameterEventCounts},
      {"requestedCompactDials", _compactDials_},
      {"compactDials", not packed.compactDialFields.empty()},
      {"compactDialFallback", packed.compactDialFallback},
      {"compactDialPolicies", packed.compactDialPolicies.size()},
      {"deviceDialDescriptorBytes", packed.compactDialFields.empty()
          ? packed.dials.size() * sizeof(BackendDialDescriptor)
          : packed.compactDialFields.size() * sizeof(std::uint32_t) + packed.compactDialPolicies.size() * sizeof(BackendDialDescriptor)},
      {"available", true}, {"events", packed.events.size()}, {"uniqueDials", packed.dials.size()},
      {"graphDials", std::count_if(packed.dials.begin(), packed.dials.end(),
          [](const auto& dial_){ return dial_.type == BackendDialType::Graph; })},
      {"surfaceDials", packed.dials.size() - packed.surfaceOffset},
      {"formulaPrograms", packed.formulaPrograms.size()},
      {"formulaInstructions", packed.formulaInstructions.size()},
      {"compositePrograms", packed.compositePrograms.size()},
      {"compositeInstructions", packed.compositeInstructions.size()},
      {"compositeInstances", packed.compositeInstances.size()},
      {"compositeNodeDataBytes", packed.compositeNodeData.size() * sizeof(std::size_t)},
      {"originalCompositeInstructions", getEngineView().propagation.compositeInstructions.size()},
      {"compositeTemplateBytes", packed.compositePrograms.size() * sizeof(NativeCompositeTemplate)
          + packed.compositeInstructions.size() * sizeof(CompositeInstruction)
          + packed.compositeInputs.size() * sizeof(BackendDialInputDescriptor)},
      {"fastCompositeInstances", std::count_if(packed.compositeInstances.begin(), packed.compositeInstances.end(),
          [&](const auto& instance_){ return packed.compositePrograms[instance_.programIndex].isChain; })},
      {"fastFormulaPrograms", std::count_if(packed.formulaPrograms.begin(), packed.formulaPrograms.end(),
          [](const auto& program_){ return program_.nativePlan.kernel != NativeFormulaKernel::Interpreter; })},
      {"programScratchBytes", packed.programScratchSize * sizeof(double)},
      {"programKernel", packed.onlyFastPrograms ? "fast" : (packed.compositePrograms.empty() and packed.formulaPrograms.empty() ? "none" : "mixed")},
      {"multiInputDependencyGroups", packed.multiInputGroups.size()},
      {"observableResponses", packed.variableResponses.size()},
      {"hasEventState", packed.hasEventState},
      {"hasSmoothedBinning", packed.hasSmoothedBinning},
      {"surfaceDependencyGroups", packed.surfaceGroups.size()},
      {"externalDials", packed.externalDialCount},
      {"externalWeightBlocks", packed.externalWeightBlocks.size()},
      {"tableTerms", packed.tableTerms.size()},
      {"requestedWeightLayout", _weightLayout_.toString()},
      {"weightLayout", packed.eventDialStride == 32 ? "warpInterleaved" : "eventMajor"},
      {"originalEventDialIndices", getEngineView().propagation.eventDialIndices.size()},
      {"packedEventDialIndices", packed.eventDialIndices.size()},
      {"packedEventDialIndexBytes", packed.eventDialIndices.size() * sizeof(std::uint32_t)},
      {"device", getCapabilities().deviceName}};
  // Inventory is built once, outside propagation and evaluation timers.
  JsonType types = JsonType::object();
  const char* typeNames[] = {"Norm", "Shift", "CompactSpline", "UniformSpline", "MonotonicSpline",
      "GeneralSpline", "Graph", "ExternalWeight", "Bilinear", "Bicubic", "Tabulated", "Kriged", "Composite", "Formula"};
  std::map<BackendDialType, std::map<std::size_t, std::size_t>> payloadSizes;
  std::map<BackendDialType, std::size_t> occurrences;
  const auto& original = getEngineView().propagation;
  for( auto index : original.eventDialIndices ){ ++occurrences[original.dials[index].type]; }
  for( const auto& dial : packed.dials ){ ++payloadSizes[dial.type][dial.payloadSize]; }
  for( const auto& entry : payloadSizes ){
    JsonType sizes = JsonType::array();
    std::size_t count = 0, elements = 0;
    for( const auto& size : entry.second ){
      sizes.push_back({{"elements", size.first}, {"dials", size.second}});
      count += size.second; elements += size.first * size.second;
    }
    types[typeNames[static_cast<unsigned>(entry.first)]] = {
        {"uniqueDials", count}, {"eventOccurrences", occurrences[entry.first]},
        {"payloadSizeDistribution", sizes}, {"referencedPayloadBytes", elements * sizeof(double)}};
  }
  std::map<std::size_t, std::size_t> eventSizes;
  for( const auto& event : original.eventWeights ){ ++eventSizes[event.dialCount]; }
  JsonType counts = JsonType::array();
  for( const auto& entry : eventSizes ){ counts.push_back({{"dialsPerEvent", entry.first}, {"events", entry.second}}); }
  _impl_->diagnostics["weightInventory"] = {
      {"dialTypes", types}, {"dialsPerEventDistribution", counts},
      {"payloadBufferBytes", packed.payloads.size() * sizeof(double)},
      {"dialDescriptorBytes", packed.dials.size() * sizeof(BackendDialDescriptor)},
      {"inputDescriptorBytes", packed.inputs.size() * sizeof(BackendDialInputDescriptor)},
      {"responseBufferBytes", packed.dials.size() * sizeof(double)},
      {"note", "Referenced payload bytes count shared ranges repeatedly; payloadBufferBytes is allocated storage. Event occurrences exclude observable-only references."}};
  _impl_->timing = _impl_->buildTiming;
}

std::string Backends::CudaBackend::getDiagnostics() const { return _impl_->diagnostics.dump(); }

bool Backends::CudaBackend::releaseHostDialDescriptors(EngineView& view_, bool prepareGradient_) {
  auto& model = view_.propagation;
  if( &view_ != _impl_->engineView.get() or model.dials.empty() ){ return false; }
#ifdef GUNDAM_USING_CUDA
  if( prepareGradient_ ){ _impl_->context->prepareGradient(view_); }
#endif
  auto release = [](auto& buffer_){
    using Buffer = std::decay_t<decltype(buffer_)>;
    const auto bytes = buffer_.capacity() * sizeof(typename Buffer::value_type);
    Buffer{}.swap(buffer_);
    return bytes;
  };
  const auto bytes = release(model.dials) + release(model.dialPayloads)
      + release(model.compositePrograms) + release(model.compositeInstructions)
      + release(model.compositeInputs) + release(model.formulaPrograms) + release(model.formulaInputs);
  _impl_->hostDialBuffersReleased = true;
  _impl_->gradientValidated = prepareGradient_;
  LogInfo << "Released " << bytes << " bytes of host dial buffers after CUDA upload." << std::endl;
  return true;
}

void Backends::CudaBackend::updateDataHistograms(std::shared_ptr<const EngineView> engineView_) {
  if( not engineView_ or engineView_.get() != _impl_->engineView.get() ){
    throw std::runtime_error("CUDA data updates require the existing shared engine layout.");
  }
  invalidateResult();
  _impl_->gradientValidated = false;
#ifdef GUNDAM_USING_CUDA
  _impl_->context->updateDataHistograms(engineView_->likelihood);
#endif
}

void Backends::CudaBackend::invalidateResult() const {
  _impl_->result.token.isValid = false;
  _impl_->result.status = {};
#ifdef GUNDAM_USING_CUDA
  if( _impl_->context ){ _impl_->context->invalidate(); }
#endif
}

Backends::PropagationToken Backends::CudaBackend::requestPropagation(const PropagationInputs& inputs_) {
  // Every request invalidates earlier tokens, including requests that fail input
  // validation. Successful requests retain the device response cache.
  _impl_->result.token.isValid = false;
  _impl_->result.status = {};
  _impl_->timing = _impl_->buildTiming;
  const auto start = Clock::now();
  try{
    const auto& view = getEngineView();
    inputs_.validate(view.propagation, _impl_->dialCount, [&](std::size_t index_){
      return std::binary_search(_impl_->producerDials.begin(), _impl_->producerDials.end(), index_);
    });
    _impl_->producerSlopes.clear(); _impl_->producerSlopesValid = true;
    visitProducerGradientPublications(_impl_->dialCount, inputs_, _impl_->producerDials,
        [&](std::size_t position_, std::size_t){ return _impl_->producerInputCounts[position_]; },
        [&](std::size_t, std::size_t, const std::vector<double>* row_, bool valid_){
      _impl_->producerSlopesValid = _impl_->producerSlopesValid and valid_;
      if( row_ ) _impl_->producerSlopes.insert(_impl_->producerSlopes.end(),row_->begin(),row_->end());
    });
    for( double value : inputs_.hostVariables ){
      if( not std::isfinite(value) ){ throw std::runtime_error("CudaBackend: host observables must be finite."); }
    }
    for( double value : inputs_.parameters.values ){
      if( not std::isfinite(value) ){ throw std::runtime_error("CudaBackend: parameter values must be finite."); }
    }
#ifdef GUNDAM_USING_CUDA
    _impl_->context->propagate(inputs_,
        _propagationMode_ == CudaPropagationMode::recomputeResponses, _reusePrediction_, _impl_->timing);
#else
    initializeDevice();
#endif
    auto& result = _impl_->result;
    result.status.backend = BackendStatus::Ready;
    result.status.eventWeights = OutputState::ReadyOnDevice;
    result.status.histograms = OutputState::ReadyOnDevice;
    result.status.eventState = _impl_->hasEventState ? OutputState::ReadyOnDevice : OutputState::NotRequested;
    result.status.sampleLikelihoods = OutputState::Failed;
    result.status.statLikelihood = OutputState::Failed;
    if( not view.likelihood.empty() ){
      if( hasPortableLikelihood(view.likelihood) ){
#ifdef GUNDAM_USING_CUDA
        result.likelihood = _impl_->context->readLikelihood();
        _impl_->timing.likelihoodReadbackBytes = sizeof(double);
#endif
      }
      else{
        readHistograms();
        const auto likelihoodStart = Clock::now();
        result.likelihood = Semantics::calculateLikelihood(view.likelihood, result.histSums, result.histSumSquares);
        _impl_->timing.likelihoodHostSeconds = elapsed(likelihoodStart);
      }
      result.status.statLikelihood = OutputState::ReadyOnHost;
    }
    if( _nextTokenId_ == 0 ){ throw std::runtime_error("CudaBackend token sequence exhausted."); }
    result.token = {_nextTokenId_++, true};
    _impl_->timing.uniqueDialCount = _impl_->dialCount;
    _impl_->timing.cachedDialCount = _propagationMode_ == CudaPropagationMode::cachedResponses ? _impl_->dialCount : 0;
    _impl_->timing.eventDialIndexCount = view.propagation.eventDialIndices.size();
    _impl_->timing.splineScalarCount = _impl_->payloadCount;
    auto& totals = _impl_->totals;
    ++totals.propagationCount;
    _impl_->timing.propagationWallSeconds = elapsed(start);
    totals.propagationSeconds += _impl_->timing.propagationWallSeconds;
    totals.cachedDialSeconds += _impl_->timing.cachedDialStageSeconds;
    totals.eventWeightsSeconds += _impl_->timing.eventWeightsStageSeconds;
    totals.histogramSeconds += _impl_->timing.histogramStageSeconds;
    totals.likelihoodSeconds += _impl_->timing.likelihoodHostSeconds + _impl_->timing.likelihoodDeviceSeconds;
    return result.token;
  }
  catch(...){ invalidateResult(); throw; }
}

bool Backends::CudaBackend::isCurrentToken(const PropagationToken& token_) const {
  return token_.isValid and _impl_->result.token.isValid and token_.id == _impl_->result.token.id;
}

void Backends::CudaBackend::requireToken(const PropagationToken& token_) const {
  if( not isCurrentToken(token_) ){ throw std::runtime_error("Invalid CudaBackend propagation token."); }
}

Backends::PropagationStatus Backends::CudaBackend::getStatus(const PropagationToken& token_) const {
  return isCurrentToken(token_) ? _impl_->result.status : PropagationStatus{};
}

bool Backends::CudaBackend::isReady(const PropagationToken& token_) const {
  return isCurrentToken(token_) and _impl_->result.status.backend == BackendStatus::Ready;
}

// requestPropagation synchronizes its private stream; no work remains pending.
void Backends::CudaBackend::wait(const PropagationToken& token_) { requireToken(token_); }

void Backends::CudaBackend::readWeights() const {
  if( _impl_->result.status.eventWeights == OutputState::ReadyOnHost ){ return; }
#ifdef GUNDAM_USING_CUDA
  const auto start = Clock::now();
  try{ _impl_->context->readWeights(_impl_->result.eventWeights); }
  catch(...){ invalidateResult(); throw; }
  _impl_->timing.eventWeightReadbackSeconds += elapsed(start);
  _impl_->timing.eventWeightReadbackBytes += _impl_->result.eventWeights.size() * sizeof(double);
  _impl_->result.status.eventWeights = OutputState::ReadyOnHost;
#else
  throw std::runtime_error("CUDA support not compiled.");
#endif
}

void Backends::CudaBackend::readHistograms() const {
  if( _impl_->result.status.histograms == OutputState::ReadyOnHost ){ return; }
#ifdef GUNDAM_USING_CUDA
  const auto start = Clock::now();
  try{ _impl_->context->readHistograms(_impl_->result.histSums, _impl_->result.histSumSquares,
                                         _impl_->result.outsideSums, _impl_->result.outsideSumSquares); }
  catch(...){ invalidateResult(); throw; }
  _impl_->timing.histogramReadbackSeconds += elapsed(start);
  _impl_->timing.histogramReadbackBytes += 2 * (_impl_->result.histSums.size()
      + (_impl_->hasSmoothedBinning ? _impl_->result.outsideSums.size() : 0)) * sizeof(double);
  _impl_->result.status.histograms = OutputState::ReadyOnHost;
#else
  throw std::runtime_error("CUDA support not compiled.");
#endif
}

void Backends::CudaBackend::readEventState() const {
  if( not _impl_->hasEventState ){ throw std::runtime_error("CudaBackend: no observable state in this model."); }
  if( _impl_->result.status.eventState == OutputState::ReadyOnHost ){ return; }
#ifdef GUNDAM_USING_CUDA
  const auto start = Clock::now();
  try{ _impl_->timing.eventStateReadbackBytes += _impl_->context->readEventState(_impl_->eventState); }
  catch(...){ invalidateResult(); throw; }
  _impl_->timing.eventStateReadbackSeconds += elapsed(start);
  _impl_->result.status.eventState = OutputState::ReadyOnHost;
#else
  throw std::runtime_error("CUDA support not compiled.");
#endif
}

void Backends::CudaBackend::materialize(const PropagationToken& token_, OutputRequest output_) {
  requireToken(token_);
  if( output_ == OutputRequest::EventState ){ readEventState(); }
  else if( output_ == OutputRequest::EventWeights ){ readWeights(); }
  else if( output_ == OutputRequest::Histograms ){ readHistograms(); }
  else if( output_ == OutputRequest::StatLikelihood ){ (void)getLikelihood(token_); }
  else{ throw std::runtime_error("CudaBackend: requested output is not supported."); }
}

double Backends::CudaBackend::getLikelihood(const PropagationToken& token_) const {
  requireToken(token_);
  if( _impl_->result.status.statLikelihood != OutputState::ReadyOnHost ){
    throw std::runtime_error("CudaBackend: likelihood is not available for this model.");
  }
  return _impl_->result.likelihood;
}

const std::vector<double>& Backends::CudaBackend::getEventWeightsHostView(const PropagationToken& token_) const {
  requireToken(token_); readWeights(); return _impl_->result.eventWeights;
}
const std::vector<double>& Backends::CudaBackend::getHistogramSumsHostView(const PropagationToken& token_) const {
  requireToken(token_); readHistograms(); return _impl_->result.histSums;
}
const std::vector<double>& Backends::CudaBackend::getHistogramSumSquaresHostView(const PropagationToken& token_) const {
  requireToken(token_); readHistograms(); return _impl_->result.histSumSquares;
}
const Backends::EventState& Backends::CudaBackend::getEventStateHostView(const PropagationToken& token_) const {
  requireToken(token_); readEventState(); return _impl_->eventState;
}
const std::vector<double>& Backends::CudaBackend::getOutsideSumsHostView(const PropagationToken& token_) const {
  requireToken(token_); readHistograms(); return _impl_->result.outsideSums;
}
const std::vector<double>& Backends::CudaBackend::getOutsideSumSquaresHostView(const PropagationToken& token_) const {
  requireToken(token_); readHistograms(); return _impl_->result.outsideSumSquares;
}
Backends::BackendDeviceView Backends::CudaBackend::getDeviceView(const PropagationToken& token_) const {
  requireToken(token_);
#ifdef GUNDAM_USING_CUDA
  try{ return _impl_->context->getDeviceView(); }
  catch(...){ invalidateResult(); throw; }
#else
  return {};
#endif
}
Backends::BackendTimingSummary Backends::CudaBackend::getLastTimingSummary() const { return _impl_->timing; }
Backends::BackendTimingTotals Backends::CudaBackend::getTimingTotals() const { return _impl_->totals; }

Backends::BackendResourceUsage Backends::CudaBackend::getResourceUsage() const {
#ifdef GUNDAM_USING_CUDA
  if( _impl_->context ){ return _impl_->context->getResourceUsage(); }
#endif
  return {};
}

void Backends::CudaBackend::validateLikelihoodGradient() const {
  if( !_impl_->gradientValidated ){
    if( _impl_->hostDialBuffersReleased ){
#ifdef GUNDAM_USING_CUDA
      if( not _impl_->context->hasGradientBuffers() ){
        throw std::runtime_error("CUDA analytic gradients require rebuilding the backend model.");
      }
#endif
      validateGradientLikelihood(getEngineView().likelihood);
    }
    else{ validateCudaGradient(getEngineView()); }
    _impl_->gradientValidated = true;
  }
}
std::vector<double> Backends::CudaBackend::getLikelihoodGradient(const PropagationToken& token_) {
  requireToken(token_);
  validateLikelihoodGradient();
  if( !std::isfinite(getLikelihood(token_)) ) throw std::runtime_error("Cannot differentiate a non-finite CUDA likelihood.");
#ifdef GUNDAM_USING_CUDA
  try{
    if( !_impl_->producerSlopesValid ) throw std::runtime_error("CUDA gradient requires current finite producer Jacobians with matching input dimensions.");
    return _impl_->context->readGradient(getEngineView(),_impl_->producerSlopes,_impl_->timing);
  }
  catch(...){ invalidateResult(); throw; }
#else
  throw std::runtime_error("CUDA support not compiled.");
#endif
}
