#include "CpuBackend.h"
#include "DeviceWeightModel.h"
#ifdef GUNDAM_TEST_MPS_AVAILABLE
#include "MpsBackend.h"
#endif
#ifdef GUNDAM_TEST_CUDA_DEVICE
#include "CudaBackend.h"
#endif
#include "AdditiveResponseSource.h"
#include "ExternalWeightDialFactory.h"
#include "ExternalWeightDispatcher.h"
#include "Graph.h"
#include "GundamGlobals.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
  Backends::EngineView makeExternalModel() {
    using namespace Backends;
    EngineView view;
    auto& model = view.propagation;
    model.parameterCount = 2;
    model.totalBins = 2;
    model.externalWeightBlocks = {{0, 2}, {2, 1}};
    model.dialInputs = {{0}, {1}};
    BackendDialDescriptor norm;
    norm.type = BackendDialType::Norm;
    norm.inputCount = 1;
    BackendDialDescriptor shared;
    shared.type = BackendDialType::ExternalWeight;
    shared.inputCount = 2; // Producer dependencies do not constrain device evaluation.
    shared.externalWeightIndex = 1;
    shared.hasMinResponse = true;
    shared.minResponse = 0.;
    shared.hasMaxResponse = true;
    shared.maxResponse = 2.;
    BackendDialDescriptor second = shared;
    second.externalBlockIndex = 1;
    second.externalWeightIndex = 0;
    second.hasMinResponse = false;
    second.hasMaxResponse = false;
    BackendDialDescriptor first = shared;
    first.externalWeightIndex = 0;
    model.dials = {norm, shared, second, first};
    model.eventDialIndices = {0, 1, 2, 1, 0, 3};
    for( std::size_t iEvent = 0; iEvent < 3; ++iEvent ){
      EventView event;
      BackendEventWeightDescriptor eventWeight;
      event.resultIndex = iEvent;
      event.globalBinIndex = iEvent == 2 ? 1 : 0;
      eventWeight.firstDial = iEvent == 0 ? 0 : (iEvent == 1 ? 3 : 4);
      eventWeight.dialCount = iEvent == 0 ? 3 : (iEvent == 1 ? 1 : 2);
      model.events.emplace_back(event);
      model.eventWeights.emplace_back(eventWeight);
    }
    LikelihoodSampleView sample;
    sample.dataSums = {0., 0.};
    sample.evalBin = [](double data_, double pred_, double err_, int){
      return (pred_ - data_) * (pred_ - data_) + err_ * err_;
    };
    view.likelihood.samples.emplace_back(sample);
    return view;
  }

  void checkPropagation(Backends::Backend& backend_, const Backends::PropagationInputs& inputs_,
                        const std::vector<double>& expected_, bool device_, std::size_t blocks_, std::size_t values_) {
    using namespace Backends;
    auto token = backend_.requestPropagation(inputs_);
    ASSERT_TRUE(token.isValid);
    backend_.wait(token);
    if( device_ ){
      ASSERT_EQ(backend_.getStatus(token).eventWeights, OutputState::ReadyOnDevice);
      const auto timing = backend_.getLastTimingSummary();
      EXPECT_EQ(timing.externalWeightUploadBlocks, blocks_);
      std::size_t scalarBytes = sizeof(float);
#ifdef GUNDAM_TEST_MPS_AVAILABLE
      if( JsonType::parse(static_cast<MpsBackend&>(backend_).getDiagnostics())["path"] == "eventPropagation" ){
        scalarBytes = 2 * sizeof(float); // Compensated observable scalars.
      }
#endif
      EXPECT_EQ(timing.externalWeightUploadBytes, values_ * scalarBytes);
    }
    backend_.materialize(token, OutputRequest::EventWeights);
    const auto& weights = backend_.getEventWeightsHostView(token);
    ASSERT_EQ(weights.size(), expected_.size());
    for( std::size_t i = 0; i < weights.size(); ++i ){ EXPECT_NEAR(weights[i], expected_[i], 1e-6); }
    const auto& sums = backend_.getHistogramSumsHostView(token);
    const auto& squares = backend_.getHistogramSumSquaresHostView(token);
    ASSERT_EQ(sums.size(), 2);
    EXPECT_NEAR(sums[0], expected_[0] + expected_[1], 1e-6);
    EXPECT_NEAR(sums[1], expected_[2], 1e-6);
    EXPECT_NEAR(squares[0], expected_[0]*expected_[0] + expected_[1]*expected_[1], 1e-6);
    EXPECT_NEAR(squares[1], expected_[2]*expected_[2], 1e-6);
    EXPECT_NEAR(backend_.getLikelihood(token), sums[0]*sums[0] + sums[1]*sums[1] + squares[0] + squares[1], 1e-6);
  }

  void exerciseBackend(Backends::Backend& backend_, bool device_) {
    GundamGlobals::setNumberOfThreads(2);
    auto model = makeExternalModel();
    backend_.build(model);
    std::vector<double> first{0.25, 3.};
    std::vector<double> second{-0.5};
    Backends::PropagationInputs inputs;
    inputs.parameters.values = {2., 42.};
    inputs.externalWeights = {{first.data(), first.size(), 0, 1}, {second.data(), second.size(), 2, 1}};
    checkPropagation(backend_, inputs, {-2., 2., 0.5}, device_, 2, 3);
    checkPropagation(backend_, inputs, {-2., 2., 0.5}, device_, 0, 0);
    first[0] = 0.5;
    first[1] = 1.5;
    ++inputs.externalWeights[0].generation;
    checkPropagation(backend_, inputs, {-1.5, 1.5, 1.}, device_, 1, 2);
    inputs.parameters.values[0] = 4.;
    checkPropagation(backend_, inputs, {-3., 1.5, 2.}, device_, 0, 0);
    second[0] = 0.;
    ++inputs.externalWeights[1].generation;
    checkPropagation(backend_, inputs, {0., 1.5, 2.}, device_, 1, 1);
    // Rebuilding must invalidate every uploaded generation.
    backend_.build(model);
    checkPropagation(backend_, inputs, {0., 1.5, 2.}, device_, 2, 3);
    inputs.externalWeights[0].count = 1;
    EXPECT_THROW(backend_.requestPropagation(inputs), std::runtime_error);
    inputs.externalWeights[0].count = first.size();
    // External-only models need no device parameter buffer contents.
    model.propagation.parameterCount = 0;
    model.propagation.dialInputs.clear();
    model.propagation.dials.erase(model.propagation.dials.begin()); // Remove the now unused parameter dial.
    model.propagation.eventDialIndices = {0, 1, 0, 2};
    model.propagation.eventWeights[0].firstDial = 0;
    model.propagation.eventWeights[0].dialCount = 2;
    model.propagation.eventWeights[1].firstDial = 2;
    model.propagation.eventWeights[1].dialCount = 1;
    model.propagation.eventWeights[2].firstDial = 3;
    model.propagation.eventWeights[2].dialCount = 1;
    inputs.parameters.values.clear();
    backend_.build(model);
    checkPropagation(backend_, inputs, {0., 1.5, 0.5}, device_, 2, 3);
  }

  class TestExternalWorker : public ExternalWeightWorker {
  public:
    double value{2.};
    bool fail{false};
    const double* getMappedValues() const { return getWeightBuffer()->ptr; }
  private:
    void evaluateImpl(const DialInputBuffer&) override {
      if( fail ){ throw std::runtime_error("Worker failure"); }
      std::fill_n(getWeightBuffer()->ptr, getWeightCount(), value);
    }
  };
}

TEST(ExternalWeightBackend, Cpu) {
  Backends::CpuBackend backend;
  exerciseBackend(backend, false);
}

TEST(ExternalWeightBackend, CpuAdditiveResponseRefreshesOnPublicationAndMigrationChanges) {
  using namespace Backends;
  GundamGlobals::setNumberOfThreads(2);
  auto view = makeExternalModel();
  auto& model = view.propagation;
  auto source = std::make_shared<AdditiveResponseSource>();
  auto curve = std::make_shared<Graph>();
  curve->buildDial(std::vector<DialUtils::DialPoint>{{0., 0.}, {1., 1.}});
  source->origin = 1;
  source->destinations = {1};
  source->parameterIndices = {0};
  source->curves.push_back({0, 1, std::move(curve)});
  model.hasAdditiveResponse = true;
  model.additiveResponseParameters = {1};
  model.additiveResponseSources.push_back({std::move(source), 0});
  model.events.back().additiveResponseSource = 0;
  CpuBackend backend;
  backend.build(view);

  std::vector<double> first{.25, 3.};
  std::vector<double> second{-.5};
  PropagationInputs inputs;
  inputs.parameters.values = {2., 1.};
  inputs.externalWeights = {{first.data(), first.size(), 0, 1}, {second.data(), second.size(), 2, 1}};
  auto check = [&](double eventWeight_, double coefficient_){
    const auto token = backend.requestPropagation(inputs);
    EXPECT_DOUBLE_EQ(backend.getEventWeightsHostView(token).back(), eventWeight_);
    const double prediction = eventWeight_ * coefficient_;
    EXPECT_DOUBLE_EQ(backend.getHistogramSumsHostView(token)[1], prediction);
    EXPECT_DOUBLE_EQ(backend.getHistogramSumSquaresHostView(token)[1], prediction * prediction);
  };
  check(.5, 1.);
  ++inputs.externalWeights[0].generation;
  check(.5, 1.);
  EXPECT_EQ(backend.getLastTimingSummary().eventWeightsStageSeconds, 0.);
  inputs.parameters.values[1] = .5;
  check(.5, .5);
  EXPECT_EQ(backend.getLastTimingSummary().eventWeightsStageSeconds, 0.);
  first[0] = .75;
  ++inputs.externalWeights[0].generation;
  check(1.5, .5);
  inputs.parameters.values[0] = 4.;
  check(3., .5);
  backend.build(view);
  check(3., .5);
}

#if defined(GUNDAM_TEST_MPS_AVAILABLE) || defined(GUNDAM_TEST_CUDA_DEVICE)
namespace {
void checkAdditiveManySources(Backends::Backend& backend_) {
  using namespace Backends;
  const auto previousThreadCount = GundamGlobals::getNbCpuThreads();
  GundamGlobals::setNumberOfThreads(3);
  EngineView view;
  auto& model = view.propagation;
  model.totalBins = 2;
  model.parameterCount = 2;
  model.hasAdditiveResponse = true;
  model.additiveResponseParameters = {0, 1};
  auto curve = std::make_shared<Graph>();
  curve->buildDial(std::vector<DialUtils::DialPoint>{{0., 0.}, {1., 1.}});
  auto diagonal = std::make_shared<Graph>();
  diagonal->buildDial(std::vector<DialUtils::DialPoint>{{0., 1.}, {1., 1.}});
  for( int parameter = 0; parameter < 2; ++parameter ){
    auto source = std::make_shared<AdditiveResponseSource>();
    source->origin = 0;
    source->destinations = {0, 1};
    source->parameterIndices = {parameter};
    source->curves = {{parameter, 0, diagonal}, {parameter, 1, curve}};
    // Trigger parallel coefficient updates and give each destination many edges.
    for( unsigned i = 0; i < 9001; ++i ){
      const auto index = model.events.size();
      EventView event;
      event.resultIndex = index;
      event.globalBinIndex = 0;
      event.additiveResponseSource = int(index);
      model.events.push_back(event);
      model.eventWeights.push_back({1e-3 * (1 + i % 7), 0, 0});
      model.additiveResponseSources.push_back({source, 0});
    }
  }
  LikelihoodSampleView sample;
  sample.dataSums = {40., 20.};
  sample.portableOptions.kind = LikelihoodKind::Poisson;
  view.likelihood.samples = {sample};
  CpuBackend cpu;
  cpu.build(view);
  backend_.build(view);
  GundamGlobals::setNumberOfThreads(previousThreadCount);

  PropagationInputs inputs;
  for( const auto& values : {std::vector<double>{.5, .25}, {.75, .25}, {.75, 0.}, {.5, .25}} ){
    inputs.parameters.values = values;
    const auto reference = cpu.requestPropagation(inputs);
    const auto candidate = backend_.requestPropagation(inputs);
    cpu.materialize(reference, OutputRequest::Histograms);
    backend_.materialize(candidate, OutputRequest::Histograms);
    for( int bin = 0; bin < model.totalBins; ++bin ){
      EXPECT_NEAR(backend_.getHistogramSumsHostView(candidate)[bin], cpu.getHistogramSumsHostView(reference)[bin], 1e-10);
      EXPECT_NEAR(backend_.getHistogramSumSquaresHostView(candidate)[bin],
                  cpu.getHistogramSumSquaresHostView(reference)[bin], 1e-12);
    }
    EXPECT_NEAR(backend_.getLikelihood(candidate), cpu.getLikelihood(reference), 1e-10);
  }
}

}
#endif

#ifdef GUNDAM_TEST_CUDA_DEVICE
TEST(ExternalWeightBackend, CudaAdditiveManySourcesMatchCpu) {
  Backends::CudaBackend backend;
  checkAdditiveManySources(backend);
}
#endif

#ifdef GUNDAM_TEST_MPS_AVAILABLE
TEST(ExternalWeightBackend, MpsAdditiveManySourcesMatchCpu) {
  Backends::MpsBackend backend;
  checkAdditiveManySources(backend);
}

TEST(ExternalWeightBackend, Mps) {
  Backends::MpsBackend backend;
  if( backend.getCapabilities().deviceName == "Metal unavailable" ){ GTEST_SKIP() << "Metal unavailable"; }
  exerciseBackend(backend, true);
}
#endif

TEST(ExternalWeightBackend, CommonPacking) {
  auto view = makeExternalModel();
  Backends::DeviceWeightModel packed;
  Backends::BackendTimingSummary timing;
  std::string reason;
  ASSERT_TRUE(Backends::packDeviceWeightModel(view.propagation, packed, timing, reason, "test")) << reason;
  ASSERT_EQ(packed.externalDialOccurrences.size(), 4);
  EXPECT_EQ(packed.externalDialOccurrences[0].weightIndex, 1);
  EXPECT_EQ(packed.externalDialOccurrences[1].weightIndex, 2);
  EXPECT_EQ(packed.externalDialOccurrences[2].weightIndex, 1);
  EXPECT_EQ(packed.externalDialOccurrences[3].weightIndex, 0);
}

TEST(ExternalWeightBackend, SharedStorageAndGeneration) {
  auto config = ConfigReader(JsonType::parse(R"({
    "useBinnedWeights": true,
    "inputEventVarList": ["x"],
    "binning": {"binningDefinition": [{"name": "x", "edges": [0, 1, 2]}]}
  })"));
  config.defineFields({{"useBinnedWeights"}, {"inputEventVarList"}, {"binning"}});
  auto worker = std::make_unique<TestExternalWorker>();
  worker->configure(config);
  worker->initialize();
  TestExternalWorker other;
  other.configure(config);
  other.initialize();
  DialInputBuffer input;
  auto dial = worker->makeBinnedDial(1);
  auto source = worker->getWeightSource();
  EXPECT_EQ(source->getGeneration(), 0);
  worker->updateWeights(input);
  EXPECT_EQ(source->data(), worker->getMappedValues());
  EXPECT_EQ(source->getGeneration(), 1);
  EXPECT_DOUBLE_EQ(dial->evalResponse(input), 2.);
  // A second live worker must have independent shared-memory names and storage.
  other.value = 7.;
  other.updateWeights(input);
  EXPECT_NE(other.getWeightSource()->data(), source->data());
  EXPECT_DOUBLE_EQ(source->data()[1], 2.);
  input.update(); // No parameter changed.
  worker->value = 3.;
  worker->updateWeights(input);
  EXPECT_EQ(source->getGeneration(), 1);
  EXPECT_DOUBLE_EQ(dial->evalResponse(input), 2.);
  DialInputBuffer changed;
  worker->updateWeights(changed);
  EXPECT_EQ(source->getGeneration(), 2);
  EXPECT_DOUBLE_EQ(dial->evalResponse(input), 3.);
  worker->fail = true;
  EXPECT_THROW(worker->updateWeights(changed), std::runtime_error);
  EXPECT_EQ(source->getGeneration(), 2);
  worker->fail = false;
  worker->value = 4.;
  worker->updateWeights(input); // Retry even when parameter values did not change.
  EXPECT_EQ(source->getGeneration(), 3);
  worker.reset();
  EXPECT_DOUBLE_EQ(dial->evalResponse(input), 4.); // Dispatcher retains the mapping.
}
