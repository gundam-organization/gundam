#include "CpuBackend.h"
#include "LikelihoodModel.h"
#include "Semantics/BackendHostPropagation.h"
#include "Semantics/BackendLikelihood.h"
#include "JointProbability.h"
#include "JointProbabilitySnapshot.h"
#ifdef GUNDAM_TEST_MPS_AVAILABLE
#include "MpsBackend.h"
#endif
#ifdef GUNDAM_TEST_CUDA_DEVICE
#include "CudaBackend.h"
#endif

#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace {
  using namespace Backends;
  using Math = LikelihoodSemantics::DoubleMath;
  std::unique_ptr<JointProbability::JointProbabilityBase> reference(const char* type_, JsonType config_ = JsonType::object()) {
    std::unique_ptr<JointProbability::JointProbabilityBase> out(JointProbability::makeJointProbability(type_));
    out->configure(ConfigReader(config_));
    return out;
  }
  LikelihoodOptions<double> options(const JointProbability::JointProbabilityBase& reference_) {
    auto snapshot = JointProbability::snapshotJointProbability(reference_, {});
    LikelihoodOptions<double> out;
    using Kind = JointProbability::JointProbabilitySnapshot::Kind;
    switch( snapshot.kind ){
      case Kind::Poisson: out.kind = LikelihoodKind::Poisson; break;
      case Kind::LeastSquares: out.kind = LikelihoodKind::LeastSquares; break;
      case Kind::BarlowBeeston2022: out.kind = LikelihoodKind::BarlowBeeston2022; break;
      case Kind::BarlowBeestonLiteGaussian: out.kind = LikelihoodKind::BarlowBeestonLiteGaussian; break;
      case Kind::BarlowBeestonLitePoisson: out.kind = LikelihoodKind::BarlowBeestonLitePoisson; break;
      default: out.kind = LikelihoodKind::Host;
    }
    out.lsqPoissonianApproximation = snapshot.lsqPoissonianApproximation;
    out.usePoissonLikelihood = snapshot.usePoissonLikelihood;
    out.throwIfInfLlh = snapshot.throwIfInfLlh;
    out.fractionalErrorLimit = snapshot.fractionalErrorLimit;
    out.expectedValueMinimum = snapshot.expectedValueMinimum;
    out.zeroDataTolerance = snapshot.zeroDataTolerance;
    out.ignoreZeroPrediction = snapshot.ignoreZeroPrediction;
    return out;
  }
  void same(double actual_, double expected_) {
    if( std::isinf(expected_) ){ EXPECT_EQ(actual_, expected_); }
    else if( std::isnan(expected_) ){ EXPECT_TRUE(std::isnan(actual_)); }
    else{ EXPECT_NEAR(actual_, expected_, 3e-13 * std::max(1e-30, std::abs(expected_))); }
  }
}

TEST(BackendLikelihood, DoubleMathPreservesBinary64LimitsAndSpecialValues) {
  using Limits = std::numeric_limits<double>;
  EXPECT_DOUBLE_EQ(Math::minimum(), Limits::min());
  EXPECT_DOUBLE_EQ(Math::logMinimum(), std::log(Limits::min()));
  EXPECT_EQ(Math::infinity(), Limits::infinity());
  EXPECT_TRUE(std::isnan(Math::invalid()));
  for( double value : {-Limits::max(), -Limits::min(), -Limits::denorm_min(), 0.,
                      Limits::denorm_min(), Limits::min(), Limits::max(),
                      -Limits::infinity(), Limits::infinity(), Limits::quiet_NaN()} ){
    EXPECT_EQ(Math::finite(value), std::isfinite(value));
  }
}

TEST(BackendLikelihood, PoissonMatchesUntouchedReferenceIncludingEmptyAndNegativeBins) {
  for( double tolerance : {0., 1e-8} ){
    auto ref = reference("PoissonLLH", {{"zeroDataTolerance", tolerance}});
    const auto config = options(*ref);
    for( double data : {-1., 0., 1e-8, 1., 17., 1e8} ){
      for( double pred : {-1., 0., 1e-8, 1., 17., 1e8} ){
        same(LikelihoodSemantics::evaluate<Math>(data, pred, 99., config), ref->eval(data, pred, 0., 0));
        same(LikelihoodSemantics::evaluateGradient<Math>(data, pred, 0., config).predictionGradient,
             ref->evalPredictionGradient(data, pred, 0., 0));
      }
    }
  }
}

TEST(BackendLikelihood, PoissonCanIgnoreExactlyZeroCurrentPrediction) {
  auto ref = reference("PoissonLLH", {{"ignoreZeroPrediction", true}});
  const auto config = options(*ref);
  for( const auto& [data, pred, expected] : std::array<std::array<double, 3>, 4>{{
      {1., 0., 0.}, {0., 0., 0.}, {0., 2., 4.}, {1., -1., Math::infinity()}}} ){
    EXPECT_EQ(ref->eval(data, pred, 0., 0), expected);
    EXPECT_EQ(LikelihoodSemantics::evaluate<Math>(data, pred, 0., config), expected);
  }
  EXPECT_GT(LikelihoodSemantics::evaluate<Math>(1., 1e-8, 0., config), 0.);
  EXPECT_EQ(LikelihoodSemantics::evaluateGradient<Math>(1., 0., 0., config).predictionGradient, 0.);
}

TEST(BackendLikelihood, Barlow2022MatchesReferenceAcrossOptionsAndNearMinimum) {
  for( bool poissonOnly : {false, true} ){
    for( double limit : {.5, 1., 1e150} ){
      auto ref = reference("BarlowLLH_BANFF_OA2021", {{"usePoissonLikelihood", poissonOnly}, {"fractionalErrorLimit", limit}, {"verboseLevel", -1}});
      const auto config = options(*ref);
      for( double data : {0., 1e-8, 1., 17., 655.82092932695639, 1e8} ){
        for( double shift : {-.9, -.05, -.009, -1e-7, -1e-10, 0., 1e-10, 1e-7, .009, .05, 1.} ){
          const double pred = data > 0. ? data*(1.+shift) : 5.;
          for( double variance : {0., 1e-8, .1, 1., 100.} ){
            SCOPED_TRACE(::testing::Message() << data << ", " << pred << ", " << variance << ", " << limit);
            same(LikelihoodSemantics::evaluate<Math>(data, pred, variance, config), ref->eval(data, pred, variance, 0));
          }
        }
      }
    }
  }
}

TEST(BackendLikelihood, Barlow2022PreservesThresholdAndFailurePolicy) {
  for( bool throws : {false, true} ){
    auto ref = reference("BarlowLLH_BANFF_OA2021", {{"throwIfInfLlh", throws}, {"verboseLevel", -1}});
    auto config = options(*ref);
    same(LikelihoodSemantics::evaluate<Math>(1., 0., 0., config), ref->eval(1., 0., 0., 0));
    EXPECT_EQ(LikelihoodSemantics::evaluate<Math>(0., 0., 0., config), 0.);
    auto bad = LikelihoodSemantics::evaluate<Math>(1., 1., std::numeric_limits<double>::infinity(), config);
    EXPECT_TRUE(throws ? std::isnan(bad) : std::isinf(bad));
    config.expectedValueMinimum = .1;
    EXPECT_EQ(LikelihoodSemantics::evaluate<Math>(1., .05, 0., config), 0.);
    // The compatibility threshold returns +inf even when throwIfInfLlh is true.
    EXPECT_EQ(LikelihoodSemantics::evaluate<Math>(1., 0., 0., config), std::numeric_limits<double>::infinity());
  }
}

TEST(BackendLikelihood, SnapshotKeepsPreviouslyCapturedNominalErrors) {
  Sample model, data;
  for( auto* sample : {&model, &data} ){
    sample->configure(ConfigReader(JsonType{{"name", "sample"}, {"binning", {{"binningDefinition", {{{"name", "X"}, {"edges", {0, 1}}}}}}}}));
  }
  SamplePair pair{&model, &data};
  model.getHistogram().getBinContentList()[0] = {20., 3.};
  auto ref = reference("BarlowLLH_BANFF_OA2021", {{"BBNoUpdateWeights", true}});
  auto before = JointProbability::snapshotJointProbability(*ref, pair);
  EXPECT_EQ(before.nominalVariances, std::vector<double>{9.});
  EXPECT_TRUE(std::isfinite(ref->evalWithPrediction(pair, 17., 20., 3., 0))); // Capture nominal.
  model.getHistogram().getBinContentList()[0] = {40., 11.};
  auto after = JointProbability::snapshotJointProbability(*ref, pair);
  EXPECT_TRUE(after.useNominalVariance);
  EXPECT_EQ(after.nominalVariances, before.nominalVariances);
}

namespace {
  EngineView likelihoodView(LikelihoodKind kind_, bool nominal_ = false, bool poissonOnly_ = false) {
    EngineView view;
    auto& model = view.propagation;
    model.totalBins = 530;
    model.parameterCount = 1;
    model.dialInputs = {{0}};
    BackendDialDescriptor norm;
    norm.inputCount = 1;
    model.dials.push_back(norm);
    for( int sampleIndex = 0; sampleIndex < 2; ++sampleIndex ){
      LikelihoodSampleView sample;
      sample.binOffset = sampleIndex * 265;
      sample.portableOptions = {kind_, LikelihoodIndex(poissonOnly_), LikelihoodIndex(nominal_), 1, 1e150, -1.};
      // A broken callback proves supported likelihoods never call host code.
      sample.evalBin = [](double, double, double, int) -> double { throw std::runtime_error("Host likelihood called"); };
      for( int bin = 0; bin < 265; ++bin ){
        const double weight = 1. + .01*bin;
        sample.dataSums.push_back(2.*weight);
        sample.ignoredBins.push_back(bin % 17 == 0);
        sample.nominalVariances.push_back(2.*weight*weight);
        for( int i = 0; i < 2; ++i ){
          EventView event;
          event.globalBinIndex = sample.binOffset + bin;
          event.resultIndex = model.events.size();
          model.events.push_back(event);
          model.eventWeights.push_back({weight, model.eventDialIndices.size(), 1});
          model.eventDialIndices.push_back(0);
        }
      }
      view.likelihood.samples.push_back(sample);
    }
    return view;
  }

  void checkResidentLikelihood(Backend& gpu_, bool metal_) {
    for( auto kind : {LikelihoodKind::Poisson, LikelihoodKind::BarlowBeeston2022,
                     LikelihoodKind::BarlowBeestonLiteGaussian, LikelihoodKind::BarlowBeestonLitePoisson} ){
      const bool lite = kind == LikelihoodKind::BarlowBeestonLiteGaussian || kind == LikelihoodKind::BarlowBeestonLitePoisson;
      for( int setting = 0; setting < (lite ? 1 : 4); ++setting ){
        const bool nominal = setting & 1;
        const bool poissonOnly = setting & 2;
        auto view = likelihoodView(kind, nominal, poissonOnly);
        gpu_.build(view);
        const char* type = kind == LikelihoodKind::Poisson ? "PoissonLLH"
            : kind == LikelihoodKind::BarlowBeestonLiteGaussian ? "BarlowBeestonLiteGaussian"
            : kind == LikelihoodKind::BarlowBeestonLitePoisson ? "BarlowBeestonLitePoisson" : "BarlowLLH_BANFF_OA2021";
        auto ref = kind == LikelihoodKind::Poisson || lite ? reference(type)
            : reference(type, {{"usePoissonLikelihood", poissonOnly}});
        auto stablePoisson = reference("BarlowLLH_BANFF_OA2021");
        PropagationToken previous;
        for( double parameter : {1.1, .8, 1., 1.+1e-6, 1.-1e-6} ){
          PropagationInputs inputs;
          inputs.parameters.values = {parameter};
          auto token = gpu_.requestPropagation(inputs);
          if( previous.isValid ){ EXPECT_FALSE(gpu_.isReady(previous)); }
          previous = token;
          double expected = 0.;
          for( const auto& sample : view.likelihood.samples ){
            for( int bin = 0; bin < int(sample.dataSums.size()); ++bin ){
              if( sample.ignoredBins[bin] ){ continue; }
              const double pred = sample.dataSums[bin] * parameter;
              const double variance = sample.nominalVariances[bin] * (nominal ? 1. : parameter*parameter);
              if( kind == LikelihoodKind::Poisson && std::abs(parameter - 1.) < .01 ){
                // The original Poisson expression cancels near the minimum;
                // the zero-variance 2022 reference provides a stable oracle.
                expected += stablePoisson->eval(sample.dataSums[bin], pred, 0., bin);
              }
              else{ expected += ref->eval(sample.dataSums[bin], pred, lite ? std::sqrt(variance) : variance, bin); }
            }
          }
          const double actual = gpu_.getLikelihood(token);
          const double tolerance = metal_ ? (std::abs(parameter-1.) < 1e-5 ? 1e-15 : 1e-9) : 1e-11;
          EXPECT_NEAR(actual, expected, tolerance);
          auto timing = gpu_.getLastTimingSummary();
          EXPECT_EQ(timing.histogramReadbackBytes, 0);
          EXPECT_EQ(timing.eventWeightReadbackBytes, 0);
          EXPECT_EQ(timing.likelihoodReadbackBytes, 8);
          EXPECT_EQ(timing.likelihoodHostSeconds, 0.);
          EXPECT_EQ(gpu_.getStatus(token).histograms, OutputState::ReadyOnDevice);
          // Explicit diagnostics still work, and don't change the objective.
          gpu_.materialize(token, OutputRequest::Histograms);
          EXPECT_EQ(gpu_.getHistogramSumsHostView(token).size(), 530);
          EXPECT_GT(gpu_.getLastTimingSummary().histogramReadbackBytes, 0);
          EXPECT_EQ(gpu_.getLikelihood(token), actual);
        }
      }
    }
  }
}

TEST(BackendLikelihood, CpuUsesPortableEvaluatorWithoutCallback) {
  CpuBackend cpu;
  auto view = likelihoodView(LikelihoodKind::BarlowBeeston2022);
  cpu.build(view);
  PropagationInputs inputs;
  inputs.parameters.values = {1.};
  EXPECT_EQ(cpu.getLikelihood(cpu.requestPropagation(inputs)), 0.);
}

namespace {
  void checkZeroPredictionAtCurrentPoint(Backend& backend_) {
    auto view = likelihoodView(LikelihoodKind::Poisson);
    for( auto& sample : view.likelihood.samples ){ sample.portableOptions.ignoreZeroPrediction = true; }
    backend_.build(view);
    PropagationInputs inputs;
    for( double norm : {0.5, 0., 0.5} ){
      inputs.parameters.values = {norm};
      const double value = backend_.getLikelihood(backend_.requestPropagation(inputs));
      if( norm == 0. ){ EXPECT_EQ(value, 0.); }
      else{ EXPECT_TRUE(std::isfinite(value)); EXPECT_GT(value, 0.); }
    }
  }
}

TEST(BackendLikelihood, CpuIgnoresZeroPredictionAtCurrentPoint) {
  CpuBackend backend;
  checkZeroPredictionAtCurrentPoint(backend);
}

#ifdef GUNDAM_TEST_MPS_AVAILABLE
TEST(BackendLikelihood, MetalIgnoresZeroPredictionAtCurrentPoint) {
  MpsBackend backend;
  checkZeroPredictionAtCurrentPoint(backend);
}
#endif

#ifdef GUNDAM_TEST_CUDA_DEVICE
TEST(BackendLikelihood, CudaIgnoresZeroPredictionAtCurrentPoint) {
  CudaBackend backend;
  checkZeroPredictionAtCurrentPoint(backend);
}
#endif

namespace {
  void checkDataHistogramUpdates(Backends::Backend& backend_, double tolerance_, bool releaseHostDials_ = false) {
    using namespace Backends;
    auto view = std::make_shared<EngineView>(likelihoodView(LikelihoodKind::BarlowBeestonLiteGaussian));
    backend_.buildShared(view);
    EXPECT_EQ(&backend_.getEngineView(), view.get());
    EngineView referenceView = *view;
    if( releaseHostDials_ ){
      ASSERT_TRUE(backend_.releaseHostDialDescriptors(*view, true));
      EXPECT_EQ(view->propagation.dials.capacity(), 0u);
    }
    PropagationInputs inputs;
    inputs.parameters.values = {1.};
    auto token = backend_.requestPropagation(inputs);
    backend_.wait(token);
    const double original = backend_.getLikelihood(token);
    auto* modelEvents = backend_.getEngineView().propagation.events.data();
    // Prime gradient buffers before updating, to catch stale gradient data.
    const auto oldGradient = backend_.getLikelihoodGradient(token);
    for( double factor : {1.2, .7, 1.} ){
      for( auto& sample : view->likelihood.samples ){
        for( std::size_t i = 0; i < sample.dataSums.size(); ++i ){
          sample.dataSums[i] = (2. + .02*i)*factor;
        }
      }
      const auto previous = token;
      backend_.updateDataHistograms(view);
      EXPECT_FALSE(backend_.isReady(previous));
      EXPECT_THROW((void)backend_.getLikelihood(previous), std::exception);
      EXPECT_EQ(backend_.getEngineView().propagation.events.data(), modelEvents);
      token = backend_.requestPropagation(inputs); // Identical MC parameters!
      backend_.wait(token);
      CpuBackend reference;
      referenceView.likelihood = view->likelihood;
      reference.build(referenceView);
      const auto refToken = reference.requestPropagation(inputs);
      EXPECT_NEAR(backend_.getLikelihood(token), reference.getLikelihood(refToken), tolerance_);
      const auto gradient = backend_.getLikelihoodGradient(token);
      const auto expectedGradient = reference.getLikelihoodGradient(refToken);
      ASSERT_EQ(gradient.size(), expectedGradient.size());
      for( std::size_t i = 0; i < gradient.size(); ++i ){
        EXPECT_NEAR(gradient[i], expectedGradient[i], tolerance_);
      }
      if( factor == 1. ){ EXPECT_NEAR(backend_.getLikelihood(token), original, tolerance_); }
      else{ EXPECT_GT(backend_.getLikelihood(token), original + 1.e-3); }
    }
  }
}

TEST(BackendLikelihood, CpuUpdatesDataWithoutRebuildingPropagation) {
  Backends::CpuBackend backend;
  checkDataHistogramUpdates(backend, 1.e-10);
}

TEST(BackendLikelihood, CpuFactorsFixedBinsAndKeepsDynamicPropagation) {
  EngineView view;
  auto& model = view.propagation;
  model.totalBins = 2;
  model.parameterCount = 2;
  model.dialInputs = {{0}, {1}};
  model.dials.resize(2);
  model.dials[0].inputCount = model.dials[1].inputCount = 1;
  model.dials[1].firstInput = 1;
  model.events.resize(2);
  model.events[0].globalBinIndex = model.events[1].globalBinIndex = 0;
  model.events[1].resultIndex = 1;
  model.eventWeights = {{2., 0, 2}, {3., 2, 1}};
  model.eventDialIndices = {0, 1, 0};
  LikelihoodSampleView likelihood;
  likelihood.dataSums = {7., 0.};
  likelihood.portableOptions.kind = LikelihoodKind::BarlowBeestonLiteGaussian;
  view.likelihood.samples = {likelihood};

  CpuBackend backend, reference;
  reference.configure(ConfigReader(JsonType{{"enableBinFactorization", false}}));
  backend.build(view);
  reference.build(view);
  PropagationInputs inputs;
  auto compare = [&](bool reuse_){
    const auto token = backend.requestPropagation(inputs);
    const auto expected = reference.requestPropagation(inputs);
    EXPECT_EQ(backend.getLastTimingSummary().eventWeightsStageSeconds == 0., reuse_);
    EXPECT_NEAR(backend.getLikelihood(token), reference.getLikelihood(expected), 1.e-12);
    EXPECT_EQ(backend.getHistogramSumsHostView(token), reference.getHistogramSumsHostView(expected));
    EXPECT_EQ(backend.getHistogramSumSquaresHostView(token), reference.getHistogramSumSquaresHostView(expected));
    EXPECT_EQ(backend.getEventWeightsHostView(token), reference.getEventWeightsHostView(expected));
  };
  inputs.parameters.values = {.5, 1.25};
  compare(false);
  inputs.parameters.values[0] = 1.5;
  compare(true);
  inputs.parameters.values[1] = .75;
  compare(false);
  inputs.parameters.values[0] = 2.;
  compare(true);

  SampleView sample;
  sample.useDynamicBinning = sample.readHostVariables = true;
  sample.binCount = 2;
  sample.binning.variableNames = {"x"};
  sample.binning.intervals = {{0, 0., 1.}, {0, 1., 2.}};
  sample.binning.bins = {{0, 0, 1}, {1, 1, 1}};
  model.samples = {sample};
  model.variableValues = {.25, .5};
  for( auto& event : model.events ){
    event.samplePosition = 0;
    event.binIndex = 0;
    event.firstVariable = event.resultIndex;
    event.variableCount = 1;
  }
  backend.build(view);
  reference.build(view);
  compare(false);
  inputs.parameters.values[0] = 1.25;
  inputs.hostVariables = {.25, 1.5};
  compare(false);
}

namespace {
  template<typename CheckReuse>
  void checkSharedSplineAndMultiInputFactorization(Backend& backend_, Backend& reference_, CheckReuse checkReuse_) {
    EngineView view;
    auto& model = view.propagation;
    model.totalBins = 3;
    model.parameterCount = 4;
    model.dialInputs = {{0}, {1}, {2}, {3}};
    model.dialPayloads = {0., 1., 1., .5, 1.5, .5, 2., 2., 0., 1., 0., 1., 1., 1.5, 1.25, 2.};
    BackendDialDescriptor spline, surface, norm;
    spline.type = BackendDialType::UniformSpline;
    spline.inputCount = 1;
    spline.payloadSize = 6;
    surface.type = BackendDialType::Bilinear;
    surface.firstInput = 1;
    surface.inputCount = 2;
    surface.payloadOffset = 6;
    surface.payloadSize = 10;
    norm.firstInput = 3;
    norm.inputCount = 1;
    model.dials = {spline, surface, norm, norm};
    model.events.resize(6);
    model.eventWeights = {{2., 0, 3}, {3., 3, 3}, {4., 6, 1}, {5., 7, 1}, {6., 8, 2}, {7., 10, 2}};
    // Bin 0 shares a spline and a surface. Dial 2 remains residual everywhere
    // because it is repeated in one event in bin 2.
    model.eventDialIndices = {0, 1, 2, 0, 1, 2, 1, 1, 2, 2, 2, 3};
    for( std::size_t i = 0; i < model.events.size(); ++i ){
      model.events[i].resultIndex = i;
      model.events[i].globalBinIndex = i / 2;
    }
    LikelihoodSampleView likelihood;
    likelihood.dataSums = {6., 9., 13.};
    likelihood.portableOptions.kind = LikelihoodKind::BarlowBeestonLiteGaussian;
    view.likelihood.samples = {likelihood};

    reference_.configure(ConfigReader(JsonType{{"enableBinFactorization", false}}));
    backend_.build(view);
    reference_.build(view);
    PropagationInputs inputs;
    auto compare = [&](bool reuse_){
      const auto token = backend_.requestPropagation(inputs);
      const auto expected = reference_.requestPropagation(inputs);
      checkReuse_(reuse_);
      for( auto output : {OutputRequest::Histograms, OutputRequest::EventWeights} ){
        backend_.materialize(token, output);
        reference_.materialize(expected, output);
      }
      same(backend_.getLikelihood(token), reference_.getLikelihood(expected));
      for( int bin = 0; bin < model.totalBins; ++bin ){
        same(backend_.getHistogramSumsHostView(token)[bin], reference_.getHistogramSumsHostView(expected)[bin]);
        same(backend_.getHistogramSumSquaresHostView(token)[bin], reference_.getHistogramSumSquaresHostView(expected)[bin]);
      }
      EXPECT_EQ(backend_.getEventWeightsHostView(token), reference_.getEventWeightsHostView(expected));
    };
    inputs.parameters.values = {.2, .3, .4, 1.};
    compare(false);
    inputs.parameters.values[0] = .8;
    compare(true);
    inputs.parameters.values[2] = .7;
    compare(true);
    inputs.parameters.values[0] = .4;
    inputs.parameters.values[1] = .6;
    compare(true);
    inputs.parameters.values[3] = 1.25;
    compare(false);
  }

  void checkBinFactorOverflow(Backend& backend_, Backend& reference_, double factor_, double residual_) {
    EngineView view;
    auto& model = view.propagation;
    model.totalBins = 1;
    model.parameterCount = 3;
    model.dialInputs = {{0}, {1}, {2}};
    model.dials.resize(4);
    for( std::size_t i = 0; i < model.dials.size(); ++i ){
      model.dials[i].firstInput = std::min(i, std::size_t(2));
      model.dials[i].inputCount = 1;
    }
    model.events.resize(2);
    model.events[0].globalBinIndex = model.events[1].globalBinIndex = 0;
    model.events[1].resultIndex = 1;
    model.eventWeights = {{1., 0, 3}, {2., 3, 3}};
    // The original product starts with the small residual, so both the final
    // event weight and its square fit even when the product of factors overflows.
    model.eventDialIndices = {2, 0, 1, 3, 0, 1};
    reference_.configure(ConfigReader(JsonType{{"enableBinFactorization", false}}));
    backend_.build(view);
    reference_.build(view);
    PropagationInputs inputs;
    for( const auto& values : {std::vector<double>{1., 1., 1.}, {factor_, factor_, residual_}, {2., 2., 1.}, {3., 2., 1.}} ){
      inputs.parameters.values = values;
      const auto token = backend_.requestPropagation(inputs);
      const auto expected = reference_.requestPropagation(inputs);
      backend_.materialize(token, OutputRequest::Histograms);
      reference_.materialize(expected, OutputRequest::Histograms);
      const auto sum = reference_.getHistogramSumsHostView(expected).at(0);
      const auto square = reference_.getHistogramSumSquaresHostView(expected).at(0);
      ASSERT_TRUE(std::isfinite(sum) and std::isfinite(square));
      same(backend_.getHistogramSumsHostView(token).at(0), sum);
      same(backend_.getHistogramSumSquaresHostView(token).at(0), square);
    }
  }
}

TEST(BackendLikelihood, CpuFactorsSharedSplineAndMultiInputDial) {
  CpuBackend backend, reference;
  checkSharedSplineAndMultiInputFactorization(backend, reference, [&](bool reuse_){
    EXPECT_EQ(backend.getLastTimingSummary().eventWeightsStageSeconds == 0., reuse_);
  });
}

TEST(BackendLikelihood, CpuBinFactorProductOverflowFallsBack) {
  CpuBackend backend, reference;
  checkBinFactorOverflow(backend, reference, 1.e180, 1.e-230);
}

namespace {
  template<typename CheckReuse>
  void checkPublishedDialFactorization(Backend& backend_, Backend& reference_, CheckReuse checkReuse_,
                                       bool sameBlock_, bool canReuse_) {
    EngineView view;
    auto& model = view.propagation;
    model.totalBins = 1;
    model.externalWeightBlocks = sameBlock_ ? std::vector<ExternalWeightBlockDescriptor>{{0, 3}}
        : std::vector<ExternalWeightBlockDescriptor>{{0, 2}, {2, 1}};
    model.tableTerms = {{0, .5}, {1, .5}};
    BackendDialDescriptor table, external;
    table.type = BackendDialType::Tabulated;
    table.tableTermCount = 2;
    external.type = BackendDialType::ExternalWeight;
    external.externalBlockIndex = sameBlock_ ? 0 : 1;
    external.externalWeightIndex = sameBlock_ ? 2 : 0;
    model.dials = {table, external};
    model.events.resize(2);
    model.events[0].globalBinIndex = model.events[1].globalBinIndex = 0;
    model.events[1].resultIndex = 1;
    model.eventWeights = {{2., 0, 2}, {3., 2, 1}};
    model.eventDialIndices = {0, 1, 0};

    reference_.configure(ConfigReader(JsonType{{"enableBinFactorization", false}}));
    backend_.build(view);
    reference_.build(view);
    double weights[] = {1., 1.5, .75};
    PropagationInputs inputs;
    inputs.externalWeights = {{weights, sameBlock_ ? 3u : 2u, 0, 1}};
    if( not sameBlock_ ){ inputs.externalWeights.push_back({weights + 2, 1, 2, 1}); }
    auto compare = [&](bool reuse_){
      const auto token = backend_.requestPropagation(inputs);
      const auto expected = reference_.requestPropagation(inputs);
      checkReuse_(reuse_);
      backend_.materialize(token, OutputRequest::Histograms);
      reference_.materialize(expected, OutputRequest::Histograms);
      EXPECT_EQ(backend_.getHistogramSumsHostView(token), reference_.getHistogramSumsHostView(expected));
      EXPECT_EQ(backend_.getHistogramSumSquaresHostView(token), reference_.getHistogramSumSquaresHostView(expected));
      // The producer may overwrite its borrowed block after requestPropagation().
      const double previous = std::exchange(weights[0], 99.);
      backend_.materialize(token, OutputRequest::EventWeights);
      reference_.materialize(expected, OutputRequest::EventWeights);
      EXPECT_EQ(backend_.getEventWeightsHostView(token), reference_.getEventWeightsHostView(expected));
      weights[0] = previous;
    };
    compare(false);
    weights[0] = 2.;
    ++inputs.externalWeights[0].generation;
    compare(canReuse_);
    weights[2] = 1.25;
    ++inputs.externalWeights[external.externalBlockIndex].generation;
    compare(false);
    weights[1] = .5;
    ++inputs.externalWeights[0].generation;
    compare(canReuse_);
  }

}

TEST(BackendLikelihood, CpuFactorsPublishedDialAndTracksResidualResponses) {
  CpuBackend backend, reference;
  checkPublishedDialFactorization(backend, reference, [&](bool reuse_){
    EXPECT_EQ(backend.getLastTimingSummary().eventWeightsStageSeconds == 0., reuse_);
  }, true, true);
}

#ifdef GUNDAM_TEST_MPS_AVAILABLE
TEST(BackendLikelihood, MetalFactorsSharedSplineAndMultiInputDial) {
  MpsBackend gpu, reference;
  checkSharedSplineAndMultiInputFactorization(gpu, reference, [&](bool reuse_){
    const auto state = JsonType::parse(gpu.getDiagnosticEventPropagationState());
    EXPECT_EQ(state.at("reusedResidualHistograms"), reuse_);
    EXPECT_EQ(state.at("updatedEventWeights"), not reuse_);
  });
}

TEST(BackendLikelihood, MetalBinFactorProductOverflowFallsBack) {
  MpsBackend gpu, reference;
  checkBinFactorOverflow(gpu, reference, 1.e21, 1.e-25);
}

TEST(BackendLikelihood, MetalFactorsPublishedDialAndTracksResidualBlocks) {
  for( bool sameBlock : {false, true} ){
    MpsBackend gpu, reference;
    checkPublishedDialFactorization(gpu, reference, [&](bool reuse_){
      const auto state = JsonType::parse(gpu.getDiagnosticEventPropagationState());
      EXPECT_EQ(state.at("reusedResidualHistograms"), reuse_);
      EXPECT_EQ(state.at("updatedEventWeights"), not reuse_);
    }, sameBlock, not sameBlock);
  }
}

TEST(BackendLikelihood, MpsUpdatesDataAndGradientBuffers) {
  Backends::MpsBackend backend;
  if( not backend.getCapabilities().supportsLikelihoodGradient ){ GTEST_SKIP() << "Metal is unavailable"; }
  checkDataHistogramUpdates(backend, 1.e-7);
}
#endif

#ifdef GUNDAM_TEST_CUDA_DEVICE
TEST(BackendLikelihood, CudaUpdatesDataAndGradientBuffers) {
  Backends::CudaBackend backend;
  checkDataHistogramUpdates(backend, 1.e-10, true);
}
#endif

#ifdef GUNDAM_TEST_MPS_AVAILABLE
TEST(BackendLikelihood, MetalPreservesInfinityEmptyBinsAndHostFallback) {
  MpsBackend gpu;
  auto view = likelihoodView(LikelihoodKind::Poisson);
  PropagationInputs inputs;
  inputs.parameters.values = {0.};
  gpu.build(view);
  auto token = gpu.requestPropagation(inputs);
  EXPECT_EQ(gpu.getLikelihood(token), std::numeric_limits<double>::infinity());
  EXPECT_EQ(gpu.getLastTimingSummary().histogramReadbackBytes, 0);
  // The zero-prediction Barlow branch uses the binary64 logarithmic floor.
  double expected = 0.;
  auto barlow = reference("BarlowLLH_BANFF_OA2021", {{"verboseLevel", -1}});
  for( auto& sample : view.likelihood.samples ){
    sample.portableOptions.kind = LikelihoodKind::BarlowBeeston2022;
    for( std::size_t bin = 0; bin < sample.dataSums.size(); ++bin ){
      if( !sample.ignoredBins[bin] ){ expected += barlow->eval(sample.dataSums[bin], 0., 0., bin); }
    }
  }
  gpu.build(view);
  EXPECT_NEAR(gpu.getLikelihood(gpu.requestPropagation(inputs)), expected, expected * 1e-12);
  for( auto& sample : view.likelihood.samples ){
    sample.ignoredBins.assign(sample.dataSums.size(), true);
  }
  gpu.build(view);
  token = gpu.requestPropagation(inputs);
  EXPECT_EQ(gpu.getLikelihood(token), 0.);
  // Rebuilding with an unsupported function restores the host fallback.
  for( auto& sample : view.likelihood.samples ){
    sample.ignoredBins.assign(sample.dataSums.size(), false);
    sample.portableOptions.kind = LikelihoodKind::Host;
    sample.evalBin = [](double, double pred_, double, int){ return pred_; };
  }
  gpu.build(view);
  inputs.parameters.values = {1.};
  token = gpu.requestPropagation(inputs);
  EXPECT_GT(gpu.getLikelihood(token), 0.);
  EXPECT_GT(gpu.getLastTimingSummary().histogramReadbackBytes, 0);
  EXPECT_EQ(gpu.getLastTimingSummary().likelihoodReadbackBytes, 0);
  // A sample containing no bins still has a well-defined zero total.
  for( auto& sample : view.likelihood.samples ){
    sample.portableOptions.kind = LikelihoodKind::Poisson;
    sample.dataSums.clear();
  }
  gpu.build(view);
  EXPECT_EQ(gpu.getLikelihood(gpu.requestPropagation(inputs)), 0.);
}

TEST(BackendLikelihood, MetalReusesPredictionAndInvalidatesForExternalWeights) {
  using namespace Backends;
  auto view = likelihoodView(LikelihoodKind::BarlowBeeston2022);
  // The second parameter has no effect on the prediction (e.g. penalty only).
  view.propagation.parameterCount = 2;
  view.propagation.externalWeightBlocks = {{0, 1}};
  auto& dial = view.propagation.dials[0];
  dial.type = BackendDialType::ExternalWeight;
  dial.externalWeightIndex = 0;
  MpsBackend gpu;
  gpu.build(view);
  gpu.setDiagnosticStageProfiling(true);
  double weight = 1.;
  PropagationInputs inputs;
  inputs.parameters.values = {1., 0.};
  inputs.externalWeights = {{&weight, 1, 0, 1}};
  auto first = gpu.requestPropagation(inputs);
  const double original = gpu.getLikelihood(first);
  EXPECT_TRUE(JsonType::parse(gpu.getDiagnosticEventPropagationState()).at("updatedPrediction"));
  inputs.parameters.values[1] = .2;
  auto reused = gpu.requestPropagation(inputs);
  EXPECT_EQ(gpu.getLikelihood(reused), original);
  EXPECT_FALSE(JsonType::parse(gpu.getDiagnosticEventPropagationState()).at("updatedPrediction"));
  auto stages = JsonType::parse(gpu.getDiagnosticStageGpuSeconds());
  EXPECT_EQ(stages.count("reduce_histogram_chunks_parallel"), 0);
  EXPECT_EQ(stages.count("evaluate_likelihood_partials"), 0);
  EXPECT_EQ(gpu.getLastTimingSummary().likelihoodReadbackBytes, 8);
  EXPECT_EQ(gpu.getLastTimingSummary().histogramReadbackBytes, 0);
  gpu.materialize(reused, OutputRequest::Histograms);
  EXPECT_EQ(gpu.getHistogramSumsHostView(reused).size(), 530);
  weight = 1.1;
  inputs.externalWeights[0].generation++;
  const auto changed = gpu.requestPropagation(inputs);
  EXPECT_GT(gpu.getLikelihood(changed), original);
  EXPECT_TRUE(JsonType::parse(gpu.getDiagnosticEventPropagationState()).at("updatedPrediction"));
  // Explicit binning invalidation also prevents reuse, even at identical weights.
  inputs.forceBinningUpdate = true;
  gpu.requestPropagation(inputs);
  EXPECT_TRUE(JsonType::parse(gpu.getDiagnosticEventPropagationState()).at("updatedPrediction"));
}

TEST(BackendLikelihood, MetalReusesFixedBinSumsAndMaterializesCurrentWeights) {
  EngineView view;
  auto& model = view.propagation;
  model.totalBins = 1;
  model.parameterCount = 2;
  model.dialInputs = {{0}, {1}};
  model.dials.resize(2);
  model.dials[0].inputCount = model.dials[1].inputCount = 1;
  model.dials[1].firstInput = 1;
  model.events.resize(2);
  model.events[0].globalBinIndex = model.events[1].globalBinIndex = 0;
  model.events[1].resultIndex = 1;
  model.eventWeights = {{2., 0, 2}, {3., 2, 1}};
  model.eventDialIndices = {0, 1, 0};
  LikelihoodSampleView sample;
  sample.dataSums = {7.};
  sample.portableOptions.kind = LikelihoodKind::BarlowBeestonLiteGaussian;
  view.likelihood.samples = {sample};
  MpsBackend gpu, reference;
  reference.configure(ConfigReader(JsonType{{"enableBinFactorization", false}}));
  gpu.build(view);
  reference.build(view);
  gpu.setDiagnosticStageProfiling(true);
  PropagationInputs inputs;
  auto compare = [&](double factor_, double residual_, bool reuse_){
    inputs.parameters.values = {factor_, residual_};
    const auto token = gpu.requestPropagation(inputs);
    const auto expected = reference.requestPropagation(inputs);
    const auto state = JsonType::parse(gpu.getDiagnosticEventPropagationState());
    EXPECT_EQ(state.at("reusedResidualHistograms"), reuse_);
    EXPECT_EQ(state.at("updatedEventWeights"), not reuse_);
    const auto stages = JsonType::parse(gpu.getDiagnosticStageGpuSeconds());
    EXPECT_EQ(stages.contains("propagate_event_state"), not reuse_);
    EXPECT_NEAR(gpu.getLikelihood(token), reference.getLikelihood(expected), 1.e-12);
    for( auto output : {OutputRequest::Histograms, OutputRequest::EventWeights} ){
      gpu.materialize(token, output);
      reference.materialize(expected, output);
    }
    EXPECT_EQ(gpu.getHistogramSumsHostView(token), reference.getHistogramSumsHostView(expected));
    EXPECT_EQ(gpu.getHistogramSumSquaresHostView(token), reference.getHistogramSumSquaresHostView(expected));
    EXPECT_EQ(gpu.getEventWeightsHostView(token), reference.getEventWeightsHostView(expected));
  };
  compare(.5, 1.25, false);
  compare(1.5, 1.25, true);
  compare(1.5, .75, false);
  compare(2., .75, true);
  inputs.forceBinningUpdate = true;
  // The output buffer now holds full products. A forced rebuild must recreate residuals.
  const auto rebuilt = gpu.requestPropagation(inputs);
  gpu.materialize(rebuilt, OutputRequest::Histograms);
  EXPECT_EQ(gpu.getHistogramSumsHostView(rebuilt), (std::vector<double>{9.}));
  EXPECT_EQ(gpu.getHistogramSumSquaresHostView(rebuilt), (std::vector<double>{45.}));
}

TEST(BackendLikelihood, MetalBarlowResolvesLowRatesNearTheMinimum) {
  using namespace Backends;
  auto ref = reference("BarlowLLH_BANFF_OA2021");
  for( double data : {1e-12, 1e-8, 1e-4, 1., 1e8} ){
    for( double shift : {-1e-5, -1e-8, 0., 1e-8, 1e-5} ){
      for( double fractionalVariance : {1e-8, .1, 1.} ){
        SCOPED_TRACE(::testing::Message() << data << ", " << shift << ", " << fractionalVariance);
        const double prediction = data*(1.+shift);
        const double variance = prediction*prediction*fractionalVariance;
        EngineView view;
        view.propagation.totalBins = 1;
        EventView event;
        event.globalBinIndex = 0;
        view.propagation.events = {event};
        view.propagation.eventWeights = {{prediction, 0, 0}};
        LikelihoodSampleView sample;
        sample.dataSums = {data};
        sample.nominalVariances = {variance};
        sample.portableOptions = {LikelihoodKind::BarlowBeeston2022, 0, 1, 1, 1e150, -1.};
        view.likelihood.samples = {sample};
        MpsBackend gpu;
        gpu.build(view);
        const double expected = ref->eval(data, prediction, variance, 0);
        const double actual = gpu.getLikelihood(gpu.requestPropagation({}));
        EXPECT_GE(actual, 0.);
        // Float-pair inputs have ~48 significant bits. A relative 1e-8
        // displacement leaves fewer bits in the residual; test relative LLH
        // precision instead of a fixed absolute tolerance that masks tiny rates.
        EXPECT_NEAR(actual, expected, expected > 0. ? expected*2e-5 : data*1e-25);
      }
    }
  }
}

TEST(BackendLikelihood, MetalParallelReductionHandlesLargeAndUnevenBinCounts) {
  using namespace Backends;
  for( int count : {1, 127, 129, 4140, 8192, 8193, 65536} ){
    EngineView view;
    view.propagation.totalBins = count;
    LikelihoodSampleView sample;
    sample.portableOptions = {LikelihoodKind::BarlowBeeston2022, 0, 0, 1, 1e150, -1.};
    double expected = 0.;
    auto ref = reference("BarlowLLH_BANFF_OA2021");
    for( int i = 0; i < count; ++i ){
      double data = .1 + .001*i;
      double weight = data*(1. + .02*(i%7 - 3));
      sample.dataSums.push_back(data);
      sample.ignoredBins.push_back(i%19 == 0);
      EventView event;
      event.resultIndex = i;
      event.globalBinIndex = i;
      view.propagation.events.push_back(event);
      view.propagation.eventWeights.push_back({weight, 0, 0});
      if( !sample.ignoredBins.back() ){ expected += ref->eval(data, weight, weight*weight, i); }
    }
    view.likelihood.samples.push_back(sample);
    MpsBackend gpu;
    gpu.build(view);
    const auto token = gpu.requestPropagation({});
    EXPECT_NEAR(gpu.getLikelihood(token), expected, 1e-10 * std::max(1., expected));
    const auto diagnostic = JsonType::parse(gpu.getDiagnostics()).at("executor");
    EXPECT_EQ(diagnostic.at("likelihoodBinsPerThread"), count <= 8192 ? 1 : 8);
    EXPECT_EQ(gpu.getLastTimingSummary().histogramReadbackBytes, 0);
  }
}

TEST(BackendLikelihood, MetalKeepsHistogramsResidentInBothModes) {
  for( const auto* mode : {"cachedResponses", "recomputeResponses"} ){
    MpsBackend gpu;
    ASSERT_NE(gpu.getCapabilities().deviceName, "Metal unavailable");
    gpu.configure(ConfigReader(JsonType{{"propagationMode", mode}}));
    checkResidentLikelihood(gpu, true);
  }
}
#endif
#ifdef GUNDAM_TEST_CUDA_DEVICE
TEST(BackendLikelihood, CudaKeepsHistogramsResidentInBothModes) {
  for( int size : {0, 32, 64, 128, 256} ){
    for( const auto* mode : {"cachedResponses", "recomputeResponses"} ){
      CudaBackend gpu;
      gpu.configure(ConfigReader(JsonType{{"propagationMode", mode}, {"likelihoodBlockSize", size}}));
      checkResidentLikelihood(gpu, false);
    }
  }
}

TEST(BackendLikelihood, CudaPredictionReuseHonorsExternalGenerationsAndFailureInvalidation) {
  auto view = likelihoodView(LikelihoodKind::BarlowBeeston2022);
  view.propagation.parameterCount = 2;
  view.propagation.externalWeightBlocks = {{0, 1}};
  view.propagation.dials[0].type = BackendDialType::ExternalWeight;
  view.propagation.dials[0].externalWeightIndex = 0;
  CudaBackend gpu;
  gpu.build(view);
  double weight = 1.;
  PropagationInputs inputs;
  inputs.parameters.values = {1., 0.};
  inputs.externalWeights = {{&weight, 1, 0, 1}};
  const auto first = gpu.requestPropagation(inputs);
  const double original = gpu.getLikelihood(first);
  inputs.parameters.values[1] = .2;
  auto token = gpu.requestPropagation(inputs);
  EXPECT_EQ(gpu.getLikelihood(token), original);
  auto timing = gpu.getLastTimingSummary();
  EXPECT_EQ(timing.eventWeightsStageSeconds, 0.);
  EXPECT_EQ(timing.histogramStageSeconds, 0.);
  EXPECT_EQ(timing.likelihoodDeviceSeconds, 0.);
  EXPECT_EQ(timing.likelihoodReadbackBytes, 8);
  EXPECT_EQ(timing.histogramReadbackBytes, 0);
  weight = 1.1;
  inputs.externalWeights[0].generation++;
  token = gpu.requestPropagation(inputs);
  EXPECT_GT(gpu.getLikelihood(token), original);
  EXPECT_GT(gpu.getLastTimingSummary().cacheCandidateCount, 0);
  inputs.parameters.values[1] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(gpu.requestPropagation(inputs), std::runtime_error);
  EXPECT_FALSE(gpu.isReady(token));
  inputs.parameters.values[1] = .2;
  token = gpu.requestPropagation(inputs);
  EXPECT_GT(gpu.getLastTimingSummary().cacheCandidateCount, 0); // Invalid cache forces a refresh.
  EXPECT_TRUE(std::isfinite(gpu.getLikelihood(token)));
  gpu.configure(ConfigReader(JsonType{{"reusePrediction", false}}));
  gpu.build(view);
  gpu.requestPropagation(inputs);
  gpu.requestPropagation(inputs);
  EXPECT_GT(gpu.getLastTimingSummary().histogramStageSeconds, 0.);
}

TEST(BackendLikelihood, CudaParallelFinalReductionHandlesManyPartials) {
  for( int size : {32, 64, 128, 256} ){
    EngineView view;
    const int count = 65537; // More than 256 partials even for 256-thread blocks.
    view.propagation.totalBins = count;
    LikelihoodSampleView sample;
    sample.portableOptions = {LikelihoodKind::BarlowBeeston2022, 0, 0, 1, 1e150, -1.};
    auto ref = reference("BarlowLLH_BANFF_OA2021");
    double expected = 0.;
    for( int i = 0; i < count; ++i ){
      const double data = .1 + .001*i, pred = data * (1. + .01*(i%7-3));
      sample.dataSums.push_back(data);
      sample.ignoredBins.push_back(i%19 == 0);
      EventView event;
      event.resultIndex = i;
      event.globalBinIndex = i;
      view.propagation.events.push_back(event);
      view.propagation.eventWeights.push_back({pred, 0, 0});
      if( !sample.ignoredBins.back() ){ expected += ref->eval(data, pred, pred*pred, i); }
    }
    view.likelihood.samples = {sample};
    CudaBackend gpu;
    gpu.configure(ConfigReader(JsonType{{"likelihoodBlockSize", size}}));
    gpu.build(view);
    const auto token = gpu.requestPropagation({});
    EXPECT_NEAR(gpu.getLikelihood(token), expected, 1e-11*std::max(1., expected));
    EXPECT_EQ(gpu.getLastTimingSummary().likelihoodReadbackBytes, 8);
    EXPECT_EQ(gpu.getLastTimingSummary().histogramReadbackBytes, 0);
  }
}
#endif

TEST(BackendLikelihood, LiteSnapshotsAndPortableValuesAndGradientsMatchReferences) {
  using namespace Backends;
  for( const char* type : {"BarlowBeestonLiteGaussian", "BarlowBeestonLitePoisson"} ){
    auto ref = reference(type);
    auto config = options(*ref);
    EXPECT_NE(config.kind, LikelihoodKind::Host);
    auto snapshot = JointProbability::snapshotJointProbability(*ref, {});
    EXPECT_FALSE(snapshot.useNominalVariance);
    EXPECT_FALSE(snapshot.throwIfInfLlh);
    for( double n : {0., 1e-6, 1., 20., 1e8} ){
      for( double mu : {0., .1, 1., 20., 1e8, n*(1+1e-10)} ){
        for( double sigma : {0., .01, 1., 100.} ){
          SCOPED_TRACE(::testing::Message() << type << ": " << n << ", " << mu << ", " << sigma);
          auto actual = LikelihoodSemantics::evaluateGradient<Math>(n, mu, sigma, config);
          same(actual.value, ref->eval(n, mu, sigma, 0));
          same(actual.predictionGradient, ref->evalPredictionGradient(n, mu, sigma, 0));
          same(actual.uncertaintyGradient, ref->evalSqrtSumSqWeightsGradient(n, mu, sigma, 0));
          same(LikelihoodSemantics::evaluate<Math>(n, mu, sigma*sigma, config), actual.value);
        }
      }
    }
    for( double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()} ){
      EXPECT_TRUE(std::isinf(LikelihoodSemantics::evaluate<Math>(bad, 2., 1., config)));
      EXPECT_TRUE(std::isinf(LikelihoodSemantics::evaluate<Math>(1., bad, 1., config)));
      EXPECT_TRUE(std::isinf(LikelihoodSemantics::evaluate<Math>(1., 2., bad, config)));
    }
  }
}

TEST(BackendLikelihood, CpuLiteLikelihoodsUseResidentMomentsWithoutCallback) {
  for( auto kind : {LikelihoodKind::BarlowBeestonLiteGaussian, LikelihoodKind::BarlowBeestonLitePoisson} ){
    CpuBackend cpu;
    auto view = likelihoodView(kind);
    auto ref = reference(kind == LikelihoodKind::BarlowBeestonLiteGaussian ? "BarlowBeestonLiteGaussian" : "BarlowBeestonLitePoisson");
    cpu.build(view);
    for( double parameter : {.5, 1., 1.+1e-10, 2.} ){
      PropagationInputs inputs;
      inputs.parameters.values = {parameter};
      double expected = 0;
      for( const auto& sample : view.likelihood.samples ){
        for( size_t bin = 0; bin < sample.dataSums.size(); ++bin ){
          if( sample.ignoredBins[bin] ) continue;
          expected += ref->eval(sample.dataSums[bin], sample.dataSums[bin]*parameter,
              std::sqrt(sample.nominalVariances[bin])*parameter, int(bin));
        }
      }
      const double actual = cpu.getLikelihood(cpu.requestPropagation(inputs));
      EXPECT_NEAR(actual, expected, 2e-11*std::max(1e-25, std::abs(expected)));
    }
  }
}

#if defined(GUNDAM_TEST_MPS_AVAILABLE) || defined(GUNDAM_TEST_CUDA_DEVICE)
namespace {
  void checkLiteEdges(Backend& backend_) {
    for( auto kind : {LikelihoodKind::BarlowBeestonLiteGaussian, LikelihoodKind::BarlowBeestonLitePoisson} ){
      auto ref = reference(kind == LikelihoodKind::BarlowBeestonLiteGaussian ? "BarlowBeestonLiteGaussian" : "BarlowBeestonLitePoisson");
      for( double data : {0., 1e-12, 1e-4, 1., 1e8} ){
        for( double shift : {-1e-5, -1e-8, 0., 1e-8, 1e-5} ){
          SCOPED_TRACE(::testing::Message() << ref->getType() << ": " << data << ", " << shift);
          EngineView view;
          view.propagation.totalBins = 1;
          const double prediction = data*(1+shift);
          for( int i = 0; i < 10; ++i ){
            EventView event;
            event.globalBinIndex = 0;
            event.resultIndex = i;
            view.propagation.events.push_back(event);
            view.propagation.eventWeights.push_back({prediction/10, 0, 0});
          }
          LikelihoodSampleView sample;
          sample.dataSums = {data};
          sample.portableOptions = options(*ref);
          sample.evalBin = [](double, double, double, int) -> double { throw std::runtime_error("Unexpected host fallback"); };
          view.likelihood.samples = {sample};
          backend_.build(view);
          const auto token = backend_.requestPropagation({});
          const double expected = ref->eval(data, prediction, prediction/std::sqrt(10.), 0);
          const double actual = backend_.getLikelihood(token);
          EXPECT_GE(actual, 0);
          EXPECT_NEAR(actual, expected, expected > 0 ? expected*5e-5 : data*1e-25);
          EXPECT_EQ(backend_.getLastTimingSummary().histogramReadbackBytes, 0);
          EXPECT_EQ(backend_.getLastTimingSummary().eventWeightReadbackBytes, 0);
          // Positive observations with no MC expectation remain infinite,
          // without a host exception or a replacement by a finite floor.
          view.likelihood.samples[0].dataSums[0] = 1;
          for( auto& event : view.propagation.eventWeights ) event.baseWeight = 0;
          backend_.build(view);
          EXPECT_EQ(backend_.getLikelihood(backend_.requestPropagation({})), std::numeric_limits<double>::infinity());
        }
      }
    }
  }
}
#ifdef GUNDAM_TEST_MPS_AVAILABLE
TEST(BackendLikelihood, MetalLiteEmptyAndLowRateBinsStayResident) {
  MpsBackend backend;
  checkLiteEdges(backend);
}
#endif
#ifdef GUNDAM_TEST_CUDA_DEVICE
TEST(BackendLikelihood, CudaLiteEmptyAndLowRateBinsStayResident) {
  CudaBackend backend;
  checkLiteEdges(backend);
}
#endif
#endif

TEST(BackendLikelihood, HostCallbackRejectsNanAndRetainsInfinityBarriers) {
  Backends::LikelihoodView likelihood;
  Backends::LikelihoodSampleView sample;
  sample.dataSums = {1., 2.};
  auto values = std::make_shared<std::array<double, 2>>(std::array<double, 2>{{1., 2.}});
  sample.evalBin = [values](double, double, double, int bin_){ return (*values)[bin_]; };
  likelihood.samples.push_back(sample);
  const std::vector<double> sums{1., 2.}, squares{1., 4.};
  EXPECT_DOUBLE_EQ(Backends::Semantics::calculateLikelihood(likelihood, sums, squares), 3.);
  (*values)[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(Backends::Semantics::calculateLikelihood(likelihood, sums, squares), std::runtime_error);
  (*values)[0] = std::numeric_limits<double>::infinity();
  EXPECT_EQ(Backends::Semantics::calculateLikelihood(likelihood, sums, squares), std::numeric_limits<double>::infinity());
  (*values)[1] = -std::numeric_limits<double>::infinity();
  EXPECT_THROW(Backends::Semantics::calculateLikelihood(likelihood, sums, squares), std::runtime_error);
}

TEST(BackendLikelihood, PoissonAndLeastSquaresAnalyticPartialsMatchReference) {
  for( const char* type : {"PoissonLLH", "LeastSquares"} ){
    for( bool approximation : {false, true} ){
      auto ref = reference(type, std::string(type) == "LeastSquares"
          ? JsonType{{"lsqPoissonianApproximation", approximation}} : JsonType::object());
      const auto config = options(*ref);
      ASSERT_TRUE(LikelihoodSemantics::hasAnalyticGradient(config.kind));
      for( double data : {-1., 0., .5, 1., 1.01, 20.} ){
        for( double pred : {-1., 0., .1, 1., 20.} ){
          for( double error : {0., .1, 10.} ){
            SCOPED_TRACE(::testing::Message() << type << ": " << approximation << ", " << data << ", " << pred);
            const auto actual = LikelihoodSemantics::evaluateGradient<Math>(data, pred, error, config);
            same(actual.predictionGradient, ref->evalPredictionGradient(data, pred, error, 0));
            same(actual.uncertaintyGradient, ref->evalSqrtSumSqWeightsGradient(data, pred, error, 0));
            const double value = LikelihoodSemantics::evaluate<Math>(data, pred, error*error, config);
            same(value, ref->eval(data, pred, error, 0));
            if( pred > 0 ){
              const double step = 1e-5*pred;
              const double numeric = (LikelihoodSemantics::evaluate<Math>(data, pred+step, error*error, config)
                  - LikelihoodSemantics::evaluate<Math>(data, pred-step, error*error, config))/(2*step);
              EXPECT_NEAR(actual.predictionGradient, numeric, 1e-7*std::max(1., std::abs(numeric)));
            }
          }
        }
      }
    }
  }
  EXPECT_FALSE(LikelihoodSemantics::hasAnalyticGradient(LikelihoodKind::Host));
  EXPECT_FALSE(LikelihoodSemantics::hasAnalyticGradient(LikelihoodKind::BarlowBeeston2022));
}
