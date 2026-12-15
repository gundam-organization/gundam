#include "FitterEngine.h"
#include "RootMinimizer.h"
#include "GundamGlobals.h"

#include <Fit/ParameterSettings.h>
#include <TFile.h>
#include <TString.h>
#include <TSystem.h>
#include <TTree.h>

#include <gtest/gtest.h>

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
  class RecordingMinimizer : public RootMinimizer {
  public:
    using RootMinimizer::RootMinimizer;
    struct Stage {
      std::string algorithm;
      double precision, tolerance;
      int strategy;
      ROOT::Math::Minimizer* minimizer;
      std::vector<ROOT::Fit::ParameterSettings> variables;
      double firstValue;
    };
    std::vector<Stage> stages;
    bool failSimplex{false};
    double simplexMinimum{std::numeric_limits<double>::infinity()};
    std::vector<double> simplexBestPoint;

    double evalFit(const double* values_) override {
      const auto& minimizer = getMinimizer();
      if( getMonitor().isEnabled and (stages.empty() or stages.back().minimizer != minimizer.get()) ){
        Stage stage{minimizer->Options().MinimizerAlgorithm(), minimizer->Precision(),
                    minimizer->Tolerance(), minimizer->Strategy(), minimizer.get(), {}, values_[0]};
        stage.variables.resize(minimizer->NDim());
        for( unsigned int i = 0; i < minimizer->NDim(); ++i ){
          minimizer->GetVariableSettings(i, stage.variables[i]);
        }
        stages.push_back(std::move(stage));
      }
      if( failSimplex and minimizer->Options().MinimizerAlgorithm() == "Simplex" ){
        throw std::runtime_error("Simplex objective failure");
      }
      const double value = RootMinimizer::evalFit(values_);
      if( minimizer->Options().MinimizerAlgorithm() == "Simplex" and value < simplexMinimum ){
        simplexMinimum = value;
        simplexBestPoint.assign(values_, values_ + minimizer->NDim());
      }
      return value;
    }
  };

  class RootMinimizerSimplex : public testing::Test {
  protected:
    void SetUp() override {
      TString name("gundam-simplex-test-");
      auto* handle = gSystem->TempFileName(name, nullptr, ".root");
      ASSERT_NE(handle, nullptr);
      std::fclose(handle);
      _path_ = name.Data();
      TFile file(_path_.c_str(), "RECREATE");
      double x = .5;
      TTree tree("events", "events");
      tree.Branch("X", &x, "X/D");
      for( int i = 0; i < 10; ++i ){ tree.Fill(); }
      tree.Write();
    }
    void TearDown() override { std::remove(_path_.c_str()); }

    void initializeEngine(FitterEngine& engine_) {
      auto config = JsonType::parse(R"({
        "enablePca": false, "scaleParStepWithChi2Response": false,
        "generateSamplePlots": false, "generateOneSigmaPlots": false,
        "minimizerConfig": {"print_level": 0},
        "likelihoodInterfaceConfig": {
          "jointProbabilityConfig": {"type": "LeastSquares", "lsqPoissonianApproximation": true},
          "datasetList": [{"name": "input", "model": {"tree": "events"}}],
          "propagatorConfig": {
            "sampleSetConfig": {"sampleList": [{"name": "sample", "binning": {
              "binningDefinition": [{"name": "X", "edges": [0, 1]}]}}]},
            "parametersManagerConfig": {"parameterSetList": [{
              "name": "scales", "isEnabled": true, "nominalStepSize": 0.1,
              "parameterDefinitions": [
                {"name": "scale", "priorValue": 1.0, "stdDev": 0.2,
                 "parameterLimits": [0.2, 3.0],
                 "dialSetDefinitions": [{"dialType": "Normalization"}]},
                {"name": "nuisance", "priorValue": 1.0, "stdDev": 0.3},
                {"name": "fixed", "priorValue": 1.0, "stdDev": 0.4, "isFixed": true},
                {"name": "upper", "priorValue": 1.0, "stdDev": 0.5}
              ]}]} }
        }
      })");
      auto& definitions = config["likelihoodInterfaceConfig"]["propagatorConfig"]
                               ["parametersManagerConfig"]["parameterSetList"][0]["parameterDefinitions"];
      for( auto& parameter : definitions ){
        parameter["dialSetDefinitions"] = JsonType::array({{{"dialType", "Normalization"}}});
      }
      config["likelihoodInterfaceConfig"]["datasetList"][0]["model"]["filePathList"] = {_path_};
      engine_.configure(ConfigReader(config));
      engine_.getLikelihoodInterface().setDataType(LikelihoodInterface::DataType::Asimov);
      engine_.initialize();
    }
    std::string _path_;
  };
}

TEST_F(RootMinimizerSimplex, UsesSeparateAlgorithmsWithIdenticalPrecisionAndPreservedVariables) {
  FitterEngine engine;
  initializeEngine(engine);
  for( double precision : {1.1920928955078125e-7, 1e-6} ){
    RecordingMinimizer minimizer(&engine);
    minimizer.configure(ConfigReader(JsonType{
        {"enableSimplexBeforeMinimize", true},
        {"simplexStrategy", 2}, {"simplexToleranceLoose", 1000.},
        {"tolerance", .01}, {"strategy", 1}, {"print_level", 0}}));
    minimizer.initialize();
    auto* original = minimizer.getMinimizer().get();
    original->SetPrecision(precision);
    auto& scale = *minimizer.getMinimizerFitParameterPtr().front();
    const double startValue = -1.5;
    scale.setParameterValue(ParameterSet::toRealParValue(startValue, scale), true);
    ASSERT_TRUE(original->FixVariable(2));
    ASSERT_TRUE(original->SetVariableLowerLimit(1, -2.));
    ASSERT_TRUE(original->SetVariableUpperLimit(3, 2.));
    std::vector<ROOT::Fit::ParameterSettings> variables(original->NDim());
    for( unsigned int i = 0; i < original->NDim(); ++i ){ original->GetVariableSettings(i, variables[i]); }
    minimizer.minimize();
    ASSERT_EQ(minimizer.stages.size(), 2);
    EXPECT_EQ(minimizer.stages[0].algorithm, "Simplex");
    EXPECT_NEAR(minimizer.stages[0].firstValue, startValue, 1e-12);
    EXPECT_EQ(minimizer.stages[1].algorithm, "Migrad");
    EXPECT_NE(minimizer.stages[0].minimizer, original);
    EXPECT_EQ(minimizer.stages[1].minimizer, original);
    EXPECT_EQ(minimizer.getMinimizer().get(), original);
    // ROOT may regularize the covariance while accepting the minimum (status 1).
    EXPECT_TRUE(original->Status() == 0 or original->Status() == 1);
    EXPECT_LT(original->Edm(), minimizer.getTargetEdm());
    EXPECT_LT(original->MinValue(), minimizer.getTargetEdm());
    for( const auto& stage : minimizer.stages ){
      EXPECT_EQ(stage.precision, precision);
      ASSERT_EQ(stage.variables.size(), variables.size());
      for( std::size_t i = 0; i < variables.size(); ++i ){
        EXPECT_EQ(stage.variables[i].Name(), variables[i].Name());
        EXPECT_EQ(stage.variables[i].IsFixed(), variables[i].IsFixed());
        EXPECT_EQ(stage.variables[i].HasLowerLimit(), variables[i].HasLowerLimit());
        EXPECT_EQ(stage.variables[i].HasUpperLimit(), variables[i].HasUpperLimit());
        if( variables[i].HasLowerLimit() ){ EXPECT_EQ(stage.variables[i].LowerLimit(), variables[i].LowerLimit()); }
        if( variables[i].HasUpperLimit() ){ EXPECT_EQ(stage.variables[i].UpperLimit(), variables[i].UpperLimit()); }
        if( not variables[i].IsFixed() ){ EXPECT_EQ(stage.variables[i].StepSize(), variables[i].StepSize()); }
      }
    }
    EXPECT_EQ(minimizer.stages[0].strategy, 2);
    EXPECT_EQ(minimizer.stages[0].tolerance, 10.);
    EXPECT_EQ(minimizer.stages[1].strategy, 1);
    EXPECT_EQ(minimizer.stages[1].tolerance, .01);
    ASSERT_EQ(minimizer.simplexBestPoint.size(), variables.size());
    EXPECT_NE(minimizer.stages[0].variables[0].Value(), minimizer.stages[1].variables[0].Value());
    for( std::size_t i = 0; i < variables.size(); ++i ){
      EXPECT_NEAR(minimizer.stages[1].variables[i].Value(), minimizer.simplexBestPoint[i], 1e-12);
    }
  }
}

TEST_F(RootMinimizerSimplex, RestoresMainMinimizerAfterAnObjectiveException) {
  FitterEngine engine;
  initializeEngine(engine);
  RecordingMinimizer minimizer(&engine);
  minimizer.configure(ConfigReader(JsonType{{"enableSimplexBeforeMinimize", true},
                                           {"print_level", 0}}));
  minimizer.initialize();
  auto* original = minimizer.getMinimizer().get();
  original->SetPrecision(1e-6);
  minimizer.failSimplex = true;
  EXPECT_THROW(minimizer.minimize(), std::runtime_error);
  EXPECT_EQ(minimizer.getMinimizer().get(), original);
  EXPECT_EQ(original->Precision(), 1e-6);
  EXPECT_EQ(original->Options().MinimizerAlgorithm(), "Migrad");
}
