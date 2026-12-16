//
// Created by Nadrino on 16/12/2021.
//

#ifndef GUNDAM_ROOT_MINIMIZER_H
#define GUNDAM_ROOT_MINIMIZER_H


#include "ParameterSet.h"
#include "MinimizerBase.h"

#include "GenericToolbox.Utils.h"
#include "GenericToolbox.Time.h"

#include "Math/Minimizer.h"
#include "Math/Functor.h"
#include "TDirectory.h"
#include "TMatrixD.h"
#include "TMatrixDSym.h"

#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>


class RootMinimizer : public MinimizerBase {

protected:
  void configureImpl() override;
  void initializeImpl() override;

public:
  // overrides
  void minimize() override;
  void calcErrors() override;
  int checkFlatDirections() override;
  void scanParameters( TDirectory* saveDir_ ) override;
  double evalFit( const double* parArray_ ) override;
  void throwPostfitParameters() override;
  [[nodiscard]] bool isErrorCalcEnabled() const override { return not disableCalcError(); }

  // c-tor
  explicit RootMinimizer(FitterEngine* owner_): MinimizerBase(owner_) {}

  // setters
  void setEnableSimplexBeforeMinimize(bool enableSimplexBeforeMinimize_){ _preFitWithSimplex_ = enableSimplexBeforeMinimize_; }

  // const getters
  [[nodiscard]] bool isUsingAnalyticGradient() const override { return _useAnalyticGradient_; }
  [[nodiscard]] unsigned int getNbFunctionCalls() const { return _rootMinimizer_ ? _rootMinimizer_->NCalls() : 0; }
  [[nodiscard]] double getEdm() const { return _rootMinimizer_ ? _rootMinimizer_->Edm() : std::nan("unset"); }
  [[nodiscard]] std::size_t getNbGradientCalls() const { return _nbGradientCalls_; }
  [[nodiscard]] bool hasConverged() const { return _fitHasConverged_; }
  [[nodiscard]] bool isMinimizeDone() const { return _minimizeDone_; }
  [[nodiscard]] double getTargetEdm() const;
  [[nodiscard]] double getFunctionPrecision() const { return _rootMinimizer_ ? _rootMinimizer_->Precision() : _functionPrecision_; }
  [[nodiscard]] const std::unique_ptr<ROOT::Math::Minimizer> &getMinimizer() const{ return _rootMinimizer_; }

  // core
  /// Synchronize existing minimizer parameters with their current values, steps,
  /// limits and fixed states. The parameter list is established at initialization.
  void updateFitParameterSettings();
  void saveMinimizerSettings(TDirectory* saveDir_) const;

protected:
  void writePostFitData(TDirectory* saveDir_);
  void updateCacheToBestfitPoint();
  void updateBestfitPointCache();
  void updateBestfitCovCache();
  void saveGradientSteps(TDirectory* saveDir_);

private:
  void updateFitParameterState();
  void updateFitParameterFixedStates();
  void setMinimizerFunction();
  [[nodiscard]] std::string getBestFitParametersAtLimits() const;

  // Dump the Math::Minimizer table of parameter settings.  This is mostly
  // useful for debugging.
  void dumpFitParameterSettings();

  // Dump the ROOT::Minuit2::MnUserParameterState.  This is mostly useful
  // for debugging.
  void dumpMinuit2State();

  // Parameters
  bool _useAnalyticGradient_{false};
  std::size_t _nbGradientCalls_{0};
  bool _preFitWithSimplex_{false};
  bool _restoreStepSizeBeforeHesse_{false};
  bool _generatedPostFitParBreakdown_{false};
  bool _generatedPostFitEigenBreakdown_{false};

  int _strategy_{1};
  int _printLevel_{2};
  int _simplexStrategy_{1};

  double _tolerance_{1E-4};
  double _functionPrecision_{std::nan("unset")};
  double _tolerancePerDegreeOfFreedom_{std::nan("unset")};
  double _stepSizeScaling_{1};
  double _simplexToleranceLoose_{1000.};

  unsigned int _maxIterations_{500};
  unsigned int _maxFcnCalls_{1000000000};
  unsigned int _simplexMaxFcnCalls_{1000};

  std::string _minimizerType_{"Minuit2"};
  std::string _minimizerAlgo_{"Migrad"};
  std::string _errorAlgo_{"Hesse"};

  // internals
  bool _minimizeDone_{false};
  bool _fitHasConverged_{false};

  /// A functor that can be called by Minuit or anybody else.  This wraps
  /// evalFit.
  ROOT::Math::Functor _functor_{};
  ROOT::Math::GradFunctor _gradientFunctor_{};
  std::unique_ptr<ROOT::Math::Minimizer> _rootMinimizer_{nullptr};

  struct PostfitCache{
    std::vector<double> bestfitPoint{};
    std::vector<std::string> variableNames{};
    std::unique_ptr<TMatrixDSym> covariance{nullptr};
    std::vector<int> throwParIndexList{};
    std::unique_ptr<TMatrixD> choleskyCovariance{nullptr};
    int status{-1};
    int covarianceStatus{-1};
    int nFree{0};
    int nIterations{0};
    double edm{std::nan("unset")};
    double minValue{std::nan("unset")};
  };
  PostfitCache postfitCache{};

  struct GradientDescentMonitor{
    bool isEnabled{false};
    bool writeGradientSteps{false};
    bool writeDescentPaths{false};
    bool writeDescentPathsRelative{true};

    struct ValueDefinition{
      std::string name{};
      std::function<double(const RootMinimizer* this_)> getValueFct{};

      ValueDefinition(std::string name_, std::function<double(const RootMinimizer* this_)> getValueFct_)
        : name(std::move(name_)), getValueFct(std::move(getValueFct_)) {}
    };
    std::vector<ValueDefinition> valueDefinitionList{};

    struct StepPoint{
      JsonType parState;
      double fitCallNb{0};
      std::vector<double> valueMonitorList{}; // .size() = valueDefinitionList.size()
    };
    std::vector<StepPoint> stepPointList{};

    void addStep(const RootMinimizer* this_){
      stepPointList.emplace_back();
      stepPointList.back().valueMonitorList.reserve( valueDefinitionList.size() );
      fillLastStep(this_);
    }
    void fillLastStep(const RootMinimizer* this_){
      stepPointList.back().parState = this_->getModelPropagator().getParametersManager().exportParameterInjectorConfig();
      stepPointList.back().fitCallNb = this_->getMonitor().nbEvalLikelihoodCalls;
      for( auto& valueDefinition : valueDefinitionList ){
        stepPointList.back().valueMonitorList.emplace_back( valueDefinition.getValueFct(this_) );
      }
    }

    [[nodiscard]] int getValueIndex(const std::string& name_) const {
      int idx = GenericToolbox::findElementIndex(name_, valueDefinitionList, [](const ValueDefinition& elm){ return elm.name; });
      LogThrowIf(idx == -1, "Could not find element " << name_);
      return idx;
    }
    [[nodiscard]] double getLastStepValue(const std::string& name_) const {
      LogThrowIf(stepPointList.empty());
      return stepPointList.back().valueMonitorList[getValueIndex(name_)];
    }
    [[nodiscard]] double getLastStepDeltaValue(const std::string& name_) const {
      if( stepPointList.size() < 2 ){ return 0; }
      auto idx = getValueIndex(name_);
      return stepPointList[stepPointList.size()-2].valueMonitorList[idx] - stepPointList.back().valueMonitorList[idx];
    }

  };
  GradientDescentMonitor gradientDescentMonitor{};

};
#endif //GUNDAM_ROOT_MINIMIZER_H
