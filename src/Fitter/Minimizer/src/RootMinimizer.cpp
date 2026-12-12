//
// Created by Nadrino on 16/12/2021.
//

#include "LikelihoodInterface.h"
#include "RootMinimizer.h"
#include "FitterEngine.h"

#include "GundamGlobals.h"
#include "GundamUtils.h"
#include "RootUtils.h"

#include "GenericToolbox.Map.h"
#include "GenericToolbox.Root.h"
#include "Logger.h"

#include "Math/Factory.h"
#include "Math/Minimizer.h"
#include "Math/Functor.h"
#include "Fit/ParameterSettings.h"
#include "Minuit2/Minuit2Minimizer.h"
#include "Minuit2/MnUserParameterState.h"
#include "Minuit2/MinuitParameter.h"
#include "TLegend.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>


void RootMinimizer::configureImpl(){
  LogDebugIf(GundamGlobals::isDebug()) << "Configuring RootMinimizer..." << std::endl;

  // read general parameters first
  this->MinimizerBase::configureImpl();

  _config_.defineFields({
    {"monitorGradientDescent"},
    {"useAnalyticGradient"},
    {"minimizer"},
    {"algorithm"},
    {"strategy"},
    {"print_level"},
    {"tolerance"},
    {"functionPrecision"},
    {"tolerancePerDegreeOfFreedom"},
    {"maxIterations", {"max_iter"}},
    {"maxFcnCalls", {"max_fcn"}},
    {"enableSimplexBeforeMinimize"},
    {"simplexMaxFcnCalls"},
    {"simplexToleranceLoose"},
    {"simplexStrategy"},
    {"errors", {"errorsAlgo"}},
    {"generatedPostFitParBreakdown"},
    {"generatedPostFitEigenBreakdown"},
    {"stepSizeScaling"},
    {"restoreStepSizeBeforeHesse"},
  });
  _config_.checkConfiguration();

  if( const auto* option = _config_.getJsonEntry("useAnalyticGradient") ){
    LogThrowIf(not option->is_boolean(), "useAnalyticGradient must be a boolean.");
  }
  _useAnalyticGradient_ = false;
  _config_.fillValue(_useAnalyticGradient_, "useAnalyticGradient");
  _config_.fillValue(gradientDescentMonitor.isEnabled, "monitorGradientDescent");
  _config_.fillValue(_minimizerType_, "minimizer");
  _config_.fillValue(_minimizerAlgo_, "algorithm");

  _config_.fillValue(_strategy_, "strategy");
  _config_.fillValue(_printLevel_, "print_level");
  _config_.fillValue(_tolerance_, "tolerance");
  _config_.fillValue(_functionPrecision_, "functionPrecision");
  LogThrowIf(_config_.hasField("functionPrecision")
             and (not std::isfinite(_functionPrecision_) or _functionPrecision_ <= 0.),
             "functionPrecision must be finite and strictly positive.");
  _config_.fillValue(_tolerancePerDegreeOfFreedom_, "tolerancePerDegreeOfFreedom");
  _config_.fillValue(_maxIterations_, "maxIterations");
  _config_.fillValue(_maxFcnCalls_, "maxFcnCalls");

  _config_.fillValue(_preFitWithSimplex_, "enableSimplexBeforeMinimize");
  _config_.fillValue(_simplexMaxFcnCalls_, "simplexMaxFcnCalls");
  _config_.fillValue(_simplexToleranceLoose_, "simplexToleranceLoose");
  _config_.fillValue(_simplexStrategy_, "simplexStrategy");

  _config_.fillValue(_errorAlgo_, "errors");

  _config_.fillValue(_generatedPostFitParBreakdown_, "generatedPostFitParBreakdown");
  _config_.fillValue(_generatedPostFitEigenBreakdown_, "generatedPostFitEigenBreakdown");

  // old -- should flag as dev or deprecated?
  _config_.fillValue(_stepSizeScaling_, "stepSizeScaling");
  _config_.fillValue(_restoreStepSizeBeforeHesse_, "restoreStepSizeBeforeHesse");

}
void RootMinimizer::setMinimizerFunction(){
  if( _useAnalyticGradient_ ){ _rootMinimizer_->SetFunction(_gradientFunctor_); }
  else { _rootMinimizer_->SetFunction(_functor_); }
}

void RootMinimizer::initializeImpl(){
  MinimizerBase::initializeImpl();
  _nbGradientCalls_ = 0;
  if( _useAnalyticGradient_ ){
    LogThrowIf(_minimizerType_ != "Minuit2", "useAnalyticGradient currently requires Minuit2.");
#ifdef GUNDAM_USING_BACKENDS
    if( getOwner().getBackendsManager().hasBackend() ){ getOwner().getBackendsManager().validateLikelihoodGradient(); }
    else
#endif
    { getLikelihoodInterface().validateWeightGradient(); }
  }

  if( gradientDescentMonitor.isEnabled ){
    _monitor_.convergenceMonitor.defineNewQuantity({ "LastStep", "Last step descent", [&](GenericToolbox::VariableMonitor& v){
      return GenericToolbox::parseUnitPrefix(gradientDescentMonitor.getLastStepDeltaValue(v.getName()), 8); }
    });
    _monitor_.convergenceMonitor.addDisplayedQuantity("LastStep");
    _monitor_.convergenceMonitor.getQuantity("LastStep").title = "Last step descent";

    gradientDescentMonitor.valueDefinitionList.emplace_back(
        "Total/dof", [](const RootMinimizer* this_){ return this_->getLikelihoodInterface().getLastLikelihood() / this_->fetchNbDegreeOfFreedom(); }
    );
    gradientDescentMonitor.valueDefinitionList.emplace_back(
        "Total", [](const RootMinimizer* this_){ return this_->getLikelihoodInterface().getBuffer().totalLikelihood; }
    );
    gradientDescentMonitor.valueDefinitionList.emplace_back(
        "Stat", [](const RootMinimizer* this_){ return this_->getLikelihoodInterface().getBuffer().statLikelihood; }
    );
    gradientDescentMonitor.valueDefinitionList.emplace_back(
        "Syst", [](const RootMinimizer* this_){ return this_->getLikelihoodInterface().getBuffer().penaltyLikelihood; }
    );
  }

  LogInfo << "Initializing RootMinimizer..." << std::endl;
  if( not std::isnan(_tolerancePerDegreeOfFreedom_) ) {
    LogNotice << "Using tolerance per degree of freedom: " << _tolerancePerDegreeOfFreedom_ << std::endl;
    _tolerance_ = _tolerancePerDegreeOfFreedom_ * fetchNbDegreeOfFreedom();
  }

  LogInfo << "Tolerance is set to: " << _tolerance_ << std::endl;
  LogInfo << "The minimizer will run until it reaches an Estimated Distance to Minimum (EDM) of: " << getTargetEdm() << std::endl;
  LogInfo << "EDM per degree of freedom is: " << getTargetEdm()/fetchNbDegreeOfFreedom() << std::endl;


  LogInfo << "Defining minimizer as: " << _minimizerType_ << "/" << _minimizerAlgo_ << std::endl;
  _rootMinimizer_ = std::unique_ptr<ROOT::Math::Minimizer>(
      ROOT::Math::Factory::CreateMinimizer(_minimizerType_, _minimizerAlgo_)
  );
  LogThrowIf(_rootMinimizer_ == nullptr, "Could not create minimizer: " << _minimizerType_ << "/" << _minimizerAlgo_);

  if( _minimizerAlgo_.empty() ){
    _minimizerAlgo_ = _rootMinimizer_->Options().MinimizerAlgorithm();
    LogNotice << "Using default minimizer algo: " << _minimizerAlgo_ << std::endl;
  }

  _functor_ = ROOT::Math::Functor(this, &RootMinimizer::evalFit, getMinimizerFitParameterPtr().size());
  if( _useAnalyticGradient_ ){
    _gradientFunctor_ = ROOT::Math::GradFunctor(
        [this](const double* parameters_){ return evalFit(parameters_); },
        getMinimizerFitParameterPtr().size(),
        [this](const double* parameters_, double* gradient_){
          ++_nbGradientCalls_;
          evalFitGradientAt(parameters_, gradient_);
        });
    LogInfo << "Minuit2 will use the supplied likelihood gradient." << std::endl;
  }
  setMinimizerFunction();
  _rootMinimizer_->SetStrategy(_strategy_);
  _rootMinimizer_->SetPrintLevel(_printLevel_);
  _rootMinimizer_->SetTolerance(_tolerance_);
  double functionPrecision = _functionPrecision_;
#ifdef GUNDAM_USING_BACKENDS
  if( std::isnan(functionPrecision) and getOwner().getBackendsManager().hasBackend() ){
    functionPrecision = getOwner().getBackendsManager().getBackend()->getCapabilities().recommendedFunctionPrecision;
  }
#endif
  if( std::isfinite(functionPrecision) and functionPrecision > 0. ){
    _rootMinimizer_->SetPrecision(functionPrecision);
    LogInfo << "Objective function precision: " << functionPrecision
            << (std::isnan(_functionPrecision_) ? " (backend recommendation)" : " (functionPrecision)")
            << std::endl;
  }
  _rootMinimizer_->SetMaxIterations(_maxIterations_);
  _rootMinimizer_->SetMaxFunctionCalls(_maxFcnCalls_);

  updateFitParameterSettings();

  LogInfo << "RootMinimizer initialized." << std::endl;
}

void RootMinimizer::updateFitParameterSettings(){
  LogThrowIf(_rootMinimizer_ == nullptr, "ROOT minimizer has not been created.");

  for( std::size_t iFitPar = 0 ; iFitPar < getMinimizerFitParameterPtr().size() ; iFitPar++ ){
    auto& fitPar = *(getMinimizerFitParameterPtr()[iFitPar]);

    LogThrowIf(std::isnan(fitPar.getStepSize()), "No step size provided for: " << fitPar.getFullTitle());

    if( not useNormalizedFitSpace() ){
      _rootMinimizer_->SetVariable(iFitPar, fitPar.getFullTitle(), fitPar.getParameterValue(), fitPar.getStepSize() * _stepSizeScaling_);

      // strange ROOT parameter setting...
      if( fitPar.getParameterLimits().hasBothBounds() ){
        _rootMinimizer_->SetVariableLimits(iFitPar, fitPar.getParameterLimits().min, fitPar.getParameterLimits().max);
      }
      else if( fitPar.getParameterLimits().hasLowerBound() ){
        _rootMinimizer_->SetVariableLowerLimit(iFitPar, fitPar.getParameterLimits().min);
      }
      else if( fitPar.getParameterLimits().hasUpperBound() ){
        _rootMinimizer_->SetVariableUpperLimit(iFitPar, fitPar.getParameterLimits().max);
      }
    }
    else{
      _rootMinimizer_->SetVariable(iFitPar, fitPar.getFullTitle(),
                                   ParameterSet::toNormalizedParValue(fitPar.getParameterValue(), fitPar),
                                   ParameterSet::toNormalizedParRange(fitPar.getStepSize() * _stepSizeScaling_, fitPar)
      );
      // strange ROOT parameter setting...
      if( fitPar.getParameterLimits().hasBothBounds() ) {
        _rootMinimizer_->SetVariableLimits(
          iFitPar,
          ParameterSet::toNormalizedParValue(fitPar.getParameterLimits().min, fitPar),
          ParameterSet::toNormalizedParValue(fitPar.getParameterLimits().max, fitPar));
      }
      else if( fitPar.getParameterLimits().hasLowerBound() ){
        _rootMinimizer_->SetVariableLowerLimit(iFitPar, ParameterSet::toNormalizedParValue(fitPar.getParameterLimits().min, fitPar));
      }
      else if( fitPar.getParameterLimits().hasUpperBound() ){
        _rootMinimizer_->SetVariableUpperLimit(iFitPar, ParameterSet::toNormalizedParValue(fitPar.getParameterLimits().max, fitPar));
      }
    }
  }

  updateFitParameterFixedStates();
}

void RootMinimizer::updateFitParameterFixedStates(){
  /// Apply the frozen state to the root minimizer variable definitions
  for( std::size_t iFitPar = 0 ; iFitPar < getMinimizerFitParameterPtr().size() ; iFitPar++ ){
    auto& fitPar = *(getMinimizerFitParameterPtr()[iFitPar]);
    if (fitPar.isFixed()) {
      if (fitPar.isEigen()) {
        LogWarning << "Eigen decomposed parameters cannot be frozen, and remain free"
                 << std::endl;
      }
      getMinimizer()->FixVariable(iFitPar);
    }
    else {
      getMinimizer()->ReleaseVariable(iFitPar);
    }
  }
}

void RootMinimizer::dumpFitParameterSettings() {
  LogInfo << "RootMinimizer fit parameters:" << std::endl;

  GenericToolbox::TablePrinter t;

  t << "#" << GenericToolbox::TablePrinter::NextColumn;
  t << "Name" << GenericToolbox::TablePrinter::NextColumn;
  t << "Value" << GenericToolbox::TablePrinter::NextColumn;
  t << "Step" << GenericToolbox::TablePrinter::NextColumn;
  t << "Fixed?" << GenericToolbox::TablePrinter::NextColumn;
  t << "Bounds" << GenericToolbox::TablePrinter::NextLine;

  for( std::size_t iFitPar = 0 ; iFitPar < getMinimizerFitParameterPtr().size() ; ++iFitPar ) {
    ROOT::Fit::ParameterSettings parSettings;
    _rootMinimizer_->GetVariableSettings(iFitPar,parSettings);

    t << iFitPar << GenericToolbox::TablePrinter::NextColumn;
    t << parSettings.Name() << GenericToolbox::TablePrinter::NextColumn;
    t << parSettings.Value() << GenericToolbox::TablePrinter::NextColumn;
    t << parSettings.StepSize() << GenericToolbox::TablePrinter::NextColumn;
    t << (parSettings.IsFixed() ? "Yes" : "No") << GenericToolbox::TablePrinter::NextColumn;

    GenericToolbox::Range r{std::nan("unset"), std::nan("unset")};
    if(parSettings.HasLowerLimit()) r.min = parSettings.LowerLimit();
    if(parSettings.HasUpperLimit()) r.max = parSettings.UpperLimit();

    t << r << GenericToolbox::TablePrinter::NextLine;
  }

  t.printTable();
}

void RootMinimizer::dumpMinuit2State() {
  auto* mn2 = dynamic_cast<ROOT::Minuit2::Minuit2Minimizer*>(_rootMinimizer_.get());
  if (not mn2) return;
  const ROOT::Minuit2::MnUserParameterState& mn2State = mn2->State();
  for( std::size_t iFitPar = 0 ;
       iFitPar < getMinimizerFitParameterPtr().size() ; ++iFitPar ) {
    const ROOT::Minuit2::MinuitParameter& par = mn2State.Parameter(iFitPar);
    LogDebug << "MINUIT2 #" << iFitPar;
    LogDebug << " Value: " << par.Value();
    LogDebug << " Fixed: " << par.IsFixed();
    if (par.HasLowerLimit()) {
      LogDebug << " Lower: " << par.LowerLimit();
    }
    if (par.HasUpperLimit()) {
      LogDebug << " Upper: " << par.UpperLimit();
    }
    LogDebug << " Name: " << par.GetName();
    LogDebug  << std::endl;
  }
}

void RootMinimizer::updateFitParameterState(){
  updateFitParameterFixedStates();
  const auto& fitParameters = getMinimizerFitParameterPtr();
  LogDebug << "Synchronizing starting values and fixed states for "
           << fitParameters.size() << " fit parameters with ROOT." << std::endl;
  for( std::size_t iFitPar = 0; iFitPar < fitParameters.size(); ++iFitPar ){
    const auto& fitPar = *fitParameters[iFitPar];
    double value = fitPar.getParameterValue();
    if( useNormalizedFitSpace() ){
      value = ParameterSet::toNormalizedParValue(value, fitPar);
    }
    LogThrowIf(not _rootMinimizer_->SetVariableValue(iFitPar, value),
               "Could not set the starting value for " << fitPar.getFullTitle());
  }
}

void RootMinimizer::minimize(){
  // calling the common routine
  this->MinimizerBase::minimize();
  updateFitParameterState();
  LogWarningIf(isCheckFlatDirectionsBeforeMinimizeEnabled() and checkFlatDirections() > 0)
  << "Flat LLH directions were detected, the fit might fail."
  << std::endl;

  GenericToolbox::Time::Timer minimizationStopWatch;
  minimizationStopWatch.start();

  int nbFitCallOffset = getMonitor().nbEvalLikelihoodCalls;
  const auto nbGradientCallOffset = _nbGradientCalls_;
  LogInfo << "Fit call offset: " << nbFitCallOffset << std::endl;

  dumpFitParameterSettings();

  if( _preFitWithSimplex_ ){
    LogInfo << "Running simplex algo before the minimizer" << std::endl;
    LogThrowIf(_minimizerType_ != "Minuit2", "Can't launch simplex with " << _minimizerType_);

    // Options() returns a copy, and changing its algorithm does not replace
    // Minuit2's internal minimizer. Use a separate Simplex instance, keeping
    // the main minimizer's step sizes and covariance state independent.
    auto originalMinimizer = std::move(_rootMinimizer_);
    GenericToolbox::ScopedGuard restoreMinimizer{
        [](){}, [&](){ _rootMinimizer_ = std::move(originalMinimizer); }
    };
    _rootMinimizer_.reset(ROOT::Math::Factory::CreateMinimizer(_minimizerType_, "Simplex"));
    LogThrowIf(_rootMinimizer_ == nullptr, "Could not create the Simplex minimizer.");
    auto simplexOptions = originalMinimizer->Options();
    simplexOptions.SetMinimizerType(_minimizerType_.c_str());
    simplexOptions.SetMinimizerAlgorithm("Simplex");
    _rootMinimizer_->SetOptions(simplexOptions); // Includes objective function precision.
    setMinimizerFunction();
    _rootMinimizer_->SetMaxFunctionCalls(_simplexMaxFcnCalls_);
    _rootMinimizer_->SetTolerance(_tolerance_ * _simplexToleranceLoose_);
    _rootMinimizer_->SetStrategy(_simplexStrategy_);

    std::vector<ROOT::Fit::ParameterSettings> variables(originalMinimizer->NDim());
    for( std::size_t i = 0; i < variables.size(); ++i ){
      LogThrowIf(not originalMinimizer->GetVariableSettings(i, variables[i]),
                 "Could not copy Simplex variable settings for parameter " << i);
    }
    LogThrowIf(_rootMinimizer_->SetVariables(variables.begin(), variables.end()) != variables.size(),
               "Could not initialize Simplex variables.");
    LogInfo << "Simplex objective function precision: " << _rootMinimizer_->Precision() << std::endl;

    getMonitor().minimizerTitle = _minimizerType_ + "/" + "Simplex";
    getMonitor().stateTitleMonitor = "Running Simplex";
    getMonitor().stateTitleMonitor += " / Target EDM: " + std::to_string(getTargetEdm());

    // SIMPLEX
    getMonitor().isEnabled = true;
    // dumpFitParameterSettings(); // Dump internal ROOT::Minimizer info
    // dumpMinuit2State();         // Dump internal ROOT::Minuit2Minimizer info
    _fitHasConverged_ = _rootMinimizer_->Minimize();
    getMonitor().isEnabled = false;

    // Make sure we are on the right spot
    updateBestfitPointCache();
    updateCacheToBestfitPoint();

    // export bf point with SIMPLEX
    getOwner().getOutputDirectory().write([&](TDirectory* saveDir){
      LogInfo << "Writing " << _minimizerType_ << "/Simplex best fit parameters..." << std::endl;
      GenericToolbox::writeInTFileWithObjTypeExt(
          GenericToolbox::mkdirTFile( saveDir, GenericToolbox::joinPath("postFit", _minimizerAlgo_) ),
          TNamed("parameterStateAfterSimplex", GenericToolbox::Json::toReadableString( getModelPropagator().getParametersManager().exportParameterInjectorConfig() ).c_str() )
      );
    });

    // Transfer the best point only. Simplex errors are not a Migrad covariance
    // or suitable replacements for the configured parameter step sizes.
    for( std::size_t i = 0; i < postfitCache.bestfitPoint.size(); ++i ){
      LogThrowIf(not originalMinimizer->SetVariableValue(i, postfitCache.bestfitPoint[i]),
                 "Could not transfer the Simplex best-fit value for parameter " << i);
    }

    LogInfo << getMonitor().convergenceMonitor.generateMonitorString(); // lasting printout
    LogInfo << "Simplex ended after " << getMonitor().nbEvalLikelihoodCalls - nbFitCallOffset << " calls." << std::endl;
  }

  getMonitor().minimizerTitle = _minimizerType_ + "/" + _minimizerAlgo_;
  getMonitor().stateTitleMonitor = "Running " + _rootMinimizer_->Options().MinimizerAlgorithm();
  getMonitor().stateTitleMonitor += " / Target EDM: " + std::to_string(getTargetEdm());

  getMonitor().isEnabled = true;
  // dumpFitParameterSettings(); // Dump internal ROOT::Minimizer info
  // dumpMinuit2State();         // Dump internal ROOT::Minuit2Minimizer info
  _fitHasConverged_ = _rootMinimizer_->Minimize();
  _minimizeDone_ = true;
  getMonitor().isEnabled = false;

  minimizationStopWatch.stop();
  updateBestfitPointCache();
  LogInfo << "Minimization stopped after " << GenericToolbox::toString(minimizationStopWatch.eval()) << std::endl;

  int nbMinimizeCalls = getMonitor().nbEvalLikelihoodCalls - nbFitCallOffset;

  LogInfo << "Minimization ended after " << nbMinimizeCalls << " calls." << std::endl;
  const auto parametersAtLimits = getBestFitParametersAtLimits();
  LogWarningIf(not parametersAtLimits.empty())
      << "Post-fit parameters at their limits:" << parametersAtLimits << std::endl;
  if( _useAnalyticGradient_ ){
    LogInfo << "Supplied gradient calls: " << _nbGradientCalls_ - nbGradientCallOffset << std::endl;
  }
  if(_minimizerType_ == "Minuit" or _minimizerType_ == "Minuit2") LogInfo << "Status code: " << GundamUtils::minuitStatusCodeStr.at(postfitCache.status) << std::endl;
  else LogInfo << "Status code: " << postfitCache.status << std::endl;
  if(_minimizerType_ == "Minuit" or _minimizerType_ == "Minuit2") LogInfo << "Covariance matrix status code: " << GundamUtils::covMatrixStatusCodeStr.at(postfitCache.covarianceStatus) << std::endl;
  else LogInfo << "Covariance matrix status code: " << postfitCache.covarianceStatus << std::endl;

  // Make sure we are on the right spot
  updateCacheToBestfitPoint();
  updateBestfitCovCache();

#ifdef GUNDAM_USING_BACKENDS
  // Reporting below reads host events and histograms, while the fit may have
  // kept its propagated state exclusively in the backend.
  auto& backendsManager = getOwner().getBackendsManager();
  if( backendsManager.hasBackend() ){
    if( backendsManager.getEngineView().propagation.requiresEventBinning() ){
      backendsManager.materialize(Backends::OutputRequest::EventState);
    }
    backendsManager.materialize(Backends::OutputRequest::EventWeights);
    backendsManager.materialize(Backends::OutputRequest::Histograms);
  }
#endif

  // The convergence monitor is sampled during minimization and can still
  // describe an earlier callback. Report the live buffers only after restoring
  // the best-fit point and materializing backend outputs used by reporting.
  const auto& bestFitLikelihood = getLikelihoodInterface().getBuffer();
  const double likelihoodDifference = bestFitLikelihood.totalLikelihood - postfitCache.minValue;
  const double comparisonTolerance = 1.e-8 * std::max(
      1., std::max(std::abs(postfitCache.minValue), std::abs(bestFitLikelihood.totalLikelihood)));
  std::ostringstream bestFitSummary;
  bestFitSummary << std::setprecision(std::numeric_limits<double>::max_digits10)
                 << "Best-fit likelihood:"
                 << "\n  Minuit FVAL: " << postfitCache.minValue << "(reduced: " << postfitCache.minValue/(fetchNbDegreeOfFreedom()) << ")"
                 << "\n  Re-evaluated total: " << bestFitLikelihood.totalLikelihood
                 << "\n  Statistical: " << bestFitLikelihood.statLikelihood
                 << "\n  Penalty: " << bestFitLikelihood.penaltyLikelihood
                 << "\n  Difference (total - FVAL): " << likelihoodDifference
                 << "\n  Comparison tolerance: " << comparisonTolerance;
  LogInfo << bestFitSummary.str() << std::endl;
  if( not std::isfinite(postfitCache.minValue) or not bestFitLikelihood.isValid()
      or std::abs(likelihoodDifference) > comparisonTolerance ){
    LogWarning << "Re-evaluated best-fit likelihood does not match Minuit FVAL. "
             << "Check propagation and backend synchronization; see best-fit likelihood summary above."
             << std::endl;
  }

  // export bf point
  getOwner().getOutputDirectory().write([&](TDirectory* saveDir){
    LogInfo << "Writing " << _minimizerType_ << "/" << _minimizerAlgo_ << " best fit parameters..." << std::endl;
    GenericToolbox::writeInTFileWithObjTypeExt(
        GenericToolbox::mkdirTFile( saveDir, GenericToolbox::joinPath("postFit", _minimizerAlgo_) ),
        TNamed("parameterStateAfterMinimize", GenericToolbox::Json::toReadableString( getModelPropagator().getParametersManager().exportParameterInjectorConfig() ).c_str() )
    );

    if( getMonitor().historyTree != nullptr ){
      LogInfo << "Saving LLH history..." << std::endl;
      GenericToolbox::writeInTFileWithObjTypeExt(saveDir, getMonitor().historyTree.get());
    }

    if( gradientDescentMonitor.isEnabled ){ saveGradientSteps(saveDir); }
  });

  if( _fitHasConverged_ ){ LogInfo << "Minimization has converged!" << std::endl; }
  else{ LogError << "Minimization did not converged." << std::endl; }

  LogInfo << "Post-fit event-rates:" << std::endl;
  LogInfo << getLikelihoodInterface().getSampleBreakdownTable() << std::endl;

  getOwner().getOutputDirectory().write([&](TDirectory* saveDir){
    LogInfo << "Writing convergence stats..." << std::endl;
    int toyIndex = getModelPropagator().getIThrow();
    int nIterations = postfitCache.nIterations;
    int nFitPars = postfitCache.nFree;
    double edmBestFit = postfitCache.edm;
    double fitStatus = postfitCache.status;
    double covStatus = postfitCache.covarianceStatus;
    double chi2MinFitter = postfitCache.minValue;
    double minimizationTimeInSec = minimizationStopWatch.eval().count();

    int nDof = fetchNbDegreeOfFreedom();
    int nbFitBins = getLikelihoodInterface().getNbSampleBins();

    auto bestFitStats = std::make_unique<TTree>("bestFitStats", "bestFitStats");
    bestFitStats->SetDirectory( nullptr );
    bestFitStats->Branch("fitConverged", &_fitHasConverged_);
    bestFitStats->Branch("fitStatusCode", &fitStatus);
    bestFitStats->Branch("covStatusCode", &covStatus);
    bestFitStats->Branch("edmBestFit", &edmBestFit);
    bestFitStats->Branch("nIterations", &nIterations);
    bestFitStats->Branch("chi2MinFitter", &chi2MinFitter);
    bestFitStats->Branch("toyIndex", &toyIndex);
    bestFitStats->Branch("nFitBins", &nbFitBins);
    bestFitStats->Branch("nbFreeParameters", getNbFreeParametersPtr());
    bestFitStats->Branch("nFitPars", &nFitPars);
    bestFitStats->Branch("nbDegreeOfFreedom", &nDof);

    bestFitStats->Branch("minimizationTimeInSec", &minimizationTimeInSec);
    bestFitStats->Branch("nCallsAtBestFit", &getMonitor().nbEvalLikelihoodCalls);
    bestFitStats->Branch("totalLikelihoodAtBestFit", &getLikelihoodInterface().getBuffer().totalLikelihood );
    bestFitStats->Branch("statLikelihoodAtBestFit",  &getLikelihoodInterface().getBuffer().statLikelihood );
    bestFitStats->Branch("penaltyLikelihoodAtBestFit",  &getLikelihoodInterface().getBuffer().penaltyLikelihood );

    std::vector<GenericToolbox::RawDataArray> samplesArrList(getModelPropagator().getSampleSet().getSampleList().size());
    int iSample{-1};
    for( auto& samplePair : getLikelihoodInterface().getSamplePairList() ){
      if( not samplePair.model->isEnabled() ) continue;

      std::vector<std::string> leavesDict;
      iSample++;

      leavesDict.emplace_back("llhSample/D");
      samplesArrList[iSample].writeRawData( getLikelihoodInterface().evalStatLikelihood( samplePair ) );

      int nBins = samplePair.model->getHistogram().getNbBins();
      for( int iBin = 0 ; iBin < nBins ; iBin++ ){
        leavesDict.emplace_back("llhSample_bin" + std::to_string(iBin) + "/D");
        samplesArrList[iSample].writeRawData( getLikelihoodInterface().getJointProbabilityPtr()->eval(samplePair, iBin) );
      }

      samplesArrList[iSample].lock();
      bestFitStats->Branch(
          GenericToolbox::generateCleanBranchName(samplePair.model->getName()).c_str(),
          &samplesArrList[iSample].getRawDataArray()[0],
          GenericToolbox::joinVectorString(leavesDict, ":").c_str()
      );
    }

    std::vector<GenericToolbox::RawDataArray> parameterSetArrList(getModelPropagator().getParametersManager().getParameterSetsList().size());
    int iParSet{-1};
    for( auto& parSet : getModelPropagator().getParametersManager().getParameterSetsList() ){
      if( not parSet.isEnabled() ) continue;

      std::vector<std::string> leavesDict;
      iParSet++;

      leavesDict.emplace_back("llhPenalty/D");
      parameterSetArrList[iParSet].writeRawData( getLikelihoodInterface().evalPenaltyLikelihood( parSet ) );

      for( auto& par : parSet.getParameterList() ){
        if( not par.isEnabled() ){ continue; }
        leavesDict.emplace_back(GenericToolbox::generateCleanBranchName(par.getTitle()) + "/D");
        parameterSetArrList[iParSet].writeRawData(par.getParameterValue());
      }

      if( leavesDict.empty() ){ continue; }
      bestFitStats->Branch(
          GenericToolbox::generateCleanBranchName(parSet.getName()).c_str(),
          &parameterSetArrList[iParSet].getRawDataArray()[0],
          GenericToolbox::joinVectorString(leavesDict, ":").c_str()
      );
    }

    bestFitStats->Fill();
    GenericToolbox::mkdirTFile(saveDir, "postFit")->WriteObject(bestFitStats.get(), bestFitStats->GetName());

    LogInfo << "Writing " << _minimizerType_ << "/" << _minimizerAlgo_ << " post-fit errors" << std::endl;
    this->writePostFitData(GenericToolbox::mkdirTFile(saveDir, GenericToolbox::joinPath("postFit", _minimizerAlgo_)));
    GenericToolbox::triggerTFileWrite(GenericToolbox::mkdirTFile(saveDir, GenericToolbox::joinPath("postFit", _minimizerAlgo_)));

  });

  if( _fitHasConverged_ ){ setMinimizerStatus(0); }
  else{ setMinimizerStatus(postfitCache.status); }
}
void RootMinimizer::calcErrors(){

  LogThrowIf(not isInitialized(), "not initialized");

  // Probe the point reported by the minimizer, independently of its last FCN call.
  updateBestfitPointCache();
  if( _errorAlgo_ == "Hesse" ){
    const auto parametersAtLimits = getBestFitParametersAtLimits();
    LogThrowIf(not parametersAtLimits.empty(),
        "Cannot run HESSE with post-fit parameters at their limits:" << parametersAtLimits);
  }
  updateCacheToBestfitPoint();
  checkFlatDirections();

  LogInfo << std::endl << GenericToolbox::addUpDownBars("Calling calcErrors()...") << std::endl;

  int nbFitCallOffset = getMonitor().nbEvalLikelihoodCalls;
  LogInfo << "Fit call offset: " << nbFitCallOffset << std::endl;

  if     ( _errorAlgo_ == "Minos" ){
    LogInfo << std::endl << GenericToolbox::addUpDownBars("Calling MINOS...") << std::endl;

    double errLow, errHigh;
    _rootMinimizer_->SetPrintLevel(0);
    LogThrowIf(postfitCache.bestfitPoint.empty(), "Best-fit point cache is empty.");
    LogThrowIf(postfitCache.variableNames.empty(), "Best-fit variable name cache is empty.");

    for( int iFitPar = 0 ; iFitPar < int(postfitCache.bestfitPoint.size()) ; iFitPar++ ){
      LogInfo << "Evaluating: " << postfitCache.variableNames[iFitPar] << "..." << std::endl;

      getMonitor().isEnabled = true;
      bool isOk = _rootMinimizer_->GetMinosError(iFitPar, errLow, errHigh);
      getMonitor().isEnabled = false;

#if ROOT_VERSION_CODE >= ROOT_VERSION(6,23,02)
      LogInfo << GundamUtils::minosStatusCodeStr.at(_rootMinimizer_->MinosStatus()) << std::endl;
#endif
      if( isOk ){
        LogInfo << postfitCache.variableNames[iFitPar] << ": " << errLow << " <- " << postfitCache.bestfitPoint[iFitPar] << " -> +" << errHigh << std::endl;
      }
      else{
        LogError << postfitCache.variableNames[iFitPar] << ": " << errLow << " <- " << postfitCache.bestfitPoint[iFitPar] << " -> +" << errHigh
                 << " - MINOS returned an error." << std::endl;
      }
    }

    // Put back at minimum
    LogThrowIf(not setFitParameterValues(postfitCache.bestfitPoint.data()), "Invalid cached best-fit parameter values.");
  } // Minos
  else if( _errorAlgo_ == "Hesse" ){

    if( _restoreStepSizeBeforeHesse_ ){
      LogNotice << "Restoring step size before HESSE..." << std::endl;
      for( int iFitPar = 0 ; iFitPar < int(getMinimizerFitParameterPtr().size()) ; iFitPar++ ){
        auto& par = *getMinimizerFitParameterPtr()[iFitPar];
        if(not useNormalizedFitSpace()){ _rootMinimizer_->SetVariableStepSize(iFitPar, par.getStepSize() * _stepSizeScaling_); }
        else{ _rootMinimizer_->SetVariableStepSize(iFitPar, ParameterSet::toNormalizedParRange(par.getStepSize() * _stepSizeScaling_, par)); } // should be 1
      }
    }

    // Make sure we are on the right spot
    updateBestfitPointCache();
    updateCacheToBestfitPoint();

    getMonitor().minimizerTitle = _minimizerType_ + "/" + _errorAlgo_;
    getMonitor().stateTitleMonitor = "Running HESSE";

    GenericToolbox::Time::Timer errorStopWatch;
    errorStopWatch.start();

    getMonitor().isEnabled = true;
    _fitHasConverged_ = _rootMinimizer_->Hesse();
    getMonitor().isEnabled = false;

    errorStopWatch.stop();
    updateBestfitPointCache();
    LogInfo << "Error calculation took: " << GenericToolbox::toString(errorStopWatch.eval()) << std::endl;

    LogInfo << "Hesse ended after " << getMonitor().nbEvalLikelihoodCalls - nbFitCallOffset << " calls." << std::endl;
    // Minuit2 adds 100 * hesseStatus to the minimization status.
    int hesseStatus = postfitCache.status;
    if( _minimizerType_ == "Minuit2" and hesseStatus >= 0 ){ hesseStatus = (hesseStatus / 100) % 10; }
    auto hesseStatusIt = GundamUtils::hesseStatusCodeStr.find(hesseStatus);
    LogInfo << "HESSE status code: " << postfitCache.status << " - "
            << (hesseStatusIt != GundamUtils::hesseStatusCodeStr.end() ? hesseStatusIt->second : "Unknown HESSE status")
            << std::endl;
    auto covStatusIt = GundamUtils::covMatrixStatusCodeStr.find(postfitCache.covarianceStatus);
    LogInfo << "Covariance matrix status code: "
            << (covStatusIt != GundamUtils::covMatrixStatusCodeStr.end() ? covStatusIt->second : std::to_string(postfitCache.covarianceStatus))
            << std::endl;

    // Make sure we are on the right spot
    updateCacheToBestfitPoint();
    updateBestfitCovCache();

    if(not _fitHasConverged_){
      LogError << "Hesse did not converge." << std::endl;
      LogError << getMonitor().convergenceMonitor.generateMonitorString(); // lasting printout
    }
    else{
      LogInfo << "Hesse converged." << std::endl;
      LogInfo << getMonitor().convergenceMonitor.generateMonitorString(); // lasting printout
    }

    getOwner().getOutputDirectory().write([&](TDirectory* saveDir){
      int covStatus = postfitCache.covarianceStatus;
      int hesseStatusCode = postfitCache.status;

      auto hesseStats = std::make_unique<TTree>("hesseStats", "hesseStats");
      hesseStats->SetDirectory(nullptr);
      hesseStats->Branch("hesseStatusCode", &hesseStatusCode);
      hesseStats->Branch("covStatusCode", &covStatus);

      double errorTimeInSec = errorStopWatch.eval().count();
      hesseStats->Branch("errorTimeInSec", &errorTimeInSec);

      hesseStats->Fill();
      GenericToolbox::mkdirTFile(saveDir, "postFit/Hesse")->WriteObject(hesseStats.get(), hesseStats->GetName());

      LogInfo << "Writing HESSE post-fit errors" << std::endl;
      this->writePostFitData(GenericToolbox::mkdirTFile(saveDir, "postFit/Hesse"));
      GenericToolbox::triggerTFileWrite(GenericToolbox::mkdirTFile(saveDir, "postFit/Hesse"));
    });
  }
  else{
    LogError << GET_VAR_NAME_VALUE(_errorAlgo_) << " not implemented." << std::endl;
  }
}
int RootMinimizer::checkFlatDirections(){
  if( not isInitialized() or _rootMinimizer_ == nullptr ){
    LogWarning << "Cannot check LLH flat directions before minimizer initialization." << std::endl;
    return 0;
  }
  LogInfo << "Checking LLH flat directions..." << std::endl;
  const auto evaluate = [this](){
    getOwner().evaluateLikelihood();
    return getLikelihoodInterface().getLastLikelihood();
  };

  double reference;
  try{ reference = evaluate(); }
  catch( const std::exception& error ){
    LogWarning << "Cannot check LLH flat directions: " << error.what() << std::endl;
    return 0;
  }
  if( not std::isfinite(reference) ){
    LogWarning << "Cannot check LLH flat directions at non-finite LLH = " << reference << std::endl;
    return 0;
  }

  int nFlatDirections{0};
  const double tolerance = 32 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(reference));
  for( size_t iPar = 0; iPar < getMinimizerFitParameterPtr().size(); ++iPar ){
    auto& par = *getMinimizerFitParameterPtr()[iPar];
    if( not par.isEnabled() or par.isFixed() or _rootMinimizer_->IsFixedVariable(iPar) ){ continue; }
    const double value = par.getParameterValue();
    const auto& bounds = par.getParameterLimits();
    double step = std::abs(par.getStepSize() * _stepSizeScaling_) * 0.01;
    if( not std::isfinite(step) or step <= 0 ){
      LogWarning << "Cannot check LLH flat direction for " << par.getFullTitle()
               << ": value = " << value << ", invalid step = " << step << std::endl;
      continue;
    }

    try{
      // Confirm small variations at two scales, to avoid mistaking roundoff
      // at a single tiny step for a flat direction.
      for( int iScale = 0; iScale < 2; ++iScale ){
        double h = step * (iScale == 0 ? 1. : 10.);
        double x1, x2;
        const double below = bounds.hasLowerBound() ? value - bounds.min : std::numeric_limits<double>::infinity();
        const double above = bounds.hasUpperBound() ? bounds.max - value : std::numeric_limits<double>::infinity();
        if( below >= h and above >= h ){ x1 = value - h; x2 = value + h; }
        else{
          // Near a limit, use two inward points and a one-sided quadratic fit.
          const double direction = above >= below ? 1. : -1.;
          h = std::min(h, (direction > 0 ? above : below) / 2.);
          x1 = value + direction * h;
          x2 = value + direction * 2 * h;
        }
        if( x1 == value or x2 == value or x1 == x2 or h <= 0 ){
          LogWarning << "Cannot resolve LLH probe steps for " << par.getFullTitle() << ": value = " << value << std::endl;
          break;
        }
        par.setParameterValue(x1, true);
        const double f1 = evaluate();
        par.setParameterValue(x2, true);
        const double f2 = evaluate();
        par.setParameterValue(value, true);

        if( not std::isfinite(f1) or not std::isfinite(f2) ){
          LogWarning << "Non-finite LLH probe for " << par.getFullTitle() << ": value = " << value
                   << ", f0 = " << reference << ", f1 = " << f1 << ", f2 = " << f2 << std::endl;
          break;
        }
        const double slope1 = (f1 - reference) / (x1 - value);
        const double slope2 = (f2 - reference) / (x2 - value);
        const double secondDerivative = 2 * (slope2 - slope1) / (x2 - x1);
        const double firstDerivative = slope1 - 0.5 * secondDerivative * (x1 - value);
        if( std::abs(f1 - reference) > tolerance or std::abs(f2 - reference) > tolerance ){ break; }
        if( iScale == 0 ){ continue; }

        std::ostringstream message;
        message << std::setprecision(std::numeric_limits<double>::max_digits10)
                << "Flat LLH direction: " << par.getFullTitle() << ", value = " << value
                << ", first derivative = " << firstDerivative << ", second derivative = " << secondDerivative
                << ", x1 = " << x1 << ", x2 = " << x2
                << ", f0 = " << reference << ", f1 = " << f1 << ", f2 = " << f2;
        ++nFlatDirections;
        if( firstDerivative == 0. and secondDerivative == 0. ){ LogError << message.str() << std::endl; }
        else{ LogWarning << message.str() << std::endl; }
      }
    }
    catch( const std::exception& error ){
      par.setParameterValue(value, true);
      LogWarning << "Could not check LLH flat direction for " << par.getFullTitle()
               << ": value = " << value << ", " << error.what() << std::endl;
    }
  }
  // Restore the propagated model and likelihood buffers, not just parameter
  // values. These evaluations bypass fit counters/monitors.
  try{ evaluate(); }
  catch( const std::exception& error ){
    LogWarning << "Could not restore LLH after checking flat directions: " << error.what() << std::endl;
  }
  return nFlatDirections;
}

void RootMinimizer::scanParameters( TDirectory* saveDir_ ){
  LogThrowIf(not isInitialized());

  getOwner().getParameterScanner().setGraphTitles( _minimizeDone_ ? "Post-fit scan": "Pre-fit scan" );

  LogInfo << "Performing scans of fit parameters..." << std::endl;
  for( int iPar = 0 ; iPar < getMinimizer()->NDim() ; iPar++ ){
    if( getMinimizer()->IsFixedVariable(iPar) ){
      LogNotice << getMinimizer()->VariableName(iPar)
                 << " is fixed. Skipping..." << std::endl;
      continue;
    }
    getOwner().getParameterScanner().scanParameter(*getMinimizerFitParameterPtr()[iPar], saveDir_);
  } // iPar
  for( auto& parSet : this->getModelPropagator().getParametersManager().getParameterSetsList() ){
    if( not parSet.isEnabled() ) continue;
    if( parSet.isEnableEigenDecomp() ){
      LogNotice << parSet.getName() << " is using eigen decomposition. Scanning original parameters..." << std::endl;
      for( auto& par : parSet.getParameterList() ){
        if( not par.isEnabled() ) continue;
        getOwner().getParameterScanner().scanParameter(par, saveDir_);
      }
    }
  }

  GenericToolbox::triggerTFileWrite(saveDir_);
}
double RootMinimizer::evalFit(const double *parArray_){
  auto out = MinimizerBase::evalFit(parArray_);

  // check the gradient steps
  if( GenericToolbox::toLowerCase(_minimizerType_) == "minuit2" ){

    if( gradientDescentMonitor.isEnabled ){

      auto& gradient = gradientDescentMonitor;

      // When gradient descent base minimizer probe a point toward the
      // minimum, every parameter get updated
      size_t nbValidPars = std::count_if(
              _minimizerParameterPtrList_.begin(), _minimizerParameterPtrList_.end(),
              [](const Parameter* par_){ return not ( par_->isPenaltyDisabled() or not par_->isEnabled() ); } );
      size_t nParUpdated = std::count_if(
              _minimizerParameterPtrList_.begin(), _minimizerParameterPtrList_.end(),
              [](const Parameter* par_){ return par_->gotUpdated(); } );

      bool isGradientDescentStep = (nParUpdated == nbValidPars);

      if( nParUpdated >= 5 ) {
        // It's a partial gradient step (should be more than 5 since HESSE can change 4 params at a time)
        // Some parameters can be left unchanged by the minimizer: could indicate some problems in the parametrization
        isGradientDescentStep = true;
      }

      if( isGradientDescentStep or gradient.stepPointList.empty() ){

        if( gradient.stepPointList.empty() ){
          // add the initial point
          LogNotice << "Adding initial point of the gradient monitor: ";
          gradient.addStep( this );
        }
        else{
          if( gradient.stepPointList.back().fitCallNb == _monitor_.nbEvalLikelihoodCalls - 1 ){
            LogNotice << "Minimizer is adjusting the step size: ";
            gradient.fillLastStep( this );
          }
          else{
            LogNotice << "Gradient step detected at iteration #" << _monitor_.nbEvalLikelihoodCalls;
            if(nParUpdated != nbValidPars){ LogNotice << " (PARTIAL: " << nParUpdated << "/" << nbValidPars << ")"; }
            LogNotice << ": ";
            gradient.addStep( this );
          }
        }

        if( gradient.stepPointList.size() >= 2 ){
          LogNotice << gradient.getLastStepValue("Total") + gradient.getLastStepDeltaValue("Total") << " -> ";
        }
        LogNotice << gradient.getLastStepValue("Total") << std::endl;
      }
    }
  }

  return out;
}


// const getters
double RootMinimizer::getTargetEdm() const{
  // Migrad: The default tolerance is 0.1, and the minimization will stop
  // when the estimated vertical distance to the minimum (EDM) is less
  // than 0.001*[tolerance]*UP (see SET ERR).
  // UP:
  // Minuit defines parameter errors as the change in parameter value required
  // to change the function value by UP. Normally, for chisquared fits
  // UP=1, and for negative log likelihood, UP=0.5
  return 0.001 * _tolerance_ * 1;
}

// core
void RootMinimizer::throwPostfitParameters(){
  LogThrowIf(not isInitialized(), "not initialized");
  LogThrowIf(_rootMinimizer_ == nullptr, "Invalid root minimizer");
  LogThrowIf(postfitCache.bestfitPoint.empty(), "Best-fit point cache is empty.");
  LogThrowIf(postfitCache.covariance == nullptr, "Best-fit covariance cache is empty.");
  LogThrowIf(postfitCache.choleskyCovariance == nullptr, "Best-fit covariance Cholesky cache is empty.");
  LogThrowIf(postfitCache.throwParIndexList.empty(), "Best-fit covariance throw parameter index cache is empty.");
  LogThrowIf(int(postfitCache.bestfitPoint.size()) != postfitCache.covariance->GetNrows(),
             "Best-fit point cache dimension (" << postfitCache.bestfitPoint.size()
             << ") does not match covariance cache dimension (" << postfitCache.covariance->GetNrows() << ").");

  std::vector<double> thrownParValues(postfitCache.bestfitPoint);

  auto thrownOffsets = GenericToolbox::throwCorrelatedParameters(postfitCache.choleskyCovariance.get());
  for( int iThrowPar = 0 ; iThrowPar < int(postfitCache.throwParIndexList.size()) ; iThrowPar++ ){
    int iFitPar = postfitCache.throwParIndexList[iThrowPar];
    thrownParValues[iFitPar] += thrownOffsets[iThrowPar];
  }

  LogThrowIf(not setFitParameterValues(thrownParValues.data()), "Invalid thrown post-fit parameter values.");
}

void RootMinimizer::saveMinimizerSettings( TDirectory* saveDir_) const {
  LogInfo << "Saving minimizer settings..." << std::endl;

  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("minimizerType", _minimizerType_.c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("minimizerAlgo", _minimizerAlgo_.c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("useAnalyticGradient", std::to_string(_useAnalyticGradient_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("strategy", std::to_string(_strategy_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("printLevel", std::to_string(_printLevel_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("targetEDM", std::to_string(this->getTargetEdm()).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("maxIterations", std::to_string(_maxIterations_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("maxFcnCalls", std::to_string(_maxFcnCalls_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("tolerance", std::to_string(_tolerance_).c_str()) );
  std::ostringstream precision;
  precision << std::setprecision(std::numeric_limits<double>::max_digits10) << getFunctionPrecision();
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("functionPrecision", precision.str().c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("stepSizeScaling", std::to_string(_stepSizeScaling_).c_str()) );
  GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("useNormalizedFitSpace", std::to_string(useNormalizedFitSpace()).c_str()) );

  if( _preFitWithSimplex_ ){
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("enableSimplexBeforeMinimize", std::to_string(_preFitWithSimplex_).c_str()) );
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("simplexMaxFcnCalls", std::to_string(_simplexMaxFcnCalls_).c_str()) );
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("simplexToleranceLoose", std::to_string(_simplexToleranceLoose_).c_str()) );
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("simplexStrategy", std::to_string(_simplexStrategy_).c_str()) );
  }

  if( isErrorCalcEnabled() ){
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("enablePostFitErrorFit", std::to_string(isErrorCalcEnabled()).c_str()) );
    GenericToolbox::writeInTFileWithObjTypeExt( saveDir_, TNamed("errorAlgo", _errorAlgo_.c_str()) );
  }
}

// protected
void RootMinimizer::writePostFitData( TDirectory* saveDir_) {
  LogInfo << __METHOD_NAME__ << std::endl;
  LogThrowIf(not isInitialized(), "not initialized");
  LogThrowIf(saveDir_==nullptr, "Save dir not specified");
  LogThrowIf(postfitCache.covariance == nullptr, "Best-fit covariance cache is empty.");
  LogThrowIf(postfitCache.variableNames.empty(), "Best-fit variable name cache is empty.");
  LogThrowIf(int(postfitCache.variableNames.size()) != postfitCache.covariance->GetNrows(),
             "Best-fit variable name cache dimension (" << postfitCache.variableNames.size()
             << ") does not match covariance cache dimension (" << postfitCache.covariance->GetNrows() << ").");

  LogInfo << "Loading post-fit covariance matrix from cache" << std::endl;
  auto* matricesDir = GenericToolbox::mkdirTFile(saveDir_, "hessian");

  TMatrixDSym postfitCovarianceMatrix(*postfitCache.covariance);
  TMatrixDSym postfitHessianMatrix(*postfitCache.covariance);
  int nFitPars = postfitCovarianceMatrix.GetNrows();

  std::function<void(TDirectory*)> decomposeCovarianceMatrixFct = [&](TDirectory* outDir_){

    std::function<void(TH1*)> applyLooks = [&](TH1* hist_){
      if(hist_->GetDimension() == 2){
        hist_->SetDrawOption("COLZ");
        GenericToolbox::fixTH2display((TH2*) hist_);
        hist_->GetYaxis()->SetLabelSize(0.02);
      }
      hist_->GetXaxis()->SetLabelSize(0.02);
    };
    std::function<void(TH1*)> applyBinLabels = [&](TH1* hist_){
      for( int iPar = 0 ; iPar < int(postfitCache.variableNames.size()) ; iPar++ ){
        hist_->GetXaxis()->SetBinLabel(iPar+1, postfitCache.variableNames[iPar].c_str());
        if(hist_->GetDimension() >= 2) hist_->GetYaxis()->SetBinLabel(iPar+1, postfitCache.variableNames[iPar].c_str());
      }
      applyLooks(hist_);
    };

    {
      LogInfo << "Writing post-fit cov matrices" << std::endl;
      auto postFitCovarianceTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D((TMatrixD*) &postfitCovarianceMatrix) );
      applyBinLabels(postFitCovarianceTH2D.get());
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postFitCovarianceTH2D.get(), "postfitCovariance");

      auto postfitCorrelationMatrix = std::unique_ptr<TMatrixD>(GenericToolbox::convertToCorrelationMatrix((TMatrixD*) &postfitCovarianceMatrix));
      auto postfitCorrelationTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(postfitCorrelationMatrix.get()));
      applyBinLabels(postfitCorrelationTH2D.get());
      postfitCorrelationTH2D->GetZaxis()->SetRangeUser(-1,1);
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postfitCorrelationTH2D.get(), "postfitCorrelation");
    }

    {
      LogInfo << "Writing post-fit hessian matrices" << std::endl;
      auto postFitHessianTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D((TMatrixD*) &postfitHessianMatrix) );
      applyBinLabels(postFitHessianTH2D.get());
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postFitHessianTH2D.get(), "postfitHessian");

      auto postfitHessianCorMatrix = std::unique_ptr<TMatrixD>(GenericToolbox::convertToCorrelationMatrix((TMatrixD*) &postfitHessianMatrix));
      auto postfitHessianCorTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(postfitHessianCorMatrix.get()));
      applyBinLabels(postfitHessianCorTH2D.get());
      postfitHessianCorTH2D->GetZaxis()->SetRangeUser(-1,1);
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postfitHessianCorTH2D.get(), "postfitHessianCorrelation");
    }

    // Fitter covariance matrix decomposition
    // first check if the post-cov matrix has NaN -> TMatrixDSymEigen crashes otherwise
    bool hasNan{false};
    for( int iRow = 0 ; iRow < postfitCovarianceMatrix.GetNrows() ; iRow++ ){
      for( int iCol = 0 ; iCol < postfitCovarianceMatrix.GetNcols() ; iCol++ ){
        if( std::isnan(postfitCovarianceMatrix[iRow][iCol]) ){ hasNan = true; break; }
      }
    }


    if( hasNan ){ LogWarning << "Skipping cov matrix decomposition as NaN values are present." << std::endl; }
    else{
      LogInfo << "Eigen decomposition of the post-fit covariance matrix" << std::endl;
      TMatrixDSymEigen decompCovMatrix(postfitCovarianceMatrix);

      auto eigenVectors = std::unique_ptr<TH2D>( GenericToolbox::convertTMatrixDtoTH2D(&decompCovMatrix.GetEigenVectors()) );
      applyBinLabels(eigenVectors.get());

      if( not GundamGlobals::isLightOutputMode() ) {
        GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition"), eigenVectors.get(), "eigenVectors");
      }

      auto eigenValues = std::unique_ptr<TH1D>( GenericToolbox::convertTVectorDtoTH1D(&decompCovMatrix.GetEigenValues()) );

      applyBinLabels(eigenValues.get());
      if( not GundamGlobals::isLightOutputMode() ) {
        GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition"), eigenValues.get(), "eigenValues");
      }

      double conditioning = decompCovMatrix.GetEigenValues().Min() / decompCovMatrix.GetEigenValues().Max();
      LogInfo << "Post-fit error conditioning is: " << conditioning << std::endl;

      LogInfo << "Reconstructing postfit hessian matrix..." << std::endl;
      auto eigenValuesInv = TVectorD(decompCovMatrix.GetEigenValues());
      for( int iEigen = 0 ; iEigen < eigenValuesInv.GetNrows() ; iEigen++ ){ eigenValuesInv[iEigen] = 1./eigenValuesInv[iEigen]; }
      auto diagonalMatrixInv = std::unique_ptr<TMatrixD>( GenericToolbox::makeDiagonalMatrix(&eigenValuesInv) );
      auto invEigVectors = TMatrixD(decompCovMatrix.GetEigenVectors());
      invEigVectors.T();

      TMatrixD hessianMatrix(nFitPars, nFitPars); hessianMatrix.Zero();
      hessianMatrix += decompCovMatrix.GetEigenVectors();
      hessianMatrix *= (*diagonalMatrixInv);
      hessianMatrix *= invEigVectors;

      if( not GundamGlobals::isLightOutputMode() ){
        auto postfitHessianTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(&hessianMatrix));
        postfitHessianTH2D->SetDirectory(nullptr);
        applyBinLabels(postfitHessianTH2D.get());
        GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postfitHessianTH2D.get(), "postfitHessianReconstructed");
      }

      if( _generatedPostFitEigenBreakdown_ ){
        LogInfo << "Eigen breakdown..." << std::endl;
        TH1D eigenBreakdownHist("eigenBreakdownHist", "eigenBreakdownHist",
                                nFitPars, -0.5, nFitPars - 0.5);
        std::vector<TH1D> eigenBreakdownAccum(decompCovMatrix.GetEigenValues().GetNrows(), eigenBreakdownHist);
        TH1D* lastAccumHist{nullptr};
        std::string progressTitle = LogNotice.getPrefixString() + "Accumulating eigen components...";
        for (int iEigen = decompCovMatrix.GetEigenValues().GetNrows() - 1; iEigen >= 0; iEigen--) {
          GenericToolbox::displayProgressBar(decompCovMatrix.GetEigenValues().GetNrows() - iEigen, decompCovMatrix.GetEigenValues().GetNrows(), progressTitle);
          // iEigen = 0 -> largest error contribution
          // Drawing in the back -> iEigen = 0 should be last in the accum plot
          if( lastAccumHist != nullptr ) eigenBreakdownAccum[iEigen] = *lastAccumHist;
          else eigenBreakdownAccum[iEigen] = eigenBreakdownHist;
          lastAccumHist = &eigenBreakdownAccum[iEigen];

          eigenBreakdownHist.SetTitle(Form("Parameter breakdown for eigen #%i = %f", iEigen,
                                           decompCovMatrix.GetEigenValues()[iEigen]));
          eigenBreakdownHist.SetLineColor(GenericToolbox::defaultColorWheel[iEigen%int(GenericToolbox::defaultColorWheel.size())]);
          eigenBreakdownHist.SetLabelSize(0.02);
          for ( int iPar = nFitPars - 1; iPar >= 0; iPar--) {
            eigenBreakdownHist.SetBinContent(iPar + 1,
                                             decompCovMatrix.GetEigenVectors()[iPar][iEigen] *
                                             decompCovMatrix.GetEigenVectors()[iPar][iEigen] *
                                             decompCovMatrix.GetEigenValues()[iEigen]
            );
          }
          applyBinLabels(&eigenBreakdownHist);
          applyBinLabels(&eigenBreakdownAccum[iEigen]);

          GenericToolbox::writeInTFileWithObjTypeExt(
              GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition/eigenBreakdown"),
              &eigenBreakdownHist, Form("eigen#%i", iEigen));

          eigenBreakdownAccum[iEigen].Add(&eigenBreakdownHist);
          eigenBreakdownAccum[iEigen].SetLabelSize(0.02);
          eigenBreakdownAccum[iEigen].SetLineColor(kBlack);
          eigenBreakdownAccum[iEigen].SetFillColor(GenericToolbox::defaultColorWheel[iEigen%int(GenericToolbox::defaultColorWheel.size())]);

          int cycle = iEigen/int(GenericToolbox::defaultColorWheel.size());
          if( cycle > 0 ) eigenBreakdownAccum[iEigen].SetFillStyle( short(3044 + 100 * (cycle%10)) );
          else eigenBreakdownAccum[iEigen].SetFillStyle(1001);
        }

        // normalize to the maximum hist
        double minYval{std::nan("")};
        for (int iEigen = decompCovMatrix.GetEigenValues().GetNrows() - 1; iEigen >= 0; iEigen--) {
          for (int iPar = 0 ; iPar < eigenBreakdownAccum[iEigen].GetNbinsX() ; iPar++ ) {
            eigenBreakdownAccum[iEigen].SetBinContent(
                iPar + 1,
                eigenBreakdownAccum[iEigen].GetBinContent(iPar + 1)
                /eigenBreakdownAccum[0].GetBinContent(iPar + 1)
            );
            if( std::isnan(minYval) ){ minYval = eigenBreakdownAccum[iEigen].GetBinContent(iPar + 1); }
            else{
              minYval = std::min(minYval, eigenBreakdownAccum[iEigen].GetBinContent(iPar + 1));
            }
          }
        }

        TCanvas accumPlot("accumPlot", "accumPlot", 1280, 720);
        TLegend l(0.15, 0.4, 0.3, 0.85);
        bool isFirst{true};
        for (int iEigen = 0; iEigen < int(eigenBreakdownAccum.size()); iEigen++) {
          if( iEigen < GenericToolbox::defaultColorWheel.size() ){
            l.AddEntry(&eigenBreakdownAccum[iEigen], Form("Eigen #%i = %f", iEigen, decompCovMatrix.GetEigenValues()[iEigen]));
          }
          accumPlot.cd();
          if( isFirst ){
            eigenBreakdownAccum[iEigen].SetTitle("Hessian eigen composition of post-fit errors");
            eigenBreakdownAccum[iEigen].GetYaxis()->SetRangeUser(minYval, eigenBreakdownAccum[iEigen].GetMaximum()*1.2);
            eigenBreakdownAccum[iEigen].GetYaxis()->SetTitle("Hessian eigen composition of postfit errors");
            eigenBreakdownAccum[iEigen].Draw("HIST");
          }
          else{
            eigenBreakdownAccum[iEigen].Draw("HIST SAME");
          }
          isFirst = false;
        }
        l.Draw();
        gPad->SetGridx();
        gPad->SetGridy();

        if( not GundamGlobals::isLightOutputMode() ) {
          GenericToolbox::cleanupForDisplay(&accumPlot);
          RootUtils::writeCanvas(GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition"), &accumPlot, "eigenBreakdown");
        }
      }

      if( _generatedPostFitParBreakdown_ ){
        LogInfo << "Parameters breakdown..." << std::endl;
        TH1D parBreakdownHist("parBreakdownHist", "parBreakdownHist",
                              decompCovMatrix.GetEigenValues().GetNrows(), -0.5,
                              decompCovMatrix.GetEigenValues().GetNrows() - 0.5);
        std::vector<TH1D> parBreakdownAccum(nFitPars);
        TH1D* lastAccumHist{nullptr};
        for ( int iPar = nFitPars - 1; iPar >= 0; iPar--){

          if( lastAccumHist != nullptr ) parBreakdownAccum[iPar] = *lastAccumHist;
          else parBreakdownAccum[iPar] = parBreakdownHist;
          lastAccumHist = &parBreakdownAccum[iPar];

          parBreakdownHist.SetLineColor(GenericToolbox::defaultColorWheel[iPar%int(GenericToolbox::defaultColorWheel.size())]);

          parBreakdownHist.SetTitle(Form("Eigen breakdown for parameter #%i: %s", iPar, postfitCache.variableNames[iPar].c_str()));
          for (int iEigen = decompCovMatrix.GetEigenValues().GetNrows() - 1; iEigen >= 0; iEigen--){
            parBreakdownHist.SetBinContent(
                iPar+1,
                decompCovMatrix.GetEigenVectors()[iPar][iEigen]
                * decompCovMatrix.GetEigenVectors()[iPar][iEigen]
                * decompCovMatrix.GetEigenValues()[iEigen]
            );
          }
          GenericToolbox::writeInTFileWithObjTypeExt(
              GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition/parBreakdown"),
              &parBreakdownHist, Form("par#%i", iPar)
          );

          parBreakdownAccum[iPar].Add(&parBreakdownHist);
          parBreakdownAccum[iPar].SetLabelSize(0.02);
          parBreakdownAccum[iPar].SetLineColor(kBlack);
          parBreakdownAccum[iPar].SetFillColor(GenericToolbox::defaultColorWheel[iPar%int(GenericToolbox::defaultColorWheel.size())]);
        }
        TCanvas accumPlot("accumParPlot", "accumParPlot", 1280, 720);
        bool isFirst{true};
        for (auto & parHist : parBreakdownAccum) {
          accumPlot.cd();
          isFirst ? parHist.Draw("HIST") : parHist.Draw("HIST SAME");
          isFirst = false;
        }

        if( not GundamGlobals::isLightOutputMode() ) {
          GenericToolbox::cleanupForDisplay(&accumPlot);
          RootUtils::writeCanvas(
              GenericToolbox::mkdirTFile(outDir_, "eigenDecomposition"),
              &accumPlot, "parBreakdown"
          );
        }
      }

    }

    // Post-fit covariance matrix in original phase space
    {
      std::function<void(TH1*, const std::vector<std::string>&)> applyBinLabelsOrig = [&](TH1* hist_, const std::vector<std::string>& labels_){
        for(int iPar = 0 ; iPar < int(labels_.size()) ; iPar++ ){
          hist_->GetXaxis()->SetBinLabel(iPar+1, labels_[iPar].c_str());
          if(hist_->GetDimension() >= 2) hist_->GetYaxis()->SetBinLabel(iPar+1, labels_[iPar].c_str());
        }
        applyLooks(hist_);
      };

      int nGlobalPars{0};
      for( const auto& parSet : getModelPropagator().getParametersManager().getParameterSetsList() ){ if( parSet.isEnabled() ) nGlobalPars += int(parSet.getNbParameters()); }

      // Reconstruct the global passage matrix
      std::vector<std::string> parameterLabels(nGlobalPars);
      auto globalPassageMatrix = std::make_unique<TMatrixD>(nGlobalPars, nGlobalPars);
      for(int i = 0 ; i < nGlobalPars; i++ ){ (*globalPassageMatrix)[i][i] = 1; }
      int blocOffset{0};
      for( const auto& parSet : getModelPropagator().getParametersManager().getParameterSetsList() ){
        if( not parSet.isEnabled() ) continue;

        auto* parList = &parSet.getParameterList(); // we want the original names
        for( auto& par : *parList ){ parameterLabels[blocOffset + par.getParameterIndex()] = par.getFullTitle(); }

        parList = &parSet.getEffectiveParameterList();
        if( parSet.isEnableEigenDecomp() ){
          int iParIdx{0};
          for( auto& iPar : *parList ){
            int jParIdx{0};
            for( auto& jPar : *parList ){
              (*globalPassageMatrix)[blocOffset + iPar.getParameterIndex()][blocOffset + jPar.getParameterIndex()] =
                (*parSet.getEigenVectors())[iParIdx][jParIdx];
              jParIdx++;
            }
            iParIdx++;
          }
        }

        blocOffset += int(parList->size());
      }

      // Reconstruct the global cov matrix (including eigen decomp parameters)
      auto unstrippedCovMatrix = std::make_unique<TMatrixD>(nGlobalPars, nGlobalPars);
      int iOffset{0};
      for( const auto& iParSet : getModelPropagator().getParametersManager().getParameterSetsList() ){
        if( not iParSet.isEnabled() ) continue;

        auto* iParList = &iParSet.getEffectiveParameterList();
        for( auto& iPar : *iParList ){
          int iMinimizerIndex = GenericToolbox::findElementIndex((Parameter*) &iPar, getMinimizerFitParameterPtr());

          int jOffset{0};
          for( const auto& jParSet : getModelPropagator().getParametersManager().getParameterSetsList() ){
            if( not jParSet.isEnabled() ) continue;

            auto* jParList = &jParSet.getEffectiveParameterList();
            for( auto& jPar : *jParList ){
              int jMinimizerIndex = GenericToolbox::findElementIndex((Parameter*) &jPar,
                                                                     getMinimizerFitParameterPtr());

              if( iMinimizerIndex != -1 and jMinimizerIndex != -1 ){
                // Use the fit-constrained value
                (*unstrippedCovMatrix)[iOffset + iPar.getParameterIndex()][jOffset + jPar.getParameterIndex()] =
                  postfitCovarianceMatrix[iMinimizerIndex][jMinimizerIndex];
              }
              else{
                // Inherit from the prior in eigen -> only diagonal are non 0
                if( &iParSet == &jParSet and iParSet.isEnableEigenDecomp() ){
                  if( iPar.getParameterIndex() == jPar.getParameterIndex() ){
                    (*unstrippedCovMatrix)[iOffset + iPar.getParameterIndex()][jOffset + jPar.getParameterIndex()] =
                      iPar.getStdDevValue()*iPar.getStdDevValue();
                  }
                }
              }
            }
            jOffset += int(jParList->size());
          }
        }
        iOffset += int(iParList->size());
      }

      // Get the invert passage matrix
      auto globalPassageMatrixInv = std::make_unique<TMatrixD>(TMatrixD::kTransposed, *globalPassageMatrix);

      auto originalStrippedCovMatrix = std::make_unique<TMatrixD>(unstrippedCovMatrix->GetNrows(), unstrippedCovMatrix->GetNcols());
      (*originalStrippedCovMatrix) =  (*globalPassageMatrix);
      (*originalStrippedCovMatrix) *= (*unstrippedCovMatrix);
      (*originalStrippedCovMatrix) *= (*globalPassageMatrixInv);

      int nParNonFixed{0};
      for( int i = 0 ; i < originalStrippedCovMatrix->GetNrows() ; i++ ){
        if( (*originalStrippedCovMatrix)[i][i] != 0 ) nParNonFixed++;
      }
      std::vector<std::string> parameterNonFixedLabels(nParNonFixed);
      auto originalCovMatrix = std::make_unique<TMatrixD>(nParNonFixed, nParNonFixed);
      int iStrip{0};
      for( int i = 0 ; i < originalStrippedCovMatrix->GetNrows() ; i++ ){
        if( (*originalStrippedCovMatrix)[i][i] == 0 ) continue;

        parameterNonFixedLabels[iStrip] = parameterLabels[i];

        int jStrip{0};
        for( int j = 0 ; j < originalStrippedCovMatrix->GetNrows() ; j++ ){
          if( (*originalStrippedCovMatrix)[j][j] == 0 ) continue;

          (*originalCovMatrix)[iStrip][jStrip] = (*originalStrippedCovMatrix)[i][j];
          jStrip++;
        }
        iStrip++;
      }

      auto postfitCovarianceOriginalTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(originalCovMatrix.get()));
      postfitCovarianceOriginalTH2D->SetDirectory(nullptr);
      applyBinLabelsOrig(postfitCovarianceOriginalTH2D.get(), parameterNonFixedLabels);
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postfitCovarianceOriginalTH2D.get(), "postfitCovarianceOriginal");

      auto postfitCorrelationOriginal = std::unique_ptr<TMatrixD>(GenericToolbox::convertToCorrelationMatrix(originalCovMatrix.get()));
      auto postfitCorrelationOriginalTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(postfitCorrelationOriginal.get()));
      postfitCorrelationOriginalTH2D->SetDirectory(nullptr);
      applyBinLabelsOrig(postfitCorrelationOriginalTH2D.get(), parameterNonFixedLabels);
      postfitCorrelationOriginalTH2D->GetZaxis()->SetRangeUser(-1,1);
      GenericToolbox::writeInTFileWithObjTypeExt(outDir_, postfitCorrelationOriginalTH2D.get(), "postfitCorrelationOriginal");
    }

  };

  if( useNormalizedFitSpace() ){
    LogInfo << "Writing normalized decomposition of the output matrix..." << std::endl;
    if( not GundamGlobals::isLightOutputMode() ) {
      decomposeCovarianceMatrixFct(GenericToolbox::mkdirTFile(matricesDir, "normalizedFitSpace"));
    }

    // Rescale the post-fit values:
    for(int iRow = 0 ; iRow < postfitCovarianceMatrix.GetNrows() ; iRow++ ){
      for(int iCol = 0 ; iCol < postfitCovarianceMatrix.GetNcols() ; iCol++ ){
        postfitCovarianceMatrix[iRow][iCol] *= ParameterSet::toRealParRange(1., *getMinimizerFitParameterPtr()[iRow])
                                             * ParameterSet::toRealParRange(1., *getMinimizerFitParameterPtr()[iCol]);
      }
    }

  }

  LogInfo << "Writing decomposition of the output matrix..." << std::endl;
  decomposeCovarianceMatrixFct(matricesDir);

  LogInfo << "Fitter covariance matrix is " << postfitCovarianceMatrix.GetNrows() << "x" << postfitCovarianceMatrix.GetNcols() << std::endl;
  auto* errorDir = GenericToolbox::mkdirTFile(saveDir_, "errors");

  auto savePostFitObjFct =
      [&](const ParameterSet& parSet_, const std::vector<Parameter>& parList_, TMatrixD* covMatrix_, TDirectory* saveSubdir_){
        auto* matrixDir = GenericToolbox::mkdirTFile(saveSubdir_, "matrices");
        auto covMatrixTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(covMatrix_, Form("Covariance_%s", parSet_.getName().c_str())));
        covMatrixTH2D->SetDirectory(nullptr);
        auto corMatrix = std::unique_ptr<TMatrixD>(GenericToolbox::convertToCorrelationMatrix(covMatrix_));
        auto corMatrixTH2D = std::unique_ptr<TH2D>(GenericToolbox::convertTMatrixDtoTH2D(corMatrix.get(), Form("Correlation_%s", parSet_.getName().c_str())));
        corMatrixTH2D->SetDirectory(nullptr);

        size_t maxLabelLength{0};
        for( const auto& par : parList_ ){
          maxLabelLength = std::max(maxLabelLength, par.getTitle().size());
          covMatrixTH2D->GetXaxis()->SetBinLabel(1+par.getParameterIndex(), par.getTitle().c_str());
          covMatrixTH2D->GetYaxis()->SetBinLabel(1+par.getParameterIndex(), par.getTitle().c_str());
          corMatrixTH2D->GetXaxis()->SetBinLabel(1+par.getParameterIndex(), par.getTitle().c_str());
          corMatrixTH2D->GetYaxis()->SetBinLabel(1+par.getParameterIndex(), par.getTitle().c_str());
        }

        auto corMatrixCanvas = std::make_unique<TCanvas>("host", "host", 1024, 1024);
        corMatrixCanvas->cd();
        corMatrixTH2D->GetXaxis()->SetLabelSize(0.025);
        corMatrixTH2D->GetXaxis()->LabelsOption("v");
        corMatrixTH2D->GetXaxis()->SetTitle("");
        corMatrixTH2D->GetYaxis()->SetLabelSize(0.025);
        corMatrixTH2D->GetYaxis()->SetTitle("");
        corMatrixTH2D->GetZaxis()->SetRangeUser(-1,1);
        corMatrixTH2D->GetZaxis()->SetTitle("Correlation");
        corMatrixTH2D->GetZaxis()->SetTitleOffset(1.1);
        corMatrixTH2D->SetTitle(Form("Post-fit correlation matrix for %s", parSet_.getName().c_str()));
        corMatrixTH2D->Draw("COLZ");

        GenericToolbox::fixTH2display(corMatrixTH2D.get());
        auto* pal = (TPaletteAxis*) corMatrixTH2D->GetListOfFunctions()->FindObject("palette");
        // TPaletteAxis* pal = (TPaletteAxis*) histogram_->GetListOfFunctions()->At(0);
        if(pal != nullptr){
          pal->SetY1NDC(0.15);
          pal->SetTitleOffset(2);
          pal->Draw();
        }
        gPad->SetLeftMargin(float(0.1*(1. + double(maxLabelLength)/20.)));
        gPad->SetBottomMargin(float(0.1*(1. + double(maxLabelLength)/15.)));

        corMatrixTH2D->Draw("COLZ");

        GenericToolbox::writeInTFileWithObjTypeExt(matrixDir, covMatrix_, "Covariance");
        GenericToolbox::writeInTFileWithObjTypeExt(matrixDir, covMatrixTH2D.get(), "Covariance");
        GenericToolbox::writeInTFileWithObjTypeExt(matrixDir, corMatrix.get(), "Correlation");
        GenericToolbox::writeInTFileWithObjTypeExt(matrixDir, corMatrixTH2D.get(), "Correlation");

        GenericToolbox::cleanupForDisplay(corMatrixCanvas.get());
        RootUtils::writeCanvas(matrixDir, corMatrixCanvas.get(), "Correlation");

        // Table printout
        GenericToolbox::TablePrinter t;

        t << "Parameter" << GenericToolbox::TablePrinter::NextColumn;
        t << "Prior Value" << GenericToolbox::TablePrinter::NextColumn;
        t << "Fit Value" << GenericToolbox::TablePrinter::NextColumn;
        t << "Diff Value" << GenericToolbox::TablePrinter::NextColumn;
        t << "Prior Err" << GenericToolbox::TablePrinter::NextColumn;
        t << "Fit Err" << GenericToolbox::TablePrinter::NextColumn;
        t << "Prior Fraction" << GenericToolbox::TablePrinter::NextLine;

        for( const auto& par : parList_ ){
          if( par.isEnabled() and not par.isPenaltyDisabled() ){
            double priorFraction = std::sqrt((*covMatrix_)[par.getParameterIndex()][par.getParameterIndex()]) / par.getStdDevValue();
            std::stringstream ss;
#ifndef NOCOLOR
            std::string red(GenericToolbox::ColorCodes::redBackground);
            std::string ylw(GenericToolbox::ColorCodes::yellowBackground);
            std::string blu(GenericToolbox::ColorCodes::blueLightText);
            std::string rst(GenericToolbox::ColorCodes::resetColor);
#else
            std::string red;
            std::string ylw;
            std::string blu;
            std::string rst;
#endif

            if( priorFraction < 1E-2 ){ t.setColorBuffer(ylw); }
            if( priorFraction > 1 ){ t.setColorBuffer(red); }
            if( par.isFree() ){ t.setColorBuffer(blu); }

            t << par.getFullTitle() << GenericToolbox::TablePrinter::NextColumn;
            t << par.getPriorValue() << GenericToolbox::TablePrinter::NextColumn;
            t << par.getParameterValue() << GenericToolbox::TablePrinter::NextColumn;
            t << par.getParameterValue() - par.getPriorValue() << GenericToolbox::TablePrinter::NextColumn;
            t << par.getStdDevValue() << GenericToolbox::TablePrinter::NextColumn;
            t << std::sqrt((*covMatrix_)[par.getParameterIndex()][par.getParameterIndex()]) << GenericToolbox::TablePrinter::NextColumn;

            std::string colorStr;
            if( par.isFree() ){ t << "Unconstrained"; }
            else{ t << priorFraction*100 << R"( %)"; }

            t << GenericToolbox::TablePrinter::NextLine;
            t.setColorBuffer(rst);
          }
        }
        t.printTable();

        // Parameters plots
        auto makePrePostFitCompPlot = [&](TDirectory* saveDir_, bool isNorm_){
          size_t longestTitleSize{0};

          auto postFitErrorHist   = std::make_unique<TH1D>("postFitErrors", "Post-fit Errors", parSet_.getNbParameters(), 0, parSet_.getNbParameters());
          auto preFitErrorHist    = std::make_unique<TH1D>("preFitErrors", "Pre-fit Errors", parSet_.getNbParameters(), 0, parSet_.getNbParameters());
          auto toyParametersLine  = std::make_unique<TH1D>("toyParametersLine", "toyParametersLine", parSet_.getNbParameters(), 0, parSet_.getNbParameters());

          std::vector<TBox> freeParBoxes;
          std::vector<TBox> fixedParBoxes;

          auto legend = std::make_unique<TLegend>(0.6, 0.79, 0.89, 0.89);
          legend->AddEntry(preFitErrorHist.get(),"Pre-fit values","fl");
          legend->AddEntry(postFitErrorHist.get(),"Post-fit values","ep");

          for( const auto& par : parList_ ){

            longestTitleSize = std::max(longestTitleSize, par.getTitle().size());

            postFitErrorHist->GetXaxis()->SetBinLabel(1 + par.getParameterIndex(), par.getTitle().c_str());
            preFitErrorHist->GetXaxis()->SetBinLabel(1 + par.getParameterIndex(), par.getTitle().c_str());

            if(not isNorm_){
              if (par.isEnabled()) {
                postFitErrorHist->SetBinContent( 1 + par.getParameterIndex(),
                                                 par.getParameterValue());
                postFitErrorHist->SetBinError(
                  1 + par.getParameterIndex(),
                  std::sqrt((*covMatrix_)
                              [par.getParameterIndex()]
                              [par.getParameterIndex()]));
              }
              preFitErrorHist->SetBinContent( 1 + par.getParameterIndex(), par.getPriorValue() );
              if( par.isEnabled() and not par.isPenaltyDisabled() and not par.isFree() ){
                preFitErrorHist->SetBinError( 1 + par.getParameterIndex(), par.getStdDevValue() );
              }
            }
            else{
              if (par.isEnabled()) {
                postFitErrorHist->SetBinContent(
                  1 + par.getParameterIndex(),
                  ParameterSet::toNormalizedParValue(par.getParameterValue(),
                                                     par));
                postFitErrorHist->SetBinError(
                  1 + par.getParameterIndex(),
                  ParameterSet::toNormalizedParRange(
                    std::sqrt((*covMatrix_)
                                [par.getParameterIndex()]
                                [par.getParameterIndex()]), par));
              }

              preFitErrorHist->SetBinContent( 1 + par.getParameterIndex(), 0 );
              if( par.isEnabled() and not par.isPenaltyDisabled() and not par.isFree() ){
                preFitErrorHist->SetBinError( 1 + par.getParameterIndex(), 1 );
              }
            } // norm
          } // par

          if( getLikelihoodInterface().getDataType() == LikelihoodInterface::DataType::Toy ){
            bool draw{false};

            for( auto& par : parList_ ){
              double val{par.getThrowValue()};

              if( not std::isnan(val) ){ draw = true; }
              else{ val = par.getPriorValue(); }

              if( isNorm_ ){ val = ParameterSet::toNormalizedParValue(val, par);}
              toyParametersLine->SetBinContent(1+par.getParameterIndex(), val);
            }

            // don't draw the throw line if none is valid
            if( not draw ){ toyParametersLine = nullptr;}
          }

          auto yBounds = GenericToolbox::getYBounds({preFitErrorHist.get(), postFitErrorHist.get(), toyParametersLine.get()});

          for( const auto& par : parList_ ){
            TBox b(preFitErrorHist->GetBinLowEdge(1+par.getParameterIndex()), yBounds.min,
                   preFitErrorHist->GetBinLowEdge(1+par.getParameterIndex()+1), yBounds.max);
            b.SetFillStyle(3001);

            if( par.isFree() ){
              b.SetFillColor(kGreen-10);
              freeParBoxes.emplace_back(b);
            }
            else if( par.isPenaltyDisabled() or not par.isEnabled() ){
              b.SetFillColor(kGray);
              fixedParBoxes.emplace_back(b);
            }
          }

          if(parSet_.getPriorCorrelationMatrix() != nullptr ){
            gStyle->GetCanvasPreferGL() ? preFitErrorHist->SetFillColorAlpha(kRed-9, 0.7) : preFitErrorHist->SetFillColor(kRed-9);
          }

          preFitErrorHist->SetMarkerStyle(kFullDotLarge);
          preFitErrorHist->SetMarkerColor(kRed-3);
          preFitErrorHist->SetLineColor(kRed-3); // for legend

          if( not isNorm_ ){
            preFitErrorHist->GetYaxis()->SetTitle("Parameter values (a.u.)");
          }
          else{
            preFitErrorHist->GetYaxis()->SetTitle("Parameter values (normalized to the prior)");
          }
          preFitErrorHist->GetXaxis()->SetLabelSize(0.03);
          preFitErrorHist->GetXaxis()->LabelsOption("v");

          preFitErrorHist->SetTitle(Form("Pre-fit Errors of %s", parSet_.getName().c_str()));
          preFitErrorHist->SetMarkerSize(0);
          preFitErrorHist->GetYaxis()->SetRangeUser(yBounds.min, yBounds.max);
          GenericToolbox::writeInTFileWithObjTypeExt(saveDir_, preFitErrorHist.get());

          postFitErrorHist->SetLineColor(9);
          postFitErrorHist->SetLineWidth(2);
          postFitErrorHist->SetMarkerColor(9);
          postFitErrorHist->SetMarkerStyle(kFullDotLarge);
          postFitErrorHist->SetTitle(Form("Post-fit Errors of %s", parSet_.getName().c_str()));
          GenericToolbox::writeInTFileWithObjTypeExt(saveDir_, postFitErrorHist.get());

          auto errorsCanvas = std::make_unique<TCanvas>(
              Form("Fit Constraints for %s", parSet_.getName().c_str()),
              Form("Fit Constraints for %s", parSet_.getName().c_str()),
              800, 600);
          errorsCanvas->cd();

          preFitErrorHist->Draw("E2");

          for( auto& box : freeParBoxes ) box.Draw();
          for( auto& box : fixedParBoxes ) box.Draw();
          preFitErrorHist->Draw("E2 SAME");

          TH1D preFitErrorHistLine = TH1D("preFitErrorHistLine", "preFitErrorHistLine",
                                          preFitErrorHist->GetNbinsX(),
                                          preFitErrorHist->GetXaxis()->GetXmin(),
                                          preFitErrorHist->GetXaxis()->GetXmax()
          );
          GenericToolbox::transformBinContent(&preFitErrorHistLine, [&](TH1D* h_, int b_){
            h_->SetBinContent(b_, preFitErrorHist->GetBinContent(b_));
          });


          preFitErrorHistLine.SetLineColor(kRed-3);
          preFitErrorHistLine.Draw("SAME");

          if( toyParametersLine != nullptr ){
            legend->SetY1(legend->GetY1() - (legend->GetY2() - legend->GetY1())/2.);
            legend->AddEntry(toyParametersLine.get(),"Toy throws from asimov data set","l");
            toyParametersLine->SetLineColor(kGray+2);
            toyParametersLine->Draw("SAME");
          }

          errorsCanvas->Update(); // otherwise does not display...
          postFitErrorHist->Draw("E1 X0 SAME");

          legend->Draw();

          gPad->SetGridx();
          gPad->SetGridy();
          gPad->SetBottomMargin(float(0.1*(1. + double(longestTitleSize)/12.)));

          if( not isNorm_ ){ preFitErrorHist->SetTitle(Form("Pre-fit/Post-fit comparison for %s", parSet_.getName().c_str())); }
          else             { preFitErrorHist->SetTitle(Form("Pre-fit/Post-fit comparison for %s (normalized)", parSet_.getName().c_str())); }
          GenericToolbox::cleanupForDisplay(errorsCanvas.get());
          RootUtils::writeCanvas(saveDir_, errorsCanvas.get(), "fitConstraints");

        }; // makePrePostFitCompPlot

        makePrePostFitCompPlot(GenericToolbox::mkdirTFile(saveSubdir_, "values"), false);
        if( not GundamGlobals::isLightOutputMode() ) {
          makePrePostFitCompPlot(GenericToolbox::mkdirTFile(saveSubdir_, "valuesNorm"), true);
        }

      }; // savePostFitObjFct

  LogInfo << "Extracting post-fit errors..." << std::endl;
  for( const auto& parSet : getModelPropagator().getParametersManager().getParameterSetsList() ){
    if( not parSet.isEnabled() ){ continue; }

    LogInfo << "Extracting post-fit errors of parameter set: " << parSet.getName() << std::endl;
    auto* parSetDir = GenericToolbox::mkdirTFile(errorDir, parSet.getName());

    auto* parList = &parSet.getEffectiveParameterList();
    // dimension should be the right one -> parList includes the fixed one
    auto covMatrix = std::make_unique<TMatrixD>(int(parList->size()), int(parList->size()));
    for( auto& iPar : *parList ){
      int iMinimizerIndex = GenericToolbox::findElementIndex((Parameter*) &iPar, getMinimizerFitParameterPtr());
      if( iMinimizerIndex == -1 ) continue;
      for( auto& jPar : *parList ){
        int jMinimizerIndex = GenericToolbox::findElementIndex((Parameter*) &jPar, getMinimizerFitParameterPtr());
        if( jMinimizerIndex == -1 ) continue;
        (*covMatrix)[iPar.getParameterIndex()][jPar.getParameterIndex()] = postfitCovarianceMatrix[iMinimizerIndex][jMinimizerIndex];
      }
    }

    TDirectory* saveDir;
    if( parSet.isEnableEigenDecomp() ){
      saveDir = GenericToolbox::mkdirTFile(parSetDir, "eigen");
      savePostFitObjFct(parSet, *parList, covMatrix.get(), saveDir);

      // need to restore the non-fitted values before the base swap
      for( auto& eigenPar : *parList ){
        if( eigenPar.isEnabled() and not eigenPar.isPenaltyDisabled() ) continue;
        (*covMatrix)[eigenPar.getParameterIndex()][eigenPar.getParameterIndex()] = eigenPar.getStdDevValue() * eigenPar.getStdDevValue();
      }

      // The actual base conversion is here
      auto originalStrippedCovMatrix = std::make_unique<TMatrixD>(covMatrix->GetNrows(), covMatrix->GetNcols());
      (*originalStrippedCovMatrix) =  (*parSet.getEigenVectors());
      (*originalStrippedCovMatrix) *= (*covMatrix);
      (*originalStrippedCovMatrix) *= (*parSet.getInvertedEigenVectors());

      // force real parameters
      parList = &parSet.getParameterList();

      // restore the original size of the matrix
      covMatrix = std::make_unique<TMatrixD>(int(parList->size()), int(parList->size()));
      for( int iPar = 0; iPar < parSet.getNbCorrelatedParameters() ; ++iPar ){
        for( int jPar = 0; jPar < parSet.getNbCorrelatedParameters() ; ++jPar ) {
          (*covMatrix)
            [parSet.getCorrelatedParameterList()[iPar]->getParameterIndex()]
            [parSet.getCorrelatedParameterList()[jPar]->getParameterIndex()]
            = (*originalStrippedCovMatrix)[iPar][jPar];
        }
      }

    }

    savePostFitObjFct(parSet, *parList, covMatrix.get(), parSetDir);

  } // parSet
}
std::string RootMinimizer::getBestFitParametersAtLimits() const{
  std::ostringstream summary;
  summary << std::setprecision(std::numeric_limits<double>::max_digits10);
  for( std::size_t iPar = 0; iPar < postfitCache.bestfitPoint.size(); ++iPar ){
    if( _rootMinimizer_->IsFixedVariable(iPar) ){ continue; }
    const auto& par = *getMinimizerFitParameterPtr()[iPar];
    const auto& limits = par.getParameterLimits();
    const double fitValue = postfitCache.bestfitPoint[iPar];
    if( limits.isUnbounded() or not std::isfinite(fitValue) ){ continue; }

    // Compare in the coordinates used by ROOT to avoid rounding from denormalization.
    auto fitLimits = limits;
    double fitStep = par.getStepSize();
    if( useNormalizedFitSpace() ){
      fitLimits.min = ParameterSet::toNormalizedParValue(limits.min, par);
      fitLimits.max = ParameterSet::toNormalizedParValue(limits.max, par);
      fitStep = ParameterSet::toNormalizedParRange(fitStep, par);
    }
    // Minuit's internal transformation can return a point slightly inside a bound.
    const double scale = std::isfinite(fitLimits.min) and std::isfinite(fitLimits.max)
        ? fitLimits.max - fitLimits.min : std::abs(fitStep);
    const double tolerance = 1.e-6 * scale;
    const auto atLimit = [&](double limit_){
      return std::isfinite(limit_) and
          (fitValue == limit_ or std::abs(fitValue - limit_) <= tolerance);
    };
    if( atLimit(fitLimits.min) or atLimit(fitLimits.max) ){
      const double value = useNormalizedFitSpace() ? ParameterSet::toRealParValue(fitValue, par) : fitValue;
      summary << "\n  " << par.getFullTitle() << " (value " << value << ", limits " << limits << ")";
    }
  }
  return summary.str();
}

void RootMinimizer::updateCacheToBestfitPoint(){
  LogThrowIf(postfitCache.bestfitPoint.empty(), "Best-fit point cache is empty.");

  LogInfo << "Updating propagator cache to the best fit point..." << std::endl;
  this->evalFit(postfitCache.bestfitPoint.data());
}
void RootMinimizer::updateBestfitPointCache(){
  LogThrowIf(_rootMinimizer_ == nullptr, "Invalid root minimizer");
  LogThrowIf(_rootMinimizer_->X() == nullptr, "No best fit point provided by the minimizer.");

  LogInfo << "Updating best-fit point cache..." << std::endl;
  postfitCache.status = _rootMinimizer_->Status();
  postfitCache.covarianceStatus = _rootMinimizer_->CovMatrixStatus();
  postfitCache.nFree = int(_rootMinimizer_->NFree());
  postfitCache.nIterations = int(_rootMinimizer_->NIterations());
  postfitCache.edm = _rootMinimizer_->Edm();
  postfitCache.minValue = _rootMinimizer_->MinValue();
  postfitCache.bestfitPoint.resize(_rootMinimizer_->NDim());
  postfitCache.variableNames.resize(_rootMinimizer_->NDim());
  for( int iFitPar = 0 ; iFitPar < _rootMinimizer_->NDim() ; iFitPar++ ){
    postfitCache.bestfitPoint[iFitPar] = _rootMinimizer_->X()[iFitPar];
    postfitCache.variableNames[iFitPar] = _rootMinimizer_->VariableName(iFitPar);
  }
}
void RootMinimizer::updateBestfitCovCache(){
  LogThrowIf(_rootMinimizer_ == nullptr, "Invalid root minimizer");

  LogInfo << "Updating best-fit covariance cache..." << std::endl;
  LogThrowIf(postfitCache.variableNames.empty(), "Best-fit variable name cache is empty.");
  postfitCache.throwParIndexList.clear();
  postfitCache.choleskyCovariance.reset();
  postfitCache.covariance = std::make_unique<TMatrixDSym>(int(_rootMinimizer_->NDim()));
  LogThrowIf(
      not _rootMinimizer_->GetCovMatrix(postfitCache.covariance->GetMatrixArray()),
      "Could not retrieve the post-fit covariance matrix from the minimizer."
  );
  postfitCache.covarianceStatus = _rootMinimizer_->CovMatrixStatus();
  LogThrowIf(int(postfitCache.variableNames.size()) != postfitCache.covariance->GetNrows(),
             "Best-fit variable name cache dimension (" << postfitCache.variableNames.size()
             << ") does not match covariance cache dimension (" << postfitCache.covariance->GetNrows() << ").");

  postfitCache.throwParIndexList.reserve(postfitCache.covariance->GetNrows());
  for( int iFitPar = 0 ; iFitPar < postfitCache.covariance->GetNrows() ; iFitPar++ ){
    double variance = (*postfitCache.covariance)[iFitPar][iFitPar];
    LogThrowIf(
        std::isnan(variance),
        "Invalid NaN variance in post-fit covariance matrix for " << postfitCache.variableNames[iFitPar]
    );
    if( variance <= 0 ){ continue; }
    postfitCache.throwParIndexList.emplace_back(iFitPar);
  }
  LogThrowIf(postfitCache.throwParIndexList.empty(), "No parameter with positive post-fit variance found.");

  TMatrixDSym strippedCovarianceMatrix(int(postfitCache.throwParIndexList.size()));
  for( int iThrowPar = 0 ; iThrowPar < strippedCovarianceMatrix.GetNrows() ; iThrowPar++ ){
    int iFitPar = postfitCache.throwParIndexList[iThrowPar];
    for( int jThrowPar = 0 ; jThrowPar < strippedCovarianceMatrix.GetNcols() ; jThrowPar++ ){
      int jFitPar = postfitCache.throwParIndexList[jThrowPar];
      strippedCovarianceMatrix[iThrowPar][jThrowPar] = (*postfitCache.covariance)[iFitPar][jFitPar];
    }
  }

  postfitCache.choleskyCovariance = std::unique_ptr<TMatrixD>(GenericToolbox::getCholeskyMatrix(&strippedCovarianceMatrix));
  LogThrowIf(
      postfitCache.choleskyCovariance == nullptr,
      "Could not decompose the post-fit covariance matrix. Covariance matrix status code: "
      << postfitCache.covarianceStatus
  );
}
void RootMinimizer::saveGradientSteps(TDirectory* saveDir){

  if( GundamGlobals::isLightOutputMode() ){
    LogWarning << "Skipping saveGradientSteps as light output mode is fired." << std::endl;
    return;
  }

  LogInfo << "Saving " << gradientDescentMonitor.stepPointList.size() << " gradient steps..." << std::endl;

  int nPointsPerStep{8};
  int maxNbPoints{1000}; // don't spend too much time eval the steps
  nPointsPerStep = std::min(nPointsPerStep, maxNbPoints/int(gradientDescentMonitor.stepPointList.size()));
  if( nPointsPerStep <= 1 ){ nPointsPerStep = 2; }

  const auto progressPrefix = LogInfo.getPrefixString();
  Logger::ScopedMute muteLogger;

  // Restore parameter values before the mute guard restores the logging state.
  auto currentParState = getModelPropagator().getParametersManager().exportParameterInjectorConfig();
  GenericToolbox::ScopedGuard g{
      [](){},
      [&](){ getModelPropagator().getParametersManager().injectParameterValues(currentParState); }
  };

  // load starting point
  auto lastParStep{getOwner().getPreFitParState()};

  std::vector<ParameterScanner::GraphEntry> globalGraphList;
  for(size_t iGradStep = 0 ; iGradStep < gradientDescentMonitor.stepPointList.size() ; iGradStep++ ){
    GenericToolbox::displayProgressBar(iGradStep, gradientDescentMonitor.stepPointList.size(), progressPrefix + "Saving gradient steps...");

    getModelPropagator().getParametersManager().injectParameterValues(gradientDescentMonitor.stepPointList[iGradStep].parState );

    getOwner().evaluateLikelihood();

    if( not GundamGlobals::isLightOutputMode() and gradientDescentMonitor.writeGradientSteps ) {
      auto outDir = GenericToolbox::mkdirTFile(saveDir, Form("fit/gradient/steps/step_%i", int(iGradStep)));
      GenericToolbox::writeInTFileWithObjTypeExt(outDir, TNamed("parState", GenericToolbox::Json::toReadableString(gradientDescentMonitor.stepPointList[iGradStep].parState).c_str()));
      GenericToolbox::writeInTFileWithObjTypeExt(outDir, TNamed("llhState", getLikelihoodInterface().getSummary().c_str()));
    }

    // line scan from previous point
    getParameterScanner().scanSegment( nullptr, gradientDescentMonitor.stepPointList[iGradStep].parState, lastParStep, nPointsPerStep );
    lastParStep = gradientDescentMonitor.stepPointList[iGradStep].parState;

    if( globalGraphList.empty() ){
      // copy
      globalGraphList = getParameterScanner().getGraphEntriesBuf();
    }
    else{
      // current
      auto& grEntries = getParameterScanner().getGraphEntriesBuf();

      for( size_t iEntry = 0 ; iEntry < globalGraphList.size() ; iEntry++ ){
        for(int iPt = 0 ; iPt < grEntries[iEntry].graph.GetN() ; iPt++ ){
          globalGraphList[iEntry].graph.AddPoint( grEntries[iEntry].graph.GetX()[iPt], grEntries[iEntry].graph.GetY()[iPt] );
        }
      }

    }
  }

  if( not globalGraphList.empty() ){
    for( auto& gEntry : globalGraphList ){
      gEntry.scanDataPtr->title = "Minimizer path to minimum";
      if( gradientDescentMonitor.writeDescentPaths ) {
        ParameterScanner::writeGraphEntry(gEntry, GenericToolbox::mkdirTFile(saveDir, "fit/gradient/global") );
      }
    }

    if( gradientDescentMonitor.writeDescentPathsRelative ) {
      auto* outDir = GenericToolbox::mkdirTFile(saveDir, "fit/gradient/globalRelative");
      for( auto& gEntry : globalGraphList ){
        if( gEntry.graph.GetN() == 0 ){ continue; }

        double minY{gEntry.graph.GetY()[gEntry.graph.GetN()-1]};
        double maxY{gEntry.graph.GetY()[0]};
        double delta{1E-6*std::abs( maxY - minY )};
        // allow log scale
        minY += delta;

        for( int iPt = 0 ; iPt < gEntry.graph.GetN() ; iPt++ ){
          gEntry.graph.GetY()[iPt] -= minY;
        }
        gEntry.scanDataPtr->title = "Minimizer path to minimum (difference)";
        ParameterScanner::writeGraphEntry(gEntry, outDir);
      }
    }

  }

}

// Local Variables:
// mode:c++
// c-basic-offset:2
// End:
