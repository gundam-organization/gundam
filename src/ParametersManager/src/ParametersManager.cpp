//
// Created by Adrien Blanchet on 13/10/2023.
//

#include "ParametersManager.h"
#include "ConfigUtils.h"
#include "GundamGlobals.h"

#include "GenericToolbox.Utils.h"

#include "Logger.h"

#include <cmath>
#include <sstream>
#include <utility>


// logger
void ParametersManager::muteLogger(){ Logger::setIsMuted( true ); }
void ParametersManager::unmuteLogger(){ Logger::setIsMuted( false ); }

// config
void ParametersManager::configureImpl(){

  _config_.clearFields();
  _config_.defineFields({
    {"throwToyParametersWithGlobalCov"},
    {"reThrowParSetIfOutOfBounds",{"reThrowParSetIfOutOfPhysical"}},
    {"parameterSetList"},
    {"dialSetDefinitions"},
  });
  _config_.checkConfiguration();

  _config_.fillValue(_throwToyParametersWithGlobalCov_, "throwToyParametersWithGlobalCov");
  _config_.fillValue(_reThrowParSetIfOutOfPhysical_, "reThrowParSetIfOutOfBounds");
  _config_.fillValue(_parameterSetListConfig_, "parameterSetList");
  _dialSetDefinitions_ = _config_.fetchValue("dialSetDefinitions", ConfigReader());

  LogDebugIf(GundamGlobals::isDebug()) << _parameterSetListConfig_.getConfig().size() << " parameter sets are defined." << std::endl;

  _parameterSetList_.clear(); // make sure there nothing in case readConfig is called more than once
  _parameterSetList_.reserve( _parameterSetListConfig_.getConfig().size() );
  for( const auto& parameterSetConfig : _parameterSetListConfig_.loop() ){
    _parameterSetList_.emplace_back();
    _parameterSetList_.back().configure( parameterSetConfig );

    // clear the parameter sets that have been disabled
    if( not _parameterSetList_.back().isEnabled() ){
      LogDebugIf(GundamGlobals::isDebug()) << "Removing disabled parSet: " << _parameterSetList_.back().getName() << std::endl;
      _parameterSetList_.pop_back();
    }
  }
}
void ParametersManager::initializeImpl(){

  _config_.printUnusedKeys();

  int nEnabledPars = 0;
  for( auto& parSet : _parameterSetList_ ){
    parSet.initialize();

    int nPars{0};
    for( auto& par : parSet.getParameterList() ){
      if( par.isEnabled() and not par.isPenaltyDisabled() ){ nPars++; }
    }

    nEnabledPars += nPars;
    LogInfo << nPars << " enabled parameters in " << parSet.getName() << std::endl;
  }
  LogInfo << "Total number of parameters: " << nEnabledPars << std::endl;

  if (nEnabledPars < 1) {
    LogError << "CONFIG ERROR: No parameters have been defined" << std::endl;
  }

  LogInfo << "Building global covariance matrix (" << nEnabledPars << "x" << nEnabledPars << ")" << std::endl;
  _globalCovarianceMatrix_ = std::make_shared<TMatrixD>(nEnabledPars, nEnabledPars );
  int parSetOffset = 0;
  for( auto& parSet : _parameterSetList_ ){
    auto covariance = parSet.generatePriorCovarianceMatrix();
    int iCorrelated{0};
    int iGlobal{parSetOffset};
    for( auto& par : parSet.getParameterList() ){
      if( not par.isEnabled() or par.isPenaltyDisabled() ){ continue; }
      _globalCovParList_.emplace_back(&par);
      // Free parameters have no prior variance when their std-dev is unset.
      (*_globalCovarianceMatrix_)[iGlobal][iGlobal] =
        std::isnan(par.getStdDevValue()) ? 0 : par.getStdDevValue()*par.getStdDevValue();
      if( not par.isFree() ){
        int jCorrelated{0};
        int jGlobal{parSetOffset};
        for( const auto& otherPar : parSet.getParameterList() ){
          if( not otherPar.isEnabled() or otherPar.isPenaltyDisabled() ){ continue; }
          if( not otherPar.isFree() ){
            (*_globalCovarianceMatrix_)[iGlobal][jGlobal] = (*covariance)[iCorrelated][jCorrelated++];
          }
          ++jGlobal;
        }
        ++iCorrelated;
      }
      ++iGlobal;
    }
    parSetOffset = iGlobal;
  }

}

// const core
std::string ParametersManager::getParametersSummary(bool showEigen_ ) const{
  std::stringstream ss;
  for( auto &parSet: getParameterSetsList() ){
    if( not parSet.isEnabled() ){ continue; }
    if( not ss.str().empty() ) ss << std::endl;
    ss << parSet.getName();
    for( auto &par: parSet.getParameterList() ){
      if( not par.isEnabled() ){ continue; }
      ss << std::endl << "  " << par.getTitle() << ": " << par.getParameterValue();
    }
  }
  return ss.str();
}
JsonType ParametersManager::exportParameterInjectorConfig() const{
  JsonType out;

  std::vector<JsonType> parSetConfig;
  parSetConfig.reserve( _parameterSetList_.size() );
  for( auto& parSet : _parameterSetList_ ){
    if( not parSet.isEnabled() ){ continue; }
    parSetConfig.emplace_back( parSet.exportInjectorConfig() );
  }

  out["parameterSetList"] = parSetConfig;

  out = GenericToolbox::Json::readConfigJsonStr(
      // conversion: json -> str -> json obj (some broken JSON version)
      GenericToolbox::Json::toReadableString(
          out
      )
  );

  return out;
}
const ParameterSet* ParametersManager::getFitParameterSetPtr(const std::string& name_) const{
  for( auto& parSet : _parameterSetList_ ){
    if( parSet.getName() == name_ ) return &parSet;
  }
  std::vector<std::string> parSetNames{};
  parSetNames.reserve( _parameterSetList_.size() );
  for( auto& parSet : _parameterSetList_ ){ parSetNames.emplace_back(parSet.getName()); }
  LogThrow("Could not find fit parameter set named \"" << name_ << "\" among defined: " << GenericToolbox::toString(parSetNames));
  return nullptr;
}

// core
void ParametersManager::throwParameters(){

  if( _throwToyParametersWithGlobalCov_ ){
    LogInfo << "Throwing parameter using global covariance matrix..." << std::endl;
    this->throwParametersFromGlobalCovariance(false);
  }
  else{
    LogInfo << "Throwing parameter using parSet covariance matrices..." << std::endl;
    this->throwParametersFromParSetCovariance();
  }

}
void ParametersManager::throwParametersFromParSetCovariance(){
  LogInfo << "Throwing parameter using each parameter sets..." << std::endl;
  for( auto& parSet : _parameterSetList_ ){
    if( not parSet.isEnabled() ) continue;

    LogContinueIf( not parSet.isEnabledThrowToyParameters(), "Toy throw is disabled for " << parSet.getName() );

    if( parSet.getPriorCorrelationMatrix() != nullptr ){
      LogNotice << parSet.getName() << ": throwing correlated parameters..." << std::endl;
      LogScopeIndent;
      parSet.throwParameters(_reThrowParSetIfOutOfPhysical_);
    } // throw?
    else{
      LogWarning << "No correlation matrix defined for " << parSet.getName() << ". NOT THROWING. (dev: could throw only with sigmas?)" << std::endl;
    }
  } // parSet
}
void ParametersManager::setGlobalCovarianceMatrix(std::shared_ptr<TMatrixD> covariance_, std::vector<Parameter*> parameters_){
  LogThrowIf( covariance_ == nullptr or covariance_->GetNrows() != covariance_->GetNcols()
              or covariance_->GetNrows() != parameters_.size(),
              "Global covariance matrix dimensions must match its parameter list." );
  _globalCovarianceMatrix_ = std::move(covariance_);
  _globalCovParList_ = std::move(parameters_);
  _strippedParameterList_.clear();
  _strippedCovarianceMatrix_.reset();
  _choleskyMatrix_.reset();
}
void ParametersManager::initializeStrippedGlobalCov(){
  LogInfo << "Creating stripped global covariance matrix..." << std::endl;
  LogThrowIf( _globalCovarianceMatrix_ == nullptr, "Global covariance matrix not set." );
  LogThrowIf( _globalCovarianceMatrix_->GetNrows() != _globalCovParList_.size(),
    "Global covariance matrix dim = " << _globalCovarianceMatrix_->GetNrows()
    << " while _globalCovParList_ size: " << _globalCovParList_.size()
    );

  _strippedParameterList_.clear();
  for( int iGlobPar = 0 ; iGlobPar < _globalCovarianceMatrix_->GetNrows() ; iGlobPar++ ){
    if( _globalCovParList_[iGlobPar]->isPenaltyDisabled() ){ continue; }
    if( _globalCovParList_[iGlobPar]->isFree() and (*_globalCovarianceMatrix_)[iGlobPar][iGlobPar] == 0 ){ continue; }
    _strippedParameterList_.emplace_back( _globalCovParList_[iGlobPar] );
  }

  int nStripped{int(_strippedParameterList_.size())};
  _strippedCovarianceMatrix_ = std::make_shared<TMatrixD>(nStripped, nStripped);

  for( int iStrippedPar = 0 ; iStrippedPar < nStripped ; iStrippedPar++ ){
    int iGlobPar{GenericToolbox::findElementIndex(_strippedParameterList_[iStrippedPar], _globalCovParList_)};
    for( int jStrippedPar = 0 ; jStrippedPar < nStripped ; jStrippedPar++ ){
      int jGlobPar{GenericToolbox::findElementIndex(_strippedParameterList_[jStrippedPar], _globalCovParList_)};
      (*_strippedCovarianceMatrix_)[iStrippedPar][jStrippedPar] = (*_globalCovarianceMatrix_)[iGlobPar][jGlobPar];
    }
  }
}
void ParametersManager::throwParametersFromGlobalCovariance(bool quietVerbose_){

  if( _strippedCovarianceMatrix_ == nullptr ){
    initializeStrippedGlobalCov();
  }

  Logger::ScopedMute muteLogger{quietVerbose_};

  if( _choleskyMatrix_ == nullptr and not _strippedParameterList_.empty() ){
    LogInfo << "Generating global cholesky matrix" << std::endl;
    _choleskyMatrix_ = std::shared_ptr<TMatrixD>(
        GenericToolbox::getCholeskyMatrix(_strippedCovarianceMatrix_.get())
    );
    LogThrowIf( _choleskyMatrix_ == nullptr, "Could not decompose the covariance matrix for global toy throws." );
  }

  int throwNb{0};
  while( true ) {
    throwNb++;
    bool rethrow{false};
    auto throws = GenericToolbox::throwCorrelatedParameters(_choleskyMatrix_.get());
    for( size_t iPar = 0 ; iPar < _strippedParameterList_.size() ; iPar++ ){
      auto* parPtr = _strippedParameterList_[iPar];
      parPtr->setThrowValue(parPtr->getPriorValue() + throws[iPar]);
      if( not parPtr->getThrowLimits().isInBounds(parPtr->getThrowValue()) ){
        LogWarning << "Thrown value out of bounds -> " << parPtr->getThrowValue() << " not in: " << parPtr->getThrowLimits() << " for " << parPtr->getFullTitle() << std::endl;
        rethrow = true; break;
      }

      // ok, set the parameter
      parPtr->setParameterValue( parPtr->getThrowValue() );
      if( not _reThrowParSetIfOutOfPhysical_ ) continue;

      if( not parPtr->getPhysicalLimits().isInBounds( parPtr->getParameterValue() ) ) {
        rethrow = true;
        LogWarning << "Thrown value out of physical bounds -> " << parPtr->getParameterValue() << " -> "
                 << parPtr->getSummary() << std::endl;
        break;
      }
    }

    // Making sure eigen decomposed parameters get the conversion done
    for( auto& parSet : _parameterSetList_ ) {
      if (rethrow) break;  // short circuit if we are already rethrowing.
      if( not parSet.isEnabled() ) continue;
      if( not parSet.isEnableEigenDecomp() ) continue;
      parSet.propagateOriginalToEigen();
      // also check the bounds of real parameter space
      for( auto& par : parSet.getEigenParameterList() ){
        if( not par.isEnabled() ) continue;
        if( par.isValueWithinBounds() ) continue;
        // re-do the throwing
        rethrow = true;
        break;
      }
    }

    if( rethrow ) {
      LogThrowIf( throwNb > 100000, "Too many throw attempts")
      // wrap back to the while loop
      LogNotice << "Rethrowing after attempt #" << throwNb << std::endl;
      continue;
    }

    for( auto& parSet : _parameterSetList_ ){
      if( not parSet.isEnabled() ){ continue; }
      LogInfo << parSet.getName() << ":" << std::endl;
      for( auto& par : parSet.getParameterList() ){
        if( not par.isEnabled() ){ continue; }
        LogScopeIndent;
        par.setThrowValue( par.getParameterValue() );
        LogInfo << "Thrown par " << par.getFullTitle() << ": " << par.getPriorValue();
        LogInfo << " becomes " << par.getParameterValue() << std::endl;
      }
      if( not parSet.isEnableEigenDecomp() ) continue;
      LogInfo << "Translated to eigen space:" << std::endl;
      for( auto& eigenPar : parSet.getEigenParameterList() ){
        if( not eigenPar.isEnabled() ){ continue; }
        LogScopeIndent;
        eigenPar.setThrowValue( eigenPar.getParameterValue() );
        LogInfo << "Eigen par " << eigenPar.getFullTitle() << ": " << eigenPar.getPriorValue();
        LogInfo << " becomes " << eigenPar.getParameterValue() << std::endl;
      }
    }

    // reached this point: all parameters are within bounds
    break;
  }
}

void ParametersManager::warnPrefitParametersAtLimits() const{
  for( const auto& parSet : _parameterSetList_ ){
    if( not parSet.isEnabled() ){ continue; }
    for( const auto* parList : {&parSet.getParameterList(), &parSet.getEigenParameterList()} ){
      for( const auto& par : *parList ){
        if( not par.isEnabled() ){ continue; }
        const auto value = par.getParameterValue();
        const auto& limits = par.getParameterLimits();
        LogWarningIf(std::isfinite(value) and (value == limits.min or value == limits.max))
            << "Pre-fit parameter " << par.getFullTitle() << " is at a limit (value "
            << value << ", limits " << limits << ")." << std::endl;
      }
    }
  }
}

void ParametersManager::moveParametersToPrior(){
  for( auto& parSet : _parameterSetList_ ){
    if( not parSet.isEnabled() ){ continue; }
    parSet.moveParametersToPrior();
  }
}
void ParametersManager::convertEigenToOrig(){
  for( auto& parSet : _parameterSetList_ ){
    if( not parSet.isEnabled() ){ continue; }
    if( parSet.isEnableEigenDecomp() ){ parSet.propagateEigenToOriginal(); }
  }
}
void ParametersManager::injectParameterValues(const JsonType &config_) {
  LogNotice << "Injecting parameters..." << std::endl;

  if( not GenericToolbox::Json::doKeyExist(config_, "parameterSetList") ){
    LogError << "Bad parameter injector config: missing \"parameterSetList\" entry" << std::endl;
    LogError << GenericToolbox::Json::toReadableString( config_ ) << std::endl;
    return;
  }

  for( auto& entryParSet : GenericToolbox::Json::fetchValue<JsonType>( config_, "parameterSetList" ) ){
    auto parSetName = GenericToolbox::Json::fetchValue<std::string>(entryParSet, "name");
    LogInfo << "Reading injection parameters for parSet: " << parSetName << std::endl;

    auto* selectedParSet = this->getFitParameterSetPtr(parSetName );
    LogThrowIf( selectedParSet == nullptr, "Could not find parSet: " << parSetName );

    selectedParSet->injectParameterValues(entryParSet);
  }
}
ParameterSet* ParametersManager::getFitParameterSetPtr(const std::string& name_){
  return const_cast<ParameterSet*>(const_cast<const ParametersManager*>(this)->getFitParameterSetPtr(name_));
}
bool ParametersManager::hasValidParameterSets() const {
  for (const ParameterSet& parSet: getParameterSetsList()) {
    if (not parSet.isEnabled()) continue;
    if (not parSet.isValid()) return false;
  }
  return true;
}
void ParametersManager::printConfiguration() const {
  LogInfo << _parameterSetList_.size() << " parameter sets defined." << std::endl;
  for( auto& parSet : _parameterSetList_ ){ parSet.printConfiguration(); }
}

void ParametersManager::setParameterValidity(const std::string& v) {
  for (ParameterSet& parSet: getParameterSetsList()) {
    parSet.setValidity(v);
  }
}
