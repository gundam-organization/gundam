//
// Created by Nadrino on 11/06/2021.
//

#include "Propagator.h"

#ifdef GUNDAM_USING_CACHE_MANAGER
#include "CacheManager.h"
#endif

#include "ParameterSet.h"
#include "GundamGlobals.h"
#include "ConfigUtils.h"
#include "GundamBacktrace.h"

#include "GenericToolbox.Utils.h"

#include <vector>

std::vector<std::pair<std::string, std::string>> Propagator::getMonitorColumns() const {
  std::vector<std::pair<std::string, std::string>> columns{
      {"Dial Update", _dialManager_.getUpdateTimer().toString()}};
#ifdef GUNDAM_USING_CACHE_MANAGER
  if( Cache::Manager::Get() != nullptr ){
    columns.emplace_back("Cache::Fill", Cache::Manager::GetCacheFillTimer().toString());
    columns.emplace_back("Pull from device", Cache::Manager::GetPullFromDeviceTimer().toString());
    return columns;
  }
#endif
  columns.emplace_back("Re-weight", reweightTimer.toString());
  columns.emplace_back("histograms fill", refillHistogramTimer.toString());
  if( hasAdditiveResponse() ){ columns.emplace_back("additive response", additiveResponseTimer.toString()); }
  return columns;
}

void Propagator::muteLogger(){ Logger::setIsMuted( true ); }
void Propagator::unmuteLogger(){ Logger::setIsMuted( false ); }

void Propagator::configureImpl(){
  _config_.clearFields();
  _config_.defineFields({
    {"sampleSetConfig", {"fitSampleSetConfig"}},
    {"parametersManagerConfig"},
    {"additiveResponseConfig"},
    {"parameterInjection"},
    {"showNbEventParameterBreakdown"},
    {"showNbEventPerSampleParameterBreakdown"},
    {"debugPrintLoadedEvents"},
    {"debugPrintLoadedEventsNbPerSample"},
    {"devSingleThreadReweight"},
    {"devSingleThreadHistFill"},
    {"enableStatThrowInToys"},
    {"gaussStatThrowInToys"},
    {"enableEventMcThrow"},
    {"globalEventReweightCap"},
    // relocated:
    {FieldFlag::RELOCATED, "parameterSetListConfig", "parametersManagerConfig/parameterSetList"},
    {FieldFlag::RELOCATED, "throwToyParametersWithGlobalCov", "parametersManagerConfig"},
    {FieldFlag::RELOCATED, "plotGeneratorConfig", "likelihoodInterfaceConfig/plotGeneratorConfig"},
    {FieldFlag::RELOCATED, "llhStatFunction", "likelihoodInterfaceConfig/jointProbabilityConfig/type"},
    {FieldFlag::RELOCATED, "llhConfig", "likelihoodInterfaceConfig/jointProbabilityConfig"},
    {FieldFlag::RELOCATED, "scanConfig", "fitterEngineConfig/scanConfig"},
    {FieldFlag::RELOCATED, "eventTreeWriter", "likelihoodInterfaceConfig/eventTreeWriter"},
    {FieldFlag::RELOCATED, "dataSetList", {"fitSampleSetConfig/dataSetList"}, "likelihoodInterfaceConfig/datasetManagerConfig/datasetList"},
  });
  _config_.checkConfiguration();

  // nested objects
  _config_.fillValue(_sampleSet_.getConfig(), "sampleSetConfig");
  _sampleSet_.configure();
  _eventVariableResponseCache_ = EventVariableResponseCache();

  // relocated
  _config_.fillValue(_parManager_.getParameterSetListConfig(), "parameterSetListConfig");
  _config_.fillValue(_parManager_.getThrowToyParametersWithGlobalCov(), "throwToyParametersWithGlobalCov");


  _config_.fillValue(_parManager_.getConfig(), "parametersManagerConfig");
  _parManager_.configure();

  _additiveResponse_ = AdditiveResponse();
  if( _config_.hasField("additiveResponseConfig") ){
    _additiveResponse_.configure(_config_.fetchValue<ConfigReader>("additiveResponseConfig"));
    _additiveResponse_.prepare(_parManager_, _sampleSet_);
  }
  _dialManager_.setExternallyPropagatedParameters(_additiveResponse_.getParameterIndices());

  _dialManager_.setParametersManager(&_parManager_);
  _dialManager_.configure();

  _eventVariableResponseCache_.prepare(_sampleSet_, _dialManager_.getDialCollectionList());

  // Monitoring parameters
  _config_.fillValue(_showNbEventParameterBreakdown_, "showNbEventParameterBreakdown");
  _config_.fillValue(_showNbEventPerSampleParameterBreakdown_, "showNbEventPerSampleParameterBreakdown");
  _config_.fillValue(_parameterInjectorMc_, "parameterInjection");
  _config_.fillValue(_debugPrintLoadedEvents_, "debugPrintLoadedEvents");
  _config_.fillValue(_debugPrintLoadedEventsNbPerSample_, "debugPrintLoadedEventsNbPerSample");
  _config_.fillValue(_devSingleThreadReweight_, "devSingleThreadReweight");
  _config_.fillValue(_devSingleThreadHistFill_, "devSingleThreadHistFill");
  _config_.fillValue(_eventDialCache_.getGlobalEventReweightCap().maxReweight, "globalEventReweightCap");

  _config_.fillValue(_enableStatThrowInToys_, "enableStatThrowInToys");
  _config_.fillValue(_gaussStatThrowInToys_, "gaussStatThrowInToys");
  _config_.fillValue(_enableEventMcThrow_, "enableEventMcThrow");

  _configuredConfig_ = _config_.getConfig();

}
void Propagator::initializeImpl(){

  _config_.printUnusedKeys();

  _parManager_.initialize();
  _sampleSet_.initialize();
  _dialManager_.setParametersManager(&_parManager_);
  _dialManager_.initialize();
  _binningManager_ = {};
  for( auto& sample : _sampleSet_.getSampleList() ){
    sample.getHistogram().registerBinning(_binningManager_);
  }
  for( auto& collection : _dialManager_.getDialCollectionList() ){
    collection.registerBinning(_binningManager_);
  }
  LogInfo << "Registered " << _binningManager_.size()
          << " distinct binnings (including the empty binning if present)" << std::endl;
  _eventVariableResponseCache_.prepare(_sampleSet_, _dialManager_.getDialCollectionList());

  if( hasAdditiveResponse() ){ _additiveResponse_.initialize(); }
  initializeThreads();

  _eventDialCache_.getGlobalEventReweightCap().isEnabled = not std::isnan(_eventDialCache_.getGlobalEventReweightCap().maxReweight);
}

// core
void Propagator::throwToyParameters(){

  LogInfo << "Propagating prior parameters on the initially loaded events..." << std::endl;
  reweightEvents();

  LogInfo << "Sample breakdown prior to the throwing:" << std::endl;
  std::cout << getSampleSet().getSampleBreakdown() << std::endl;

  if( isDebugPrintLoadedEvents() ){
    LogInfo << "Toy events:" << std::endl;
    LogInfo << GET_VAR_NAME_VALUE(getDebugPrintLoadedEventsNbPerSample()) << std::endl;
    int iEvt{0};
    for( auto& entry : getEventDialCache().getCache() ) {
      LogInfo << "Event #" << iEvt++ << "{" << std::endl;
      {
        LogScopeIndent;
        LogInfo << entry.getSummary() << std::endl;
      }
      LogInfo << "}" << std::endl;
      if( iEvt >= getDebugPrintLoadedEventsNbPerSample() ) break;
    }
  }

  if( not _toyParameterInjector_.empty() ){
    LogInfo << "Injecting parameters..." << std::endl;
    getParametersManager().injectParameterValues( _toyParameterInjector_ );
  }
  else{
    LogInfo << "Throwing toy parameters according to covariance matrices..." << std::endl;
    getParametersManager().throwParameters();
  }

  // reweighting the events accordingly
  reweightEvents();
}
void Propagator::throwStatErrors(){
  LogInfo << "Throwing statistical error..." << std::endl;

  if( not _enableStatThrowInToys_ ){
    LogWarning << "Stat error throw is disabled. Skipping..." << std::endl;
    return;
  }

  if( _enableEventMcThrow_ ){
    // Take into account the finite amount of event in MC
    LogInfo << "enableEventMcThrow is enabled: throwing individual MC events" << std::endl;
    for( auto& sample : getSampleSet().getSampleList() ) {
      if( sample.isEventMcThrowDisabled() ){
        LogWarning << "MC event throw is disabled for sample: " << sample.getName() << std::endl;
      }

      sample.getHistogram().throwEventMcError();
    }
  }
  else{
    LogNotice << "enableEventMcThrow is disabled. Not throwing individual MC events" << std::endl;
  }

  LogInfo << "Throwing statistical error on histograms..." << std::endl;
  if( _gaussStatThrowInToys_ ) {
    LogNotice << "Using Gaussian statistical throws. (caveat: distribution truncated when the bins are close to zero)" << std::endl;
  }
  for( auto& sample : getSampleSet().getSampleList() ){
    // Asimov bin content -> toy data
    sample.getHistogram().throwStatError( _gaussStatThrowInToys_ );
  }
}

void Propagator::clearContent(){
  _eventVariableResponseCache_.invalidate();

  _additiveResponse_.clearBindings();

  // clearing events in MC containers
  _sampleSet_.clearEventLists();

  // Keep static dial definitions and reset only load-dependent state.
  _dialManager_.setParametersManager(&_parManager_);
  _dialManager_.clearEventByEventDials();
  for( auto& collection : _dialManager_.getDialCollectionList() ){
    if( collection.getBinningId() == invalidBinningId ){ collection.registerBinning(_binningManager_); }
  }
  _eventVariableResponseCache_.prepare(_sampleSet_, _dialManager_.getDialCollectionList());

  // Reset event associations while preserving the configured weight cap.
  auto reweightCap = _eventDialCache_.getGlobalEventReweightCap();
  _eventDialCache_ = EventDialCache();
  _eventDialCache_.getGlobalEventReweightCap() = reweightCap;

}
void Propagator::disableAdditiveResponse(){
  _additiveResponse_ = AdditiveResponse();
}
void Propagator::buildDialCache(){
  _eventVariableResponseCache_.invalidate();
  _eventDialCache_.shrinkIndexedCache();
  _eventDialCache_.buildReferenceCache(_sampleSet_, _dialManager_.getDialCollectionList());
  if( hasAdditiveResponse() ){ _additiveResponse_.bind(_sampleSet_); }
  _dialManager_.invalidateInputBuffers();
  _eventVariableResponseCache_.build(_dialManager_.getDialCollectionList());
}
void Propagator::updateEventSampleBinning(){
  _sampleSet_.updateEventBinning(_threadPool_);
}
void Propagator::propagateParameters(){
  std::future<bool> result = applyParameters();
  static_cast<void>(result.get());
}

void Propagator::preparePropagation(bool updateEventVariables_){
  // Make sure the dial state is updated before reweighting and filling the
  // histograms.  This has to be done before the GPU and CPU calculations, and
  // should be shared for both.
  if( _enableEigenToOrigInPropagate_ ){ _parManager_.convertEigenToOrig(); }
  _dialManager_.updateDialState();
  if( updateEventVariables_ ){ _eventVariableResponseCache_.update(_eventDialCache_, _sampleSet_, _threadPool_); }
}

std::future<bool> Propagator::applyParameters(){
  preparePropagation();

#ifdef GUNDAM_USING_CACHE_MANAGER
  // Trigger the reweight on the GPU.  This will fill the histograms, but most
  // of the time, leaves the event weights on the GPU.
  LogThrowIf(hasAdditiveResponse() and Cache::Manager::IsCacheManagerEnabled(),
      "Additive RF is not implemented for CacheManager. Use the original CPU propagation engine.");
  std::future<bool> cacheManager = Cache::Manager::Fill(getSampleSet(),getEventDialCache());
  if (cacheManager.valid() and not Cache::Manager::IsForceCpuCalculation()) {
    return cacheManager;  // The cacheManager future could be returned.
  }
#endif

  // Trigger the reweight on the CPU.  Override the dial update inside of
  // reweight event, or the CPU code will decide that the update is already
  // done.
  this->reweightEvents(false);
  this->refillHistograms();
  if( hasAdditiveResponse() ){
    auto timer{additiveResponseTimer.scopeTime()};
    _additiveResponse_.apply(_sampleSet_, _threadPool_);
  }

#ifdef GUNDAM_USING_CACHE_MANAGER
  if (cacheManager.valid() and Cache::Manager::IsForceCpuCalculation()) {
    bool valid = Cache::Manager::ValidateHistogramContents();
    if (not valid) {
      LogError << GundamUtils::Backtrace;
      LogError << "Parallel GPU and CPU calculations disagree" << std::endl;
    }
  }
#endif

  // The CPU has already finished filling the data structures by the time we
  // get here, so this could be done with a std::promise<bool> and set the
  // value before returning the future.  It's done with a deferred std::async
  // since the code is a little cleaner to my eye, and the lambda mostly
  // optimizes into oblivion.
  return std::async(std::launch::deferred, []{return true;});
}

void Propagator::reweightEvents(bool updateDials) {

  if (updateDials) {
    // Make sure the dial state is updated before pulling the trigger on the
    // reweight.  will duplicate work when running with GPU
    // isForceCpuCalculation is true.
    if( _enableEigenToOrigInPropagate_ ){ _parManager_.convertEigenToOrig(); }
    _dialManager_.updateDialState();
    _eventVariableResponseCache_.update(_eventDialCache_, _sampleSet_, _threadPool_);
  }

  // timer start/stop after the dials are updated.
  auto s{reweightTimer.scopeTime()};

  if( not _devSingleThreadReweight_ ){
    _threadPool_.runJob("Propagator::reweightEvents");
  }
  else{ this->reweightEvents(-1); }

}

// misc
void Propagator::writeEventRates(const GenericToolbox::TFilePath& saveDir_) const {
  for( auto& sample : _sampleSet_.getSampleList() ){ sample.writeEventRates(saveDir_); }
}
void Propagator::writeParameterStateTree(const GenericToolbox::TFilePath& saveDir_) const{
  if( saveDir_.getRootDir() == nullptr ) {
    LogError << "TFilePath has no root TDirectory set. Skipping " << __METHOD_NAME__ << std::endl;
    return;
  }

  saveDir_.getDir()->cd();
  auto* tree = new TTree("parStateTree", "Parameter state tree");
  std::list<double> parValueList{};

  for( auto& parSet : _parManager_.getParameterSetsList() ){
    if( not parSet.isEnabled() ){ continue; }

    auto makeBranchFct = [&](const std::vector<Parameter>& parList_){
      for( auto& par : parList_ ) {
        if( not par.isEnabled() ){ continue; }
        parValueList.emplace_back(par.getParameterValue());

        tree->Branch(
          GenericToolbox::generateCleanBranchName(par.getFullTitle()).c_str(),
          &parValueList.back()
        );
      }
    };

    if( parSet.isEnableEigenDecomp() ){
      makeBranchFct(parSet.getEigenParameterList());
    }
    makeBranchFct(parSet.getParameterList());

  }


  tree->Fill();
  tree->Write(tree->GetName(), TObject::kOverwrite);
  delete tree;

}
void Propagator::printConfiguration() const {
  LogInfo << std::endl << "Printing propagator configuration:" << std::endl;

  _sampleSet_.printConfiguration();
  _parManager_.printConfiguration();
  _dialManager_.printSummaryTable();

  LogInfo << std::endl;
}
void Propagator::printBreakdowns() const {

  LogInfo << std::endl << "Breaking down samples..." << std::endl;

  if( _showNbEventParameterBreakdown_ ){

    struct NbEventBreakdown{
      size_t nbTotal{0};
      std::map<int, int> nbForSample{};
    };

    std::map<const Parameter*, NbEventBreakdown> nbEventForParameter{}; // assuming int = 0 by default
    for( auto& cache: _eventDialCache_.getCache() ){
      for( auto& dial : cache.dialResponseCacheList ){
        for( int iInput = 0 ; iInput < dial.dialInterface->getInputBufferRef()->getInputSize() ; iInput++ ){
          nbEventForParameter[ &dial.dialInterface->getInputBufferRef()->getParameter(iInput) ].nbTotal += 1;

          if( _showNbEventPerSampleParameterBreakdown_ ){
            nbEventForParameter[ &dial.dialInterface->getInputBufferRef()->getParameter(iInput) ]
                .nbForSample[cache.event->getIndices().sample] += 1;
          }
        }
      }
    }

    GenericToolbox::TablePrinter t;
    t << "Parameter";
    t << GenericToolbox::TablePrinter::NextColumn << "All samples";

    if( _showNbEventPerSampleParameterBreakdown_ ){
      for( auto& sample : _sampleSet_.getSampleList() ){
        if( not sample.isEnabled() ){ continue; }
        t << GenericToolbox::TablePrinter::NextColumn << sample.getName();
      }
    }

    t << GenericToolbox::TablePrinter::NextLine;

    bool hasNoDial{true};

    for( auto& parSet : _parManager_.getParameterSetsList() ){
      if( not parSet.isEnabled() ){ continue; }
      for( auto& par : parSet.getParameterList() ){
        if( not par.isEnabled() ){ continue; }

        t.setColorBuffer( GenericToolbox::ColorCodes::resetColor );
        if( nbEventForParameter[ &par ].nbTotal == 0 ){ t.setColorBuffer( GenericToolbox::ColorCodes::redBackground ); }

        t << par.getFullTitle();
        t << GenericToolbox::TablePrinter::NextColumn << nbEventForParameter[ &par ].nbTotal;

        if( hasNoDial and nbEventForParameter[ &par ].nbTotal != 0 ){ hasNoDial = false; }

        if( _showNbEventPerSampleParameterBreakdown_ ){
          for( auto& sample : _sampleSet_.getSampleList() ){
            if( not sample.isEnabled() ){ continue; }
            t << GenericToolbox::TablePrinter::NextColumn << nbEventForParameter[ &par ].nbForSample[sample.getIndex()];
          }
        }

        t << GenericToolbox::TablePrinter::NextLine;
      }
    }

    if( not hasNoDial ){
      LogInfo << "Nb of event affected by parameters:" << std::endl;
      t.printTable();
    }
    else{
      LogInfo << "Events aren't parametrised." << std::endl;
    }

  }

  if( _debugPrintLoadedEvents_ ){
    LogInfo << "Printing " << _debugPrintLoadedEventsNbPerSample_ << " events..." << std::endl;
    for( int iEvt = 0 ; iEvt < std::min(_debugPrintLoadedEventsNbPerSample_, int(_eventDialCache_.getCache().size())) ; iEvt++ ){
      LogInfo << "Event #" << iEvt << "{" << std::endl;
      {
        LogScopeIndent;
        LogInfo << _eventDialCache_.getCache()[iEvt].getSummary() << std::endl;
      }
      LogInfo << "}" << std::endl;
    }
  }
}
void Propagator::copyEventsFrom(const Propagator& src_){
  _sampleSet_.copyEventsFrom( src_.getSampleSet() );
  _eventDialCache_.fillCacheEntries( _sampleSet_ );
}
void Propagator::copyHistBinContentFrom(const Propagator& src_){
  _sampleSet_.copyHistBinContentFrom(src_.getSampleSet());
}

#ifdef GUNDAM_USING_CACHE_MANAGER
void Propagator::initializeCacheManager(){
  LogInfo << "Setting up the cache manager..." << std::endl;

  // After all the data has been loaded.  Specifically, this must be after
  // the MC has been copied for the Asimov fit, or the "data" use the MC
  // reweighting cache.  This must also be before the first use of
  // reweightMcEvents that is done using the GPU.
  if( not Cache::Manager::Build(_sampleSet_, _eventDialCache_) ){
    LogNotice << "Cache manager setup skipped. Propagation will use the CPU reweighting path." << std::endl;
    return;
  }

  // By default, make sure every data is copied to the CPU part
  // Some of those part might get disabled for faster calculation
  Cache::Manager::SetIsEventWeightCopyEnabled( true );
  Cache::Manager::SetIsHistContentCopyEnabled( true );
  Cache::Manager::PropagateParameters(_sampleSet_,_eventDialCache_);
}
#endif


// Protected
void Propagator::initializeThreads() {

  _threadPool_ = GenericToolbox::ParallelWorker();
  _threadPool_.setNThreads(GundamGlobals::getNbCpuThreads() );

  _threadPool_.addJob(
      "Propagator::reweightEvents",
      [this](int iThread){ this->reweightEvents(iThread); }
  );

  _threadPool_.addJob(
      "Propagator::refillHistograms",
      [this](int iThread){ this->refillHistogramsFct(iThread); }
  );

}

// private
void Propagator::refillHistograms(){
  // timer start/stop in scope
  auto s{refillHistogramTimer.scopeTime()};

  if( not _devSingleThreadHistFill_ ){ _threadPool_.runJob("Propagator::refillHistograms"); }
  else{ refillHistogramsFct(-1); }
}

// multithreading
void Propagator::reweightEvents( int iThread_) {

  //! Warning: everything you modify here, may significantly slow down the
  //! fitter

  auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      iThread_, _threadPool_.getNbThreads(),
      int(_eventDialCache_.getCache().size())
  );


  std::for_each(
      _eventDialCache_.getCache().begin() + bounds.beginIndex,
      _eventDialCache_.getCache().begin() + bounds.endIndex,
      [&]( EventDialCache::CacheEntry& cache_){
        _eventDialCache_.reweightEntry(cache_);
      }
  );

}
void Propagator::refillHistogramsFct( int iThread_){
  for( auto& sample : _sampleSet_.getSampleList() ){
    sample.getHistogram().refillHistogram(iThread_);
  }
}


//  A Lesser GNU Public License

//  Copyright (C) 2023 GUNDAM DEVELOPERS

//  This library is free software; you can redistribute it and/or
//  modify it under the terms of the GNU Lesser General Public
//  License as published by the Free Software Foundation; either
//  version 2.1 of the License, or (at your option) any later version.

//  This library is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
//  Lesser General Public License for more details.

//  You should have received a copy of the GNU Lesser General Public
//  License along with this library; if not, write to the
//
//  Free Software Foundation, Inc.
//  51 Franklin Street, Fifth Floor,
//  Boston, MA  02110-1301  USA

// Local Variables:
// mode:c++
// c-basic-offset:2
// End:
