//
// Created by Nadrino on 22/07/2021.
//

#include "Sample.h"
#include "GundamGlobals.h"

#include "Logger.h"
#include "GenericToolbox.Root.h"
#include "GenericToolbox.Thread.h"
#include "GenericToolbox.Loops.h"

#include <algorithm>
#include <string>
#include <utility>


void Sample::prepareConfig(ConfigReader &config_){
  config_.clearFields();
  config_.defineFields({
    {FieldFlag::MANDATORY, "name"},
    {"isEnabled"},
    {"disableEventMcThrow"},
    {"binningResponse"},
    {"useDynamicBinning"},
    {"binning", {"binningFile", "binningFilePath"}},
    {"selectionCutStr", {"selectionCuts"}},
    {"sampleWeightFormula"},
    {"datasets"},
    // for xsec
    {"parSetBinning", {"parameterSetName"}},
    {"normaliseParameterList"},
    {"yAxis"},
  });
  config_.checkConfiguration();
}
void Sample::configureImpl(){
  prepareConfig(_config_);

  _config_.fillValue(_name_, "name");
  _config_.fillValue(_isEnabled_, "isEnabled");
  _config_.fillValue(_useDynamicBinning_, "useDynamicBinning");
  _config_.fillValue(_disableEventMcThrow_, "disableEventMcThrow");
  _config_.fillValue(_binningConfig_, "binning");
  _config_.fillValue(_selectionCutStr_, "selectionCutStr");
  _config_.fillValue(_sampleWeightFormulaStr_, "sampleWeightFormula");
  _config_.fillValue(_enabledDatasetList_, "datasets");

  LogThrowIf(_name_.empty(), "No name was provided for sample #" << _index_ << std::endl << _config_);
  LogDebugIf(GundamGlobals::isDebug()) << "Defining sample \"" << _name_ << "\"" << std::endl;
  if( not _isEnabled_ ){
    LogDebugIf(GundamGlobals::isDebug()) << "-> disabled" << std::endl;
    return;
  }

  LogDebugIf(GundamGlobals::isDebug()) << "Reading binning: " << _binningConfig_ << std::endl;
  // CalcXsec resolves parameter-set binning after the dial collections exist.
  if( _binningConfig_.empty() and _config_.hasField("parSetBinning") ){ return; }
  _histogram_.build(_binningConfig_);
  if( _config_.hasField("binningResponse") ){
    _histogram_.configureBinningResponse(_config_.fetchValue<ConfigReader>("binningResponse"));
  }

  LogDebugIf(GundamGlobals::isDebug()) << "Histogram has " << _histogram_.getNbBins() << " bins." << std::endl;
}
void Sample::initializeImpl(){
  LogThrowIf(_isEnabled_ and _binningConfig_.empty(), "Sample " << _name_ << ": binning has not been resolved.");
  _config_.printUnusedKeys();
}

void Sample::writeEventRates(const GenericToolbox::TFilePath& saveDir_) const{
  GenericToolbox::writeInTFileWithObjTypeExt(saveDir_.getSubDir(_name_).getDir(), getSumWeights(), "sumWeights");
}
bool Sample::isDatasetValid(const std::string& datasetName_) const {
  if( _enabledDatasetList_.empty() ) return true;
  return std::any_of(
      _enabledDatasetList_.begin(), _enabledDatasetList_.end(),
      [&](const std::string& enabled_){
        return (enabled_ == "*" or enabled_ == datasetName_);
      }
  );
}
double Sample::getSumWeights() const{
  if( _histogramSnapshot_ ){ return _histogramSnapshot_->sumWeights; }
  double output = std::accumulate(_eventList_.begin(), _eventList_.end(), double(0.),
                                  [](double sum_, const Event& ev_){ return sum_ + ev_.getEventWeight(); });
  return output;
}
size_t Sample::getNbBinnedEvents() const{
  if( _histogramSnapshot_ ){ return _histogramSnapshot_->binnedEvents; }
  return std::accumulate(
      _eventList_.begin(), _eventList_.end(), size_t(0.),
      []( size_t sum_, const Event &ev_ ){
        return sum_ + (ev_.getIndices().bin != -1);
      });
}
void Sample::clearEventList(){
  _eventList_.clear();
  _histogramSnapshot_.reset();
  _histogram_.clearSnapshot();
}
void Sample::copyHistogramSnapshotFrom(const Sample& source_){
  LogThrowIf(not _eventList_.empty() or _histogram_.getNbBins() != source_._histogram_.getNbBins(),
             "Cannot take the histogram snapshot for sample " << getName());
  _histogram_.copySnapshotFrom(source_._histogram_);
  _histogramSnapshot_ = HistogramSnapshot{source_.getNbBinnedEvents(), source_.getSumWeights()};
}

void Sample::reserveEventMemory(size_t dataSetIndex_, size_t nEvents, const Event &eventBuffer_,
                                bool compactVariables_) {
  // adding one dataset:
  _loadedDatasetList_.emplace_back();

  // filling up properties:
  auto& datasetProperties{_loadedDatasetList_.back()};
  datasetProperties.dataSetIndex = dataSetIndex_;
  datasetProperties.eventOffSet = _eventList_.size();
  datasetProperties.eventNb = nEvents;

  auto columns = compactVariables_ ? eventBuffer_.getVariables().allocateColumns(nEvents) : nullptr;
  const auto end = datasetProperties.eventOffSet + datasetProperties.eventNb;
  if( columns == nullptr ){
    _eventList_.resize(end, eventBuffer_);
    return;
  }
  _eventList_.resize(end);
  for( size_t row = 0; row < nEvents; ++row ){
    auto& event = _eventList_[datasetProperties.eventOffSet + row];
    event.getIndices() = eventBuffer_.getIndices();
    event.getWeights() = eventBuffer_.getWeights();
    event.getVariables().bindColumns(*eventBuffer_.getVariables().getNameListPtr(), columns, row);
  }
}
void Sample::shrinkEventList(size_t newTotalSize_){

  if( _loadedDatasetList_.empty() and newTotalSize_ == 0 ){
    LogWarning << "Empty dataset list. Nothing to shrink." << std::endl;
    return;
  }

  LogThrowIf(_eventList_.size() < newTotalSize_,
             "Can't shrink since eventList is too small: " << GET_VAR_NAME_VALUE(newTotalSize_)
                                                           << " > " << GET_VAR_NAME_VALUE(_eventList_.size()));

  LogThrowIf(not _loadedDatasetList_.empty() and _loadedDatasetList_.back().eventNb < (_eventList_.size() - newTotalSize_),
             "Can't shrink since eventList of the last dataSet is too small.");

  LogInfo << _name_ << ": shrinking event list from " << _eventList_.size() << " to " << newTotalSize_ << "..." << std::endl;

  _loadedDatasetList_.back().eventNb -= (_eventList_.size() - newTotalSize_);
  _eventList_.resize(newTotalSize_);
  _eventList_.shrink_to_fit();
}

void Sample::printConfiguration() const{

  LogInfo << "#" << _index_;
  LogInfo << ", name(" << _name_ << ")";
  LogInfo << ", nBins(" << _histogram_.getNbBins() << ")";
  LogInfo << std::endl;

}
[[nodiscard]] std::string Sample::getSummary() const{
  std::stringstream ss;
  ss << "Sample: " << _name_ << std::endl;
  ss << " - " << "Nb bins: " << _histogram_.getNbBins() << std::endl;
  ss << " - " << "Nb events: " << _eventList_.size();
  return ss.str();
}
std::ostream& operator <<( std::ostream& o, const Sample& this_ ){
  o << this_.getSummary(); return o;
}

std::shared_ptr<std::function<void()>> Sample::addBinningUpdateListener(std::function<void()> listener_){
  auto listener = std::make_shared<std::function<void()>>(std::move(listener_));
  _binningUpdateListeners_.erase(std::remove_if(_binningUpdateListeners_.begin(), _binningUpdateListeners_.end(),
      [](const auto& entry_){ return entry_.expired(); }), _binningUpdateListeners_.end());
  _binningUpdateListeners_.emplace_back(listener);
  return listener;
}

void Sample::updateEventBinning(){
  LogThrowIf(not _useDynamicBinning_, "Dynamic binning is disabled for sample \"" << _name_ << "\".");

  GenericToolbox::ParallelWorker threadPool;
  threadPool.setNThreads(GundamGlobals::getNbCpuThreads());
  this->updateEventBinning(threadPool);
}

void Sample::updateEventBinning(GenericToolbox::ParallelWorker& threadPool_){
  // Notify before changing any state, so failed updates also invalidate observers.
  for( auto it = _binningUpdateListeners_.begin(); it != _binningUpdateListeners_.end(); ){
    if( auto listener = it->lock() ){
      (*listener)();
      ++it;
    }
    else{ it = _binningUpdateListeners_.erase(it); }
  }
  LogThrowIf(not _useDynamicBinning_, "Dynamic binning is disabled for sample \"" << _name_ << "\".");
  if( _eventList_.empty() ){
    this->indexEventInHistogramBin();
    return;
  }

  // Loading uses a temporary indexing buffer. Rebind its cached indices to
  // the stored variables, whose layout is shared by every event in the sample.
  const auto& variables = _eventList_.front().getVariables();
  for( auto& binContext : _histogram_.getBinContextList() ){
    for( auto& edges : binContext.bin.getEdgesList() ){
      edges.varIndexCache = variables.findVarIndex(edges.varName);
    }
  }

  if( _histogram_.isBinningResponseEnabled() ){
    _histogram_.updateBinEventLists(_eventList_, threadPool_, true);
    return;
  }

  threadPool_.runJob([&](int iThread_){
    auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
        iThread_, threadPool_.getNbThreads(), _eventList_.size()
    );
    for( size_t iEvent = bounds.beginIndex ; iEvent < bounds.endIndex ; iEvent++ ){
      auto& event = _eventList_[iEvent];
      event.getIndices().bin = _histogram_.findBinIndex(event, event.getIndices().bin);
    }
  });

  // runJob waits for every index to be updated. Each thread can then rebuild
  // distinct bin lists without reading indices that are still being modified.
  threadPool_.runJob([&](int iThread_){
    _histogram_.updateBinEventList(_eventList_, iThread_, threadPool_.getNbThreads());
  });
}

void Sample::indexEventInHistogramBin( int iThread_){
  _histogram_.updateBinEventList(_eventList_, iThread_);
}

void Sample::indexEventInHistogramBin(GenericToolbox::ParallelWorker& threadPool_){
  _histogram_.updateBinEventLists(_eventList_, threadPool_);
}
