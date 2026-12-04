//
// Created by Adrien Blanchet on 01/12/2022.
//

#include "EventDialCache.h"
#include "EventFormula.h"
#include "CompositeDial.h"

#include "Parameter.h"
#include "GundamUtils.h"

#include "Logger.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {
  struct CompositeResponses {
    explicit CompositeResponses(std::shared_ptr<const CompositeDial> graph_) : graph(std::move(graph_)) {}

    double eval(const DialInputBuffer& input_, std::size_t output_){
      std::lock_guard<std::mutex> lock(mutex);
      const auto& values = input_.getInputBuffer();
      const bool sameValues = values.size() == inputs.size() and
          (values.empty() or std::memcmp(values.data(), inputs.data(), values.size() * sizeof(double)) == 0);
      if( responses.empty() or revision != input_.getRevision() or not sameValues ){
        auto updated = graph->evalOutputs(input_);
        inputs = values;
        responses = std::move(updated);
        revision = input_.getRevision();
      }
      return responses.at(output_);
    }

    std::shared_ptr<const CompositeDial> graph;
    std::mutex mutex;
    std::uint64_t revision{0};
    std::vector<double> inputs;
    std::vector<double> responses;
  };

  class CompositeOutputDial : public DialBase {
  public:
    CompositeOutputDial(std::shared_ptr<CompositeResponses> responses_, std::size_t output_)
        : _responses_(std::move(responses_)), _output_(output_) {}

    std::unique_ptr<DialBase> clone() const override { return std::make_unique<CompositeOutputDial>(*this); }
    std::string getDialTypeName() const override { return "CompositeOutput"; }
    double evalResponse(const DialInputBuffer& input_) const override { return _responses_->eval(input_, _output_); }

  private:
    std::shared_ptr<CompositeResponses> _responses_;
    std::size_t _output_;
  };
}


size_t EventDialCache::getCacheMemorySize() const{
  size_t bytes = _indexedCache_.capacity() * sizeof(IndexedCacheEntry)
      + _cache_.capacity() * sizeof(CacheEntry);
  for( const auto& entry : _indexedCache_ ){
    bytes += entry.dials.capacity() * sizeof(DialIndexCacheEntry);
  }
  for( const auto& entry : _cache_ ){
    bytes += entry.dialResponseCacheList.capacity() * sizeof(DialResponseCache)
        + entry.boundDialInterfaces.capacity() * sizeof(std::shared_ptr<DialInterface>);
    if( entry.variableResponses == nullptr ){ continue; }
    const auto& responses = *entry.variableResponses;
    bytes += sizeof(EventVariableResponses)
        + responses.dialIndices.capacity() * sizeof(std::size_t)
        + responses.targets.capacity() * sizeof(VariableResponseCache);
    for( const auto& target : responses.targets ){
      bytes += (target.multiplyDials.capacity() + target.addDials.capacity()) * sizeof(std::size_t);
    }
  }
  return bytes;
}

void EventDialCache::buildReferenceCache( SampleSet& sampleSet_, std::vector<DialCollection>& dialCollectionList_){
  LogInfo << "Building event dial cache..." << std::endl;

  LogInfo << "Indexed cache size: " << _indexedCache_.size() << std::endl;
  LogInfo << "Sorting events in sync with indexed cache..." << std::endl;

  size_t nCacheSlots{0};
  std::vector<std::vector<IndexedCacheEntry>> sampleIndexCacheList{sampleSet_.getSampleList().size()};

  {
    LogScopeIndent;
    LogInfo << "Breaking down indexed cache per sample..." << std::endl;
    for( size_t iSample = 0; iSample < sampleIndexCacheList.size(); ++iSample ){
      sampleIndexCacheList[iSample].reserve(sampleSet_.getSampleList()[iSample].getEventList().size());
    }
    for( auto& entry : _indexedCache_ ){
      if( entry.event.sampleIndex == size_t(-1) ){ continue; }
      if( entry.event.eventIndex == size_t(-1) ){ continue; }

      auto& sampleCache = sampleIndexCacheList[entry.event.sampleIndex];
      sampleCache.emplace_back(std::move(entry));
      auto& dials = sampleCache.back().dials;
      dials.erase(std::remove_if(dials.begin(), dials.end(), [](const DialIndexCacheEntry& dial_){
        return dial_.collectionIndex == size_t(-1) or dial_.interfaceIndex == size_t(-1);
      }), dials.end());
    }

    LogInfo << "Cleaning up the index cache..." << std::endl;
    std::vector<IndexedCacheEntry>().swap(_indexedCache_);

    LogInfo << "Performing per sample sorting..." << std::endl;
    int iSample{-1};
    for( auto& sample : sampleSet_.getSampleList() ){
      iSample++;

      auto p = GenericToolbox::getSortPermutation(
          sample.getEventList(), []( const Event& a, const Event& b) {
            if( a.getIndices().dataset < a.getIndices().dataset ){ return true; }
            if( a.getIndices().entry < b.getIndices().entry ){ return true; }
            return false;
          });

      LogThrowIf(
          sampleIndexCacheList[iSample].size() != sample.getEventList().size(),
          std::endl << "MISMATCH cache and event list for sample: #" << sample.getIndex() << " " << sample.getName()
              << std::endl << GET_VAR_NAME_VALUE(sampleIndexCacheList[iSample].size())
              << " <-> " << GET_VAR_NAME_VALUE(sample.getEventList().size())
      );
      nCacheSlots += sampleIndexCacheList[iSample].size();

      GenericToolbox::applyPermutation( sample.getEventList(), p );
      GenericToolbox::applyPermutation( sampleIndexCacheList[iSample],     p );

      // now update the event indices
      for( size_t iEvent = 0 ; iEvent < sample.getEventList().size() ; iEvent++ ){
        sampleIndexCacheList[iSample][iEvent].event.eventIndex = iEvent;
      }
    }

  }

  std::vector<std::size_t> responseCounts(dialCollectionList_.size());
  for( std::size_t index = 0; index < dialCollectionList_.size(); ++index ){
    auto& collection = dialCollectionList_[index];
    if( collection.isCompositeNode() or collection.getDialInterfaceList().empty() ){ continue; }
    const auto* graph = dynamic_cast<const CompositeDial*>(collection.getDialInterfaceList().front().getDialBaseRef());
    responseCounts[index] = graph != nullptr and not graph->getOutputs().empty() ? graph->getOutputs().size() : 1;
  }

  LogInfo << "Filling up the " << nCacheSlots << " cache dial with references..." << std::endl;
  _cache_.reserve( nCacheSlots );

  for( auto& sampleIndexCache : sampleIndexCacheList ){
    for( auto& indexCache : sampleIndexCache ){

      _cache_.emplace_back();
      auto& cacheEntry = _cache_.back();

      cacheEntry.event =
          &sampleSet_.getSampleList().at(
              indexCache.event.sampleIndex
          ).getEventList().at(
              indexCache.event.eventIndex
          );

      // make sure we don't need extra allocation while emplace_back
      std::size_t responseCount = 0;
      for( const auto& dial : indexCache.dials ){
        if( dial.collectionIndex == size_t(-1) or dial.interfaceIndex == size_t(-1) ){ continue; }
        responseCount += responseCounts.at(dial.collectionIndex);
      }
      cacheEntry.dialResponseCacheList.reserve(responseCount);

      std::unordered_map<size_t, std::shared_ptr<DialInterface>> boundInterfaces;
      auto bindInterface = [&](auto&& bindInterface_, size_t collectionIndex_, size_t interfaceIndex_,
                               bool asCompositeNode_) -> DialInterface* {
        auto found = boundInterfaces.find(collectionIndex_);
        if( found != boundInterfaces.end() ){ return found->second.get(); }
        auto& collection = dialCollectionList_.at(collectionIndex_);
        auto* interface = &collection.getDialInterfaceList().at(interfaceIndex_);
        std::unique_ptr<DialBase> dial;
        if( const auto& definition = collection.getEventFormulaDefinition() ){
          if( asCompositeNode_ ){ return interface; }
          dial = std::make_unique<EventFormula>(interface->getDialBaseRef(), definition,
                                               *cacheEntry.event, collection.getEventInputMirrorEdges());
        }
        else if( const auto* composite = dynamic_cast<const CompositeDial*>(interface->getDialBaseRef()) ){
          auto bound = std::make_unique<CompositeDial>(*composite);
          bound->bind([&](int childIndex_) -> const DialInterface* {
            const auto selected = std::find_if(indexCache.dials.begin(), indexCache.dials.end(),
                [&](const DialIndexCacheEntry& entry_){ return entry_.collectionIndex == size_t(childIndex_); });
            LogThrowIf(selected == indexCache.dials.end(),
                       "Composite: missing node " << dialCollectionList_.at(childIndex_)
                           .getConfig().fetchValue<std::string>("name") << " (collection " << childIndex_
                       << ") on event " << *cacheEntry.event);
            return bindInterface_(bindInterface_, childIndex_, selected->interfaceIndex, true);
          }, cacheEntry.event, [&](int childIndex_) -> const DialCollection& {
            return dialCollectionList_.at(childIndex_);
          });
          dial = std::move(bound);
        }
        if( dial == nullptr ){ return interface; }
        auto eventInterface = std::make_shared<DialInterface>();
        eventInterface->setDial(DialBaseObject(std::move(dial)));
        eventInterface->setInputBufferRef(interface->getInputBufferRef());
        eventInterface->setResponseSupervisorRef(interface->getResponseSupervisorRef());
        eventInterface->setDialBinRef(interface->getDialBinRef());
        interface = eventInterface.get();
        boundInterfaces.emplace(collectionIndex_, std::move(eventInterface));
        return interface;
      };

      std::shared_ptr<EventVariableResponses> variableResponses;
      auto addResponse = [&](DialInterface& interface_, const std::string& variable_,
                             DialCollection::VariableResponseMode mode_){
        cacheEntry.dialResponseCacheList.emplace_back(interface_);
        if( variable_.empty() ){ return; }
        _hasVariableResponses_ = true;
        if( variableResponses == nullptr ){ variableResponses = std::make_shared<EventVariableResponses>(); }
        const auto responseIndex = cacheEntry.dialResponseCacheList.size() - 1;
        variableResponses->dialIndices.push_back(responseIndex);
        auto& variables = cacheEntry.event->getVariables();
        int variableIndex = variables.findVarIndex(variable_);
        auto& responses = variableResponses->targets;
        auto target = std::find_if(responses.begin(), responses.end(), [&](const VariableResponseCache& response_){
          return response_.variableIndex == variableIndex;
        });
        if( target == responses.end() ){
          responses.emplace_back();
          target = responses.end() - 1;
          target->variableIndex = variableIndex;
          target->referenceValue = variables.getVarList().at(variableIndex).getVarAsDouble();
        }
        if( mode_ == DialCollection::VariableResponseMode::Multiply ){ target->multiplyDials.push_back(responseIndex); }
        else if( mode_ == DialCollection::VariableResponseMode::Add ){ target->addDials.push_back(responseIndex); }
        else{
          LogThrowIf(target->overrideDial != std::size_t(-1),
                     "Multiple Override dials for variable \"" << variable_
                     << "\" on event " << *cacheEntry.event);
          target->overrideDial = responseIndex;
        }
      };
      // filling up the dial references
      for( auto& dialIndex : indexCache.dials ){
        if( dialIndex.collectionIndex == size_t(-1) or dialIndex.interfaceIndex == size_t(-1) ){ continue; }
        if( dialCollectionList_.at(dialIndex.collectionIndex).isCompositeNode() ){ continue; }

        if( dialIndex.interfaceIndex >= dialCollectionList_.at(dialIndex.collectionIndex).getDialInterfaceList().size() ){
          LogError << "BAD: dialIndex.interfaceIndex >= dialCollectionList_.at(dialIndex.collectionIndex).getDialInterfaceList().size()" << std::endl;
          LogError << GET_VAR_NAME_VALUE(dialIndex.interfaceIndex) << " (+1 for the size)" << std::endl;
          LogError << "Selected collection: " << dialCollectionList_.at(dialIndex.collectionIndex).getSummary() << std::endl;
          LogError << "Nb of defined interfaces: " << dialCollectionList_.at(dialIndex.collectionIndex).getDialInterfaceList().size() << std::endl;

          LogError << "Listing available collections:" << std::endl;
          for( auto& dialCol : dialCollectionList_ ){
            LogDebug << dialCol.getSummary() << std::endl;
          }

          LogThrow("DEV ERROR: Please report this issue to github!! This should not happen");
        }

        auto* interface = bindInterface(bindInterface, dialIndex.collectionIndex, dialIndex.interfaceIndex, false);
        if( const auto graph = std::dynamic_pointer_cast<const CompositeDial>(interface->getDial().dialPtr);
            graph != nullptr and not graph->getOutputs().empty() ){
          static const DialResponseSupervisor variableSupervisor;
          auto responses = std::make_shared<CompositeResponses>(graph);
          for( std::size_t iOutput = 0; iOutput < graph->getOutputs().size(); ++iOutput ){
            const auto& output = graph->getOutputs()[iOutput];
            auto projection = std::make_shared<DialInterface>();
            projection->setDial(DialBaseObject(std::make_unique<CompositeOutputDial>(responses, iOutput)));
            projection->setInputBufferRef(interface->getInputBufferRef());
            projection->setResponseSupervisorRef(output.variable.empty() ? interface->getResponseSupervisorRef()
                                                                         : &variableSupervisor);
            addResponse(*projection, output.variable, DialCollection::VariableResponseMode::toEnum(output.mode));
            cacheEntry.boundDialInterfaces.push_back(std::move(projection));
          }
          continue;
        }
        auto bound = boundInterfaces.find(dialIndex.collectionIndex);
        if( bound != boundInterfaces.end() ){
          // Child interfaces are needed only while binding. Composite nodes
          // retain their dials, supervisors and input mappings directly.
          cacheEntry.boundDialInterfaces.emplace_back(bound->second);
        }
        const auto& collection = dialCollectionList_.at(dialIndex.collectionIndex);
        addResponse(*interface, collection.getApplyToVariable(), collection.getVariableResponseMode());
      }
      cacheEntry.variableResponses = std::move(variableResponses);
      // Release consumed index buffers while constructing the final cache.
      std::vector<DialIndexCacheEntry>().swap(indexCache.dials);
    }
    std::vector<IndexedCacheEntry>().swap(sampleIndexCache);
  }

  size_t responseCount{0};
  for( const auto& entry : _cache_ ){ responseCount += entry.dialResponseCacheList.size(); }
  LogInfo << "Reference cache has been setup: " << _cache_.size() << " events, "
          << responseCount << " responses (" << sizeof(DialResponseCache)
          << " bytes/response), " << getCacheMemorySize() << " bytes in cache buffers. RAM: "
          << GundamUtils::getProcessMemoryUsageSummary() << std::endl;
}
void EventDialCache::allocateCacheEntries( size_t nEvent_, size_t nDialsMaxPerEvent_) {
    _indexedCache_.resize(
        _indexedCache_.size() + nEvent_,
        {{std::size_t(-1),std::size_t(-1)},
         std::vector<DialIndexCacheEntry>(nDialsMaxPerEvent_,
                                          {std::size_t(-1),std::size_t(-1)})} );
}
void EventDialCache::shrinkIndexedCache(){
  _indexedCache_.resize(_fillIndex_+1);
  _indexedCache_.shrink_to_fit();
}
void EventDialCache::fillCacheEntries(const SampleSet& sampleSet_){
  _fillIndex_ = 0;
  allocateCacheEntries( sampleSet_.getNbOfEvents(), 0 );
  for( size_t iSample = 0 ; iSample < sampleSet_.getSampleList().size() ; iSample++ ){
    for( size_t iEvent = 0 ; iEvent < sampleSet_.getSampleList()[iSample].getEventList().size() ; iEvent++ ){
      auto* entry = fetchNextCacheEntry();
      entry->event.sampleIndex = iSample;
      entry->event.eventIndex = iEvent;
    }
  }
}

EventDialCache::IndexedCacheEntry* EventDialCache::fetchNextCacheEntry(){
  // Warning warning Will Robinson!
  // This only works IFF the indexed cache is not resized.
  LogThrowIf(_fillIndex_ >= _indexedCache_.size());
  return &_indexedCache_[_fillIndex_++];
}


void EventDialCache::reweightEntry( EventDialCache::CacheEntry& entry_){
  // storing the reweight factor in a temporary buffer
  // this allows to perform capping of the value
  double tempReweight{1};

  // Evaluate weight dials in their original order, skipping variable dials.
  auto current = entry_.dialResponseCacheList.begin();
  const auto multiplyUntil = [&](auto end_){
    for( ; current != end_; ++current ){ tempReweight *= current->getResponse(); }
  };
  if( entry_.variableResponses != nullptr ){
    for( auto index : entry_.variableResponses->dialIndices ){
      multiplyUntil(entry_.dialResponseCacheList.begin() + index);
      ++current;
    }
  }
  multiplyUntil(entry_.dialResponseCacheList.end());

  // applying event weight cap if defined
  _globalEventReweightCap_.process( tempReweight );

  entry_.event->getWeights().resetCurrentWeight(); // reset to the base weight
  entry_.event->getWeights().current *= tempReweight; // apply the reweight factor
}

void EventDialCache::applyVariableResponses(CacheEntry& entry_){
  if( entry_.variableResponses == nullptr ){ return; }
  for( const auto& target : entry_.variableResponses->targets ){
    double value = target.overrideDial == std::size_t(-1) ? target.referenceValue
        : entry_.dialResponseCacheList[target.overrideDial].getResponse();
    for( auto index : target.multiplyDials ){ value *= entry_.dialResponseCacheList[index].getResponse(); }
    for( auto index : target.addDials ){ value += entry_.dialResponseCacheList[index].getResponse(); }
    // Dial responses are continuous values, including when the source branch was integral.
    entry_.event->getVariables().getVarList()[target.variableIndex].set(value);
  }
}
