//
// Created by Nadrino on 19/10/2024.
//

#include "Histogram.h"
#include "BinSet.h"
#include "GundamGlobals.h"
#include "GundamAlmostEqual.h"

#include "GenericToolbox.Thread.h"
#include "Logger.h"

#include "TRandom3.h"

#include <unordered_set>
#include <stdexcept>



void Histogram::build(const ConfigReader& binningConfig_){
  clearSnapshot();

  BinSet binning;
  binning.configure( binningConfig_ );

  _outsideBinContent_ = BinContent();
  _outsideContributionList_.clear();
  _responseWorkers_.clear();
  nBins = int( binning.getBinList().size() );
  binContentList.resize( nBins );
  binContextList.resize( nBins );

  _boundBinning_.clear();
  _boundVariableNames_.clear();
  _binning_ = {invalidBinningId, std::make_shared<const Binning>(std::move(binning.getBinList()))};
  for( int iBin = 0; iBin < nBins; ++iBin ){
    binContextList[iBin]._bin_ = { _binning_.bins, &_binning_.bins->at(iBin) };
  }
}
void Histogram::registerBinning(BinningManager& manager_){
  _binning_ = manager_.registerBinning(_binning_.bins);
  for( int iBin = 0; iBin < nBins; ++iBin ){
    binContextList[iBin]._bin_ = { _binning_.bins, &_binning_.bins->at(iBin) };
  }
}
void Histogram::bindBinning(const std::vector<std::string>& variableNames_){
  if( _boundVariableNames_ == variableNames_ ){ return; }
  auto bins = bindBinningVariables(getBinning(), variableNames_);
  _boundVariableNames_ = variableNames_;
  _boundBinning_ = std::move(bins);
}
void Histogram::copySnapshotFrom(const Histogram& source_){
  binContentList = source_.binContentList;
  _outsideBinContent_ = source_._outsideBinContent_;
  for( auto& bin : binContextList ){
    std::vector<Event*>().swap(bin.eventPtrList);
    std::vector<EventContribution>().swap(bin.eventContributionList);
  }
  std::vector<EventContribution>().swap(_outsideContributionList_);
  std::vector<ResponseWorker>().swap(_responseWorkers_);
  _isSnapshot_ = true;
}
void Histogram::configureBinningResponse(const ConfigReader& config_){
  _binningResponse_.setConfig(config_);
  _binningResponse_.configure();
  _binningResponse_.build(getBinning());
}
BinningResponse::EventResponse Histogram::evaluateEventBinningResponse(const Event& event_) const{
  if( isBinningResponseEnabled() ){
    BinningResponse::EvaluationBuffer buffer;
    _binningResponse_.prepareEvaluation(event_.getVariables(), buffer);
    _binningResponse_.evaluate(event_.getVariables(), buffer);
    return std::move(buffer.response);
  }
  BinningResponse::EventResponse response;
  int index = findBinIndex(event_);
  if( index >= 0 ){
    BinningResponse::BinFraction fraction;
    fraction.binIndex = index;
    fraction.fraction = 1;
    response.binFractions.emplace_back(fraction);
    response.outsideFraction = 0;
  }
  return response;
}
std::vector<BinningResponse::BinFraction> Histogram::evaluateBinningResponse(const Event& event_) const{
  return evaluateEventBinningResponse(event_).binFractions;
}
std::vector<Histogram::EventContribution>& Histogram::getContributionList(int binIndex_){
  return binIndex_ == nBins ? _outsideContributionList_ : binContextList[binIndex_].eventContributionList;
}
void Histogram::fillBinContent(const std::vector<EventContribution>& contributions_, BinContent& content_){
  content_.sumWeights = 0;
  content_.sqrtSumSqWeights = 0;
  for( const auto& contribution : contributions_ ){
    double weight = contribution.eventPtr->getEventWeight() * contribution.fraction;
    content_.sumWeights += weight;
    content_.sqrtSumSqWeights += weight * weight;
  }
  content_.sqrtSumSqWeights = std::sqrt(content_.sqrtSumSqWeights);
}
int Histogram::findBinIndex(const Event& event_, int previousBinIndex_) const{
  const auto& bins = _boundBinning_.empty() ? getBinning() : _boundBinning_;
  // BinSet rejects overlapping bins, so a valid previous bin is unambiguous.
  if( previousBinIndex_ >= 0 and size_t(previousBinIndex_) < bins.size() ){
    const auto& bin = bins[previousBinIndex_];
    if( event_.getVariables().isInBin(bin) ){ return bin.getIndex(); }
  }
  const int position = event_.getVariables().findBinIndex(bins);
  return position == -1 ? -1 : bins[position].getIndex();
}
void Histogram::throwEventMcError(){
  if( isBinningResponseEnabled() ){
    std::unordered_set<Event*> events;
    for( int iBin = 0 ; iBin <= nBins ; ++iBin ){
      for( const auto& contribution : getContributionList(iBin) ){
        if( events.insert(contribution.eventPtr).second ){
          contribution.eventPtr->getWeights().current *= double(gRandom->Poisson(1));
        }
      }
    }
    refillHistogram();
    return;
  }

  // event by event poisson throw -> takes into account the finite amount of stat in MC

  for( auto [binContent, binContext] : loop() ){
    binContent.sumWeights = 0;
    binContent.sqrtSumSqWeights = 0;
    for (auto *eventPtr: binContext.eventPtrList) {
      // gRandom->Poisson(1) -> returns an INT -> can be 0
      eventPtr->getWeights().current = (double(gRandom->Poisson(1)) * eventPtr->getEventWeight());

      double weight{eventPtr->getEventWeight()};
      binContent.sumWeights += weight;
      binContent.sqrtSumSqWeights += weight * weight;
    }

    binContent.sqrtSumSqWeights = sqrt(binContent.sqrtSumSqWeights);
  }

}
void Histogram::throwStatError(bool useGaussThrow_){
  /*
   * This is to convert "Asimov" histogram to toy-experiment (pseudo-data), i.e. with statistical fluctuations
   * */
  double nCounts;

  for( auto [binContent, binContext] : loop() ){
    if( binContent.sumWeights == 0 ){
      // this should not happen.
      continue;
    }

    if( not useGaussThrow_ ){
      nCounts = double( gRandom->Poisson( binContent.sumWeights ) );
    }
    else{
      nCounts = double( std::max(
          int( gRandom->Gaus(binContent.sumWeights, std::sqrt(binContent.sumWeights)) )
          , 0 // if the throw is negative, cap it to 0
      ) );
    }
    if( not isBinningResponseEnabled() ){
      // With exclusive bins, back propagation on event weight is possible
      // keep event weights consistent with the thrown contents.
      for( auto* eventPtr : binContext.eventPtrList ){
        eventPtr->getWeights().current *= nCounts / binContent.sumWeights;
      }
    }
    // With a binning response, events contribute to several bins: independent
    // data throws live only in the histogram and are overwritten by a refill.
    binContent.sumWeights = nCounts;
  }
}

void Histogram::updateBinEventLists(std::vector<Event>& eventList_, GenericToolbox::ParallelWorker& threadPool_, bool updateBinIndices_){
  if( not isBinningResponseEnabled() ){
    if( updateBinIndices_ ){
      threadPool_.runJob([&](int iThread_){
        auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(iThread_, threadPool_.getNbThreads(), eventList_.size());
        for( size_t iEvent = bounds.beginIndex ; iEvent < bounds.endIndex ; ++iEvent ){
          auto& event = eventList_[iEvent];
          event.getIndices().bin = findBinIndex(event, event.getIndices().bin);
        }
      });
    }
    threadPool_.runJob([&](int iThread_){ updateBinEventList(eventList_, iThread_, threadPool_.getNbThreads()); });
    return;
  }
  if( eventList_.empty() ){
    _outsideContributionList_.clear();
    for( auto& context : binContextList ){
      context.eventPtrList.clear();
      context.eventContributionList.clear();
    }
    return;
  }

  _responseWorkers_.resize(threadPool_.getNbThreads());
  for( auto& worker : _responseWorkers_ ){
    _binningResponse_.prepareEvaluation(eventList_.front().getVariables(), worker.evaluationBuffer);
    worker.contributions.clear();
    worker.contributionOffsets.assign(nBins + 1, 0);
    worker.eventOffsets.assign(nBins, 0);
  }

  threadPool_.runJob([&](int iThread_){
    auto& worker = _responseWorkers_[iThread_];
    auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(iThread_, threadPool_.getNbThreads(), eventList_.size());
    auto evaluateEvents = [&](const auto& evaluateResponse_){
      for( size_t iEvent = bounds.beginIndex ; iEvent < bounds.endIndex ; ++iEvent ){
        auto& event = eventList_[iEvent];
        if( updateBinIndices_ ){ event.getIndices().bin = findBinIndex(event, event.getIndices().bin); }
        if( event.getIndices().bin >= 0 ){ ++worker.eventOffsets[event.getIndices().bin]; }
        evaluateResponse_(event.getVariables(), worker.evaluationBuffer);
        for( const auto& fraction : worker.evaluationBuffer.response.binFractions ){
          IndexedContribution contribution;
          contribution.binIndex = fraction.binIndex;
          contribution.contribution.eventPtr = &event;
          contribution.contribution.fraction = fraction.fraction;
          worker.contributions.emplace_back(contribution);
          ++worker.contributionOffsets[fraction.binIndex];
        }
        if( worker.evaluationBuffer.response.outsideFraction > 0 ){
          IndexedContribution contribution;
          contribution.binIndex = nBins;
          contribution.contribution.eventPtr = &event;
          contribution.contribution.fraction = worker.evaluationBuffer.response.outsideFraction;
          worker.contributions.emplace_back(contribution);
          ++worker.contributionOffsets[nBins];
        }
      }
    };
    if( _binningResponse_.hasRelativeWidths() ){
      evaluateEvents([&](const VariableCollection& variables_, BinningResponse::EvaluationBuffer& buffer_){
        _binningResponse_.evaluateRelative(variables_, buffer_);
      });
    }
    else{
      evaluateEvents([&](const VariableCollection& variables_, BinningResponse::EvaluationBuffer& buffer_){
        _binningResponse_.evaluateAbsolute(variables_, buffer_);
      });
    }
  });

  for( int iBin = 0 ; iBin <= nBins ; ++iBin ){
    size_t nContributions{0};
    size_t nEvents{0};
    for( auto& worker : _responseWorkers_ ){
      size_t contributionCount = worker.contributionOffsets[iBin];
      worker.contributionOffsets[iBin] = nContributions;
      nContributions += contributionCount;
      if( iBin < nBins ){
        size_t eventCount = worker.eventOffsets[iBin];
        worker.eventOffsets[iBin] = nEvents;
        nEvents += eventCount;
      }
    }
    getContributionList(iBin).resize(nContributions);
    if( iBin < nBins ){ binContextList[iBin].eventPtrList.resize(nEvents); }
  }

  threadPool_.runJob([&](int iThread_){
    auto& worker = _responseWorkers_[iThread_];
    for( const auto& contribution : worker.contributions ){
      int iBin = contribution.binIndex;
      getContributionList(iBin)[worker.contributionOffsets[iBin]++] = contribution.contribution;
    }
    auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(iThread_, threadPool_.getNbThreads(), eventList_.size());
    for( size_t iEvent = bounds.beginIndex ; iEvent < bounds.endIndex ; ++iEvent ){
      auto& event = eventList_[iEvent];
      int iBin = event.getIndices().bin;
      if( iBin >= 0 ){ binContextList[iBin].eventPtrList[worker.eventOffsets[iBin]++] = &event; }
    }
  });
}

void Histogram::updateBinEventList(std::vector<Event>& eventList_, int iThread_, int nThreads_) {

  auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      iThread_, nThreads_ == -1 ? GundamGlobals::getNbCpuThreads() : nThreads_, getNbBins() + int(isBinningResponseEnabled())
  );

  for( int iBin = bounds.beginIndex ; iBin < bounds.endIndex ; iBin++ ){
    getContributionList(iBin).clear();
    if( iBin < nBins ){ getBinContextList()[iBin].eventPtrList.clear(); }
  }
  if( bounds.beginIndex == bounds.endIndex ){ return; }

  // Scan the events once per worker, rather than twice per bin. Each bin list
  // has a single writer and retains its capacity and event order across calls.
  BinningResponse::EvaluationBuffer buffer;
  if( isBinningResponseEnabled() and not eventList_.empty() ){
    _binningResponse_.prepareEvaluation(eventList_.front().getVariables(), buffer);
  }
  auto indexEvents = [&](const auto& evaluateResponse_){
    for( auto& event : eventList_ ){
      if( isBinningResponseEnabled() ){
        evaluateResponse_(event.getVariables(), buffer);
        for( const auto& fraction : buffer.response.binFractions ){
          if( fraction.binIndex < bounds.beginIndex or fraction.binIndex >= bounds.endIndex ){ continue; }
          EventContribution contribution;
          contribution.eventPtr = &event;
          contribution.fraction = fraction.fraction;
          getBinContextList()[fraction.binIndex].eventContributionList.emplace_back(contribution);
        }
        if( nBins >= bounds.beginIndex and nBins < bounds.endIndex and buffer.response.outsideFraction > 0 ){
          EventContribution contribution;
          contribution.eventPtr = &event;
          contribution.fraction = buffer.response.outsideFraction;
          _outsideContributionList_.emplace_back(contribution);
        }
      }
      int iBin = event.getIndices().bin;
      if( iBin >= bounds.beginIndex and iBin < bounds.endIndex ){
        getBinContextList()[iBin].eventPtrList.emplace_back(&event);
      }
    }
  };
  if( _binningResponse_.hasRelativeWidths() ){
    indexEvents([&](const VariableCollection& variables_, BinningResponse::EvaluationBuffer& buffer_){
      _binningResponse_.evaluateRelative(variables_, buffer_);
    });
  }
  else{
    indexEvents([&](const VariableCollection& variables_, BinningResponse::EvaluationBuffer& buffer_){
      _binningResponse_.evaluateAbsolute(variables_, buffer_);
    });
  }
}
void Histogram::refillHistogram(int iThread_){
  if( _isSnapshot_ ){ return; }

  auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      iThread_, GundamGlobals::getNbCpuThreads(), getNbBins() + int(isBinningResponseEnabled())
  );

  if( isBinningResponseEnabled() and nBins >= bounds.beginIndex and nBins < bounds.endIndex ){
    fillBinContent(_outsideContributionList_, _outsideBinContent_);
  }
  if( bounds.beginIndex >= nBins ){ return; }
  bounds.endIndex = std::min(bounds.endIndex, nBins);

  // avoid using [] operator for each access. Use the memory address directly
  double weightBuffer;

  for( auto [binContent, binContext] : loop(bounds.beginIndex, bounds.endIndex) ){

    // reset
    binContent.sumWeights = 0;
    binContent.sqrtSumSqWeights = 0;
    if( isBinningResponseEnabled() ){
      fillBinContent(binContext.eventContributionList, binContent);
      continue;
    }
    for( auto *eventPtr: binContext.eventPtrList ){
      weightBuffer = eventPtr->getEventWeight();
      binContent.sumWeights += weightBuffer;
      binContent.sqrtSumSqWeights += weightBuffer * weightBuffer;
    }

    binContent.sqrtSumSqWeights = std::sqrt(binContent.sqrtSumSqWeights);

  }

}

void Histogram::validateGradientVariable(const std::string& name_) const{
  for( const auto& context : binContextList ){
    if( context.getBin().isVariableSet(name_) ){
      if( not isBinningResponseEnabled() ){
        throw std::runtime_error("Observable gradient requires bin smoothing for variable " + name_);
      }
      _binningResponse_.validateGradientVariable(name_);
    }
  }
}
