#include "BinningManager.h"

#include <algorithm>
#include "GenericToolbox.Utils.h"

BinningReference BinningManager::registerBinning(std::shared_ptr<const Binning> bins_){
  auto hash = bins_->size();
  for( const auto& bin : *bins_ ){
    hash ^= bin.getMembershipHash() + 0x9e3779b9 + (hash << 6) + (hash >> 2);
  }

  const auto candidates = _idsByHash_.equal_range(hash);
  for( auto candidate = candidates.first; candidate != candidates.second; ++candidate ){
    const auto id = candidate->second;
    const auto& known = _binnings_[id];
    if( std::equal(bins_->begin(), bins_->end(), known->begin(), known->end(),
                  [](const Bin& left_, const Bin& right_){ return left_.hasSameMembership(right_); }) ){
      return {id, known};
    }
  }

  const auto id = _binnings_.size();
  _binnings_.emplace_back(std::move(bins_));
  _idsByHash_.emplace(hash, id);
  return {id, _binnings_.back()};
}

Binning bindBinningVariables(const Binning& bins_, const std::vector<std::string>& variableNames_){
  auto bins = bins_;
  for( auto& bin : bins ){
    for( auto& edge : bin.getEdgesList() ){
      edge.varIndexCache = GenericToolbox::findElementIndex(edge.varName, variableNames_);
    }
  }
  return bins;
}
