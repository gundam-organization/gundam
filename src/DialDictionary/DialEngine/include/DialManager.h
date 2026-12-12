//
// Created by Nadrino on 07/03/2025.
//

#ifndef DIALMANAGER_H
#define DIALMANAGER_H

#include "ParametersManager.h"
#include "DialCollection.h"

#include "ConfigUtils.h"

#include <set>
#include <vector>

#include "GenericToolbox.Time.h"

class DialManager : public JsonBaseClass {

protected:
  void configureImpl() override;
  void initializeImpl() override;

public:
  DialManager() = default;

  // setters
  void setParametersManager(ParametersManager* parameterManagerPtr_){
    _parametersManagerPtr_ = parameterManagerPtr_;
    for( auto& collection : _dialCollectionList_ ){
      collection.setParameterSetList(&_parametersManagerPtr_->getParameterSetsList());
    }
  }

  void setExternallyPropagatedParameters(const std::set<std::pair<int, int>>& indices_){ _externallyPropagatedParameters_ = indices_; }

  // const getters
  [[nodiscard]] auto& getDialCollectionList() const{ return _dialCollectionList_; }

  // mutable getters
  auto& getDialCollectionList(){ return _dialCollectionList_; }

  // main methods
  void shrinkDialContainers();
  // Reset event interfaces and stateful factories while retaining static definitions.
  void clearEventByEventDials();
  void invalidateInputBuffers();
  void updateDialState();
  void printSummaryTable() const;
  auto& getUpdateTimer() const {return _updateTimer_;}

private:
  std::set<std::pair<int, int>> _externallyPropagatedParameters_;
  ParametersManager* _parametersManagerPtr_{nullptr};
  std::vector<DialCollection> _dialCollectionList_;
  GenericToolbox::Time::AveragedTimer<10> _updateTimer_;
};



#endif //DIALMANAGER_H
