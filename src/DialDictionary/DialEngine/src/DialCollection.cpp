//
// Created by Adrien Blanchet on 29/11/2022.
//

#include "DialCollection.h"

#include "TabulatedDialFactory.h"
#include "KrigedDialFactory.h"
#include "ExternalWeightDialFactory.h"
#include "CompositeDial.h"

#include "RootFormula.h"
#include "Shift.h"
#include "RootGraph.h"
#include "Graph.h"
#include "Norm.h"
#include "MonotonicSpline.h"
#include "CompactSpline.h"
#include "UniformSpline.h"
#include "GeneralSpline.h"
#include "RootSpline.h"
#include "Bilinear.h"
#include "Bicubic.h"
#include "CompiledLibDial.h"

#include "DialUtils.h"
#include "GundamGlobals.h"

#include "Logger.h"

#include <TBranch.h>
#include <TClass.h>
#include <TLeaf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <typeinfo>

void DialCollection::prepareConfig(ConfigReader &config_){
  config_.clearFields();
  config_.defineFields({
      {"name"},
      {"isEnabled"},
      {"applyOnDataSets"},
      {"dialInputList"},
      {"printDialSummary", {"printDialsSummary"}},
      {"dialType", {"type", "dialsType"}},
      {"options", {"dialSubType", "dialConfig"}},
      {"dialBranchData", {"dialLeafName", "treeExpression"}},
      {"minDialResponse", {"minimumSplineResponse"}},
      {"maxDialResponse"},
      {"dialResponseLimits"},
      {"enableResponseSmoothing"},
      {"dialResponseSmoothingWidth"},
      {"useMirrorDial"},
      {"mirrorLowEdge"},
      {"mirrorHighEdge"},
      {"allowDialExtrapolation"},
      {"applyCondition"},
      {"applyToVariable"},
      {"variableResponseMode"},
      {"definitionRange"},
      {"knotResponseLimits"},
      {"mirrorDefinitionRange"},
      {"applyConditions"},
      {"parametersBinningPath"},
      {"binning", {"binningFilePath"}},
      {"binnedDialsPath"},
      {"dialsFilePath"},
      {"dialsList"},
      {"dialsTreePath"},
      {"dialsBranch"},
      {"dialsBinningDefinition"},
      {"dialsDefinitions"},
      {"tableConfig"},
      {FieldFlag::DEPRECATED, "parameterLimits", "\"parameterLimits\" should be set in the parameter definition section. Not the dial definition. Support has been removed."},
    });
  config_.checkConfiguration();
}
DialInputBuffer::ParameterReference DialCollection::resolveParameterInput(const JsonType& input_) const{
  DialInputBuffer::ParameterReference reference;
  reference.parSetIndex = _supervisedParameterSetIndex_;
  if( input_.contains("parameterSetName") ){
    const auto name = input_.at("parameterSetName").get<std::string>();
    reference.parSetIndex = -1;
    for( size_t iSet = 0; iSet < _parameterSetListPtr_->size(); ++iSet ){
      if( _parameterSetListPtr_->at(iSet).getName() != name ){ continue; }
      LogThrowIf(reference.parSetIndex >= 0, "Ambiguous dial input parameterSetName: " << name);
      reference.parSetIndex = int(iSet);
    }
    LogThrowIf(reference.parSetIndex < 0, "Unknown dial input parameterSetName: " << name);
  }
  LogThrowIf(reference.parSetIndex < 0, "Dial input requires parameterSetName without an enclosing parameter set");
  auto& set = _parameterSetListPtr_->at(reference.parSetIndex);
  if( input_.contains("parameterIndex") ){
    const auto& index = input_.at("parameterIndex");
    LogThrowIf(not index.is_number_integer() or index < 0 or index >= set.getParameterList().size(),
               "Dial input: parameterIndex outside parameter set " << set.getName());
    reference.parIndex = index.get<int>();
  }
  else{
    const auto key = input_.contains("parameterName") ? "parameterName" : "name";
    const auto name = GenericToolbox::Json::fetchValue<std::string>(input_, key);
    const auto* parameter = set.getParameterPtr(name);
    LogThrowIf(parameter == nullptr, "Could not find parameter: " << name << " in " << set.getName());
    reference.parIndex = parameter->getParameterIndex();
  }
  return reference;
}

void DialCollection::prepareCompositeInputs(ConfigReader& config_){
  prepareConfig(config_);
  LogThrowIf(config_.hasField("dialInputList"),
             "Composite: declare parameterName or parameterIndex in nodes, without an outer dialInputList");
  auto options = config_.fetchValue<ConfigReader>("options");
  options.defineFields({{"nodes"}, {"output"}, {"outputs"}});
  options.checkConfiguration();
  auto nodes = options.fetchValue<ConfigReader>("nodes");
  JsonType normalizedNodes = JsonType::array();
  JsonType parameters = JsonType::array();
  // Infer a stable, deduplicated buffer layout for cache invalidation. Nested
  // graphs expose their inferred dependencies to their enclosing graph.
  for( auto node : nodes.loop() ){
    prepareConfig(node);
    if( node.fetchValue<DialType>("dialType") == DialType::Composite ){
      prepareCompositeInputs(node);
    }
    auto inputs = node.fetchValue<JsonType>("dialInputList");
    LogThrowIf(not inputs.is_array(), "Composite node dialInputList must be a list");
    for( auto& input : inputs ){
      LogThrowIf(input.contains("inputIndex"),
                 "Composite: inputIndex has been removed; use parameterName or parameterIndex");
      const int sources = int(input.contains("parameterName")) + int(input.contains("parameterIndex"))
                          + int(input.contains("dialResponse")) + int(input.contains("eventVariable"));
      LogThrowIf(sources != 1,
                 "Composite input: specify exactly one of parameterName, parameterIndex, dialResponse and eventVariable");
      if( input.contains("dialResponse") or input.contains("eventVariable") ){
        LogThrowIf(input.contains("parameterSetName"), "parameterSetName requires a parameter input");
        continue;
      }
      const auto resolved = resolveParameterInput(input);
      JsonType reference = {{"parameterIndex", resolved.parIndex}};
      if( resolved.parSetIndex != _supervisedParameterSetIndex_ ){
        reference["parameterSetName"] = _parameterSetListPtr_->at(resolved.parSetIndex).getName();
      }
      if( std::find(parameters.begin(), parameters.end(), reference) == parameters.end() ){
        parameters.emplace_back(std::move(reference));
      }
    }
    normalizedNodes.emplace_back(node.getConfig());
  }
  options.getConfig()["nodes"] = std::move(normalizedNodes);
  config_.getConfig()[config_.getConfigEntry("options").first] = options.getConfig();
  config_.getConfig()["dialInputList"] = std::move(parameters);
}

void DialCollection::configureImpl() {
  _binning_ = {};
  _dialIndicesByBin_.clear();
  prepareConfig(_config_);

  _config_.fillValue(_dataSetNameList_, "applyOnDataSets");
  _config_.fillValue(_isEnabled_, "isEnabled");
  if( not _isEnabled_ ){ return; }

  if( not _isCompositeNode_ and _config_.fetchValue<DialType>("dialType", DialType::Unset) == DialType::Composite ){
    prepareCompositeInputs(_config_);
  }

  LogThrowIf(_supervisedParameterSetIndex_ < 0 and not _config_.hasField("dialInputList"),
             "A manager-level dial requires explicit inputs in dialInputList");
  LogThrowIf(_supervisedParameterSetIndex_ < 0 and _config_.hasField("parametersBinningPath"),
             "parametersBinningPath requires an enclosing parameter set");

  readVariableResponseConfig(_config_);

  // Dials are directly defined with a binning file?
  if     ( initializeNormDialsWithParBinning() ){}
  else if( initializeDialsWithDefinition() ){}
  else {
    LogWarning << std::endl << "No valid definition for DialCollection. Disabling." << std::endl;
    _isEnabled_ = false;
  }

  // if "dialInputList" is not present, it will be setup during the initialize sequence.
  if( _config_.hasField("dialInputList") ){
    auto dialInputList = _config_.fetchValue<ConfigReader>("dialInputList");

    LogThrowIf(not dialInputList.getConfig().is_array(), "dialInputList must be a list");

    _dialInputBufferList_.emplace_back();
    _dialInputBufferList_.back().setParSetRef( _parameterSetListPtr_ );

    auto formulaDefinition = std::make_shared<EventFormula::Definition>();

    // add the ref of each selected parameter
    int nextParameterSlot = 0;
    for( const auto& dialInput : dialInputList.getConfig() ){
      const bool responseInput = _isCompositeNode_ and dialInput.contains("dialResponse");
      LogThrowIf(dialInput.contains("parameterSetName")
                 and (responseInput or dialInput.contains("eventVariable")),
                 "parameterSetName requires a parameter input");
      EventFormula::Input source;
      if( _dialType_ == DialType::Formula ){
        const int sourceCount = int(dialInput.contains("parameterName")) + int(dialInput.contains("parameterIndex"))
                                + int(dialInput.contains("eventVariable")) + int(responseInput);
        LogThrowIf(sourceCount != 1,
                   "Formula input must specify exactly one of parameterName, parameterIndex and eventVariable");
      }
      if( GenericToolbox::Json::doKeyExist(dialInput, "eventVariable") ){
        LogThrowIf(_dialType_ != DialType::Formula, "eventVariable inputs are only supported by Formula dials");
        auto name = GenericToolbox::Json::fetchValue<std::string>(dialInput, "eventVariable");
        name = GenericToolbox::trimString(name, " ");
        if( name.size() >= 2 and name.front() == '[' and name.back() == ']' ){
          name = name.substr(1, name.size() - 2);
        }
        LogThrowIf(name.empty(), "Formula eventVariable must not be empty");
        GenericToolbox::addIfNotInVector(name, formulaDefinition->eventVariables);
        source.eventIndex = GenericToolbox::findElementIndex(name, formulaDefinition->eventVariables);
        formulaDefinition->inputs.emplace_back(source);
        continue;
      }
      // Upstream responses occupy slots in the composite evaluation buffer.
      source.parameterIndex = nextParameterSlot++;
      formulaDefinition->inputs.emplace_back(source);
      if( not responseInput ){
        _dialInputBufferList_.back().addParameterReference(resolveParameterInput(dialInput));
      }
    }
    if( not formulaDefinition->eventVariables.empty() ){ _eventFormulaDefinition_ = std::move(formulaDefinition); }

  }

}
void DialCollection::initializeImpl() {
  LogThrowIf(_index_==-1, "Index not set.");
  if( not _isEnabled_ ){ return; }

  for( auto& collectionData : _dialCollectionData_ ){
    if( auto* externalWeight = dynamic_cast<ExternalWeightDialFactory*>(collectionData.get()) ){
      externalWeight->initialize();
    }
  }

  this->deduplicateBinnedDials();
  this->setupDialInterfaceReferences();
}

// non-trivial getters
bool DialCollection::isDatasetValid(const std::string& datasetName_) const{
  if( _dataSetNameList_.empty() ){ return true; }

  auto datasetNameLowerCase = GenericToolbox::toLowerCase(datasetName_);
  bool matching = std::any_of( _dataSetNameList_.begin(), _dataSetNameList_.end(), [&](const std::string& datasetPattern){
    return GenericToolbox::isMatching(datasetNameLowerCase, GenericToolbox::toLowerCase(datasetPattern));
  });
  return matching;
}

std::string DialCollection::getTitle() const {

  auto* parPtr{this->getSupervisedParameter()};
  if( parPtr != nullptr ){ return parPtr->getFullTitle(); }

  auto* parSetPtr{this->getSupervisedParameterSet()};
  if( parSetPtr != nullptr ){ return parSetPtr->getName(); }

  return _config_.fetchValue("name", std::string("UnsetParameterSuperVision"));
}
std::string DialCollection::getSummary(bool shallow_) const{
  std::stringstream ss;
  ss << "DialCollection: ";
  ss << this->getTitle();
  if( _dialType_ != DialType::Unset ){ ss << " / " << _dialType_; }
  if( not _dialOptions_.empty() ){ ss << ":\"" << _dialOptions_ << "\""; }
  if( not _dialLeafName_.empty() ){ ss << " / dialBranchData:" << _dialLeafName_; }
  if( not _dialParameterValuesBranch_.empty() ){
    ss << " / dialBranchData:{parameterValuesTArray:" << _dialParameterValuesBranch_
       << ", weightValuesTArray:" << _dialResponsesBranch_ << "}";
  }
  if( not _applyToVariable_.empty() ){ ss << " / variable:" << _applyToVariable_ << " / mode:" << _variableResponseMode_; }
  if( _definitionRange_.hasBound() ){ ss << " / definitionRange:" << _definitionRange_; }
  if( _knotResponseLimits_.hasBound() ){ ss << " / knotResponseLimits:" << _knotResponseLimits_; }
  if( _mirrorDefinitionRange_.hasBound() ){ ss << " / mirrorDefinitionRange:" << _mirrorDefinitionRange_; }

  if( not shallow_ ){
    // print parameters
    for( auto& dialInterface : _dialInterfaceList_ ){
      if( not isEventByEvent() ){
        ss << std::endl << "  " << dialInterface.getSummary(shallow_);
      }
    }
  }

  return ss.str();
}

Parameter* DialCollection::getSupervisedParameter() const {
  auto* parSetPtr = this->getSupervisedParameterSet();
  if( parSetPtr == nullptr ) return nullptr;
  if( _supervisedParameterIndex_ < 0 ) return nullptr;
  if( _supervisedParameterIndex_ > parSetPtr->getParameterList().size() ) return nullptr;
  return &parSetPtr->getParameterList().at(_supervisedParameterIndex_);
}

ParameterSet* DialCollection::getSupervisedParameterSet() const{
  if( _supervisedParameterSetIndex_ < 0 ) return nullptr;
  if( _supervisedParameterSetIndex_ >= _parameterSetListPtr_->size() ) return nullptr;
  return &_parameterSetListPtr_->at(_supervisedParameterSetIndex_);
}

// core
namespace {
  bool isAffine(const std::vector<DialUtils::DialPoint>& points_, bool checkSlopes_){
    if( points_.size() < 2 or not (points_.back().x > points_.front().x) ){ return false; }
    const double slope = DialUtils::getSlope(points_.front(), points_.back());
    if( not std::isfinite(slope) ){ return false; }
    auto equal = [](double lhs_, double rhs_){
      return std::isfinite(lhs_) and std::isfinite(rhs_)
          and std::abs(lhs_ - rhs_) <= 64 * std::numeric_limits<double>::epsilon()
              * std::max(1.0, std::max(std::abs(lhs_), std::abs(rhs_)));
    };
    for( const auto& point : points_ ){
      if( not equal(point.y, points_.front().y + slope * (point.x - points_.front().x)) ){ return false; }
      if( checkSlopes_ and not equal(point.slope, slope) ){ return false; }
    }
    return true;
  }

  // Include all evaluation state, including the exact upper bound (which can
  // differ from the value reconstructed from a uniform grid's rounded step).
  template<typename T> bool appendSplineSignature(const DialBase& dial_, std::vector<double>& signature_){
    const auto* spline = dynamic_cast<const T*>(&dial_);
    if( spline == nullptr ){ return false; }
    signature_ = spline->getDialData();
    signature_.push_back(spline->getSplineBounds().min);
    signature_.push_back(spline->getSplineBounds().max);
    return true;
  }

  bool getDialSignature(const DialBase& dial_, std::vector<double>& signature_){
    if( appendSplineSignature<CompactSpline>(dial_, signature_)
        or appendSplineSignature<MonotonicSpline>(dial_, signature_)
        or appendSplineSignature<UniformSpline>(dial_, signature_)
        or appendSplineSignature<GeneralSpline>(dial_, signature_) ){ return true; }
    if( dynamic_cast<const Graph*>(&dial_) != nullptr ){
      signature_ = dial_.getDialData();
      return true;
    }
    if( const auto* shift = dynamic_cast<const Shift*>(&dial_) ){
      signature_ = {shift->getShiftValue()};
      return true;
    }
    return dynamic_cast<const Norm*>(&dial_) != nullptr;
  }

  size_t getDialSignatureHash(const DialBase& dial_, const std::vector<double>& signature_){
    std::uint64_t hash = typeid(dial_).hash_code();
    auto combineHash = [&](size_t value_){ hash ^= value_ + 0x9e3779b9 + (hash << 6) + (hash >> 2); };
    combineHash(std::hash<bool>{}(dial_.getAllowExtrapolation()));
    for( double value : signature_ ){ combineHash(std::hash<double>{}(value)); }
    // combineHash can leave similar low bits, which alone select a table slot.
    // MurmurHash3 fmix64 spreads changes across all bits to prevent clustering.
    // Its fixed odd multipliers were selected for mixing quality, not primality.
    // https://github.com/aappleby/smhasher/blob/master/src/MurmurHash3.cpp
    hash ^= hash >> 33;
    hash *= UINT64_C(0xff51afd7ed558ccd);
    hash ^= hash >> 33;
    hash *= UINT64_C(0xc4ceb9fe1a85ec53);
    hash ^= hash >> 33;
    // On a narrower size_t, fold the upper 32 bits before truncating the result.
    if( sizeof(size_t) < sizeof(hash) ){ hash ^= hash >> 32; }
    return static_cast<size_t>(hash);
  }

  bool matchesDialSignature(const DialBase& candidate_, const DialBase& dial_,
                            const std::vector<double>& signature_){
    if( typeid(candidate_) != typeid(dial_)
        or candidate_.getAllowExtrapolation() != dial_.getAllowExtrapolation() ){ return false; }
    std::vector<double> candidateSignature;
    return getDialSignature(candidate_, candidateSignature) and candidateSignature == signature_;
  }
}

void DialCollection::deduplicateBinnedDials(){
  if( isEventByEvent() or getBinning().empty() ){ return; }
  std::unordered_multimap<size_t, size_t> index;
  std::vector<double> signature;
  size_t reused{0};
  for( size_t iDial = 0; iDial < _dialInterfaceList_.size(); ++iDial ){
    auto& interface = _dialInterfaceList_[iDial];
    const auto* dial = interface.getDialBaseRef();
    signature.clear();
    if( dial == nullptr or not getDialSignature(*dial, signature) ){ continue; }
    const auto hash = getDialSignatureHash(*dial, signature);
    const auto matches = index.equal_range(hash);
    bool found{false};
    for( auto match = matches.first; match != matches.second; ++match ){
      const auto& candidate = _dialInterfaceList_[match->second];
      if( matchesDialSignature(*candidate.getDialBaseRef(), *dial, signature) ){
        interface.shareDial(candidate);
        ++reused;
        found = true;
        break;
      }
    }
    if( not found ){ index.emplace(hash, iDial); }
  }
  if( reused != 0 ){
    LogInfo << getTitle() << ": shared " << reused << " binned dial definitions; kept "
            << _dialInterfaceList_.size() << " bin interfaces." << std::endl;
  }
}

void DialCollection::growEventDialIndex(){
  // Power-of-two capacity permits masking; keep at least one empty slot so
  // unsuccessful lookups always terminate. Called under _eventDialMutex_.
  std::vector<EventDialIndexEntry> expanded(std::max(size_t(16), 2 * _eventDialIndex_.size()));
  for( const auto& entry : _eventDialIndex_ ){
    if( entry.interfaceIndex == size_t(-1) ){ continue; }
    size_t slot = entry.hash & (expanded.size() - 1);
    while( expanded[slot].interfaceIndex != size_t(-1) ){
      slot = (slot + 1) & (expanded.size() - 1);
    }
    expanded[slot] = entry;
  }
  _eventDialIndex_.swap(expanded);
}

size_t DialCollection::storeEventDial(std::unique_ptr<DialBase> dial_, bool* hasFiniteSignature_){
  LogThrowIf(dial_ == nullptr, "Cannot store a null event dial");
  std::vector<double> signature;
  // Interface sharing is only valid when every interface uses the same inputs
  // and response supervisor. ROOT splines and event-dependent factories stay unique.
  bool canShare = _dialInputBufferList_.size() == 1
      and _dialResponseSupervisorList_.size() == 1
      and getDialSignature(*dial_, signature);
  if( hasFiniteSignature_ != nullptr ){
    *hasFiniteSignature_ = canShare and std::all_of(signature.begin(), signature.end(),
        [](double value_){ return std::isfinite(value_); });
  }
  const size_t hash = getDialSignatureHash(*dial_, signature);

  std::unique_lock<std::mutex> lock(_eventDialMutex_);
  if( canShare and not _eventDialIndex_.empty() ){
    size_t slot = hash & (_eventDialIndex_.size() - 1);
    while( _eventDialIndex_[slot].interfaceIndex != size_t(-1) ){
      const auto& entry = _eventDialIndex_[slot];
      if( entry.hash == hash ){
        const auto* candidate = _dialInterfaceList_[entry.interfaceIndex].getDialBaseRef();
        if( matchesDialSignature(*candidate, *dial_, signature) ){
          ++_reusedEventDials_;
          return entry.interfaceIndex;
        }
      }
      slot = (slot + 1) & (_eventDialIndex_.size() - 1);
    }
  }
  if( canShare and _eventDialIndexSize_ >= _eventDialIndex_.size() * 3 / 4 ){
    growEventDialIndex();
  }
  const size_t index = getNextDialFreeSlot();
  if( _dialInterfaceList_.size() <= index ){ _dialInterfaceList_.resize(index + 1); }
  _dialInterfaceList_[index].getDial().dialPtr = std::move(dial_);
  if( canShare ){
    size_t slot = hash & (_eventDialIndex_.size() - 1);
    while( _eventDialIndex_[slot].interfaceIndex != size_t(-1) ){
      slot = (slot + 1) & (_eventDialIndex_.size() - 1);
    }
    _eventDialIndex_[slot] = {hash, index};
    ++_eventDialIndexSize_;
  }
  return index;
}

void DialCollection::resetForLoad(){
  if( not _dialCollectionData_.empty() ){
    // Factories may own event inputs, shared-memory buffers or external workers.
    // Recreate them rather than retaining state shared with a copied propagator.
    DialCollection fresh(_parameterSetListPtr_);
    fresh.setIndex(_index_);
    fresh.setSupervisedParameterSetIndex(_supervisedParameterSetIndex_);
    fresh.setSupervisedParameterIndex(_supervisedParameterIndex_);
    // Factory nodes must remain children when recreated for a new load.
    // Otherwise their response is also applied as an independent event weight.
    fresh.setIsCompositeNode(_isCompositeNode_);
    fresh.setCompositeParentIndex(_compositeParentIndex_);
    fresh.configure(_config_);
    *this = std::move(fresh);
    initialize();
  }
  else{
    if( isEventByEvent() ){ clear(); }
    // Also repairs references after copying the model propagator to data.
    if( isEnabled() ){ setupDialInterfaceReferences(); }
  }
  invalidateCachedInputBuffers();
}

void DialCollection::clear(){
  _dialInterfaceList_.clear();
  _dialInterfaceList_.shrink_to_fit();
  _dialFreeSlot_.setValue(0);
  std::vector<EventDialIndexEntry>().swap(_eventDialIndex_);
  _eventDialIndexSize_ = 0;
  _reusedEventDials_ = 0;
}

void DialCollection::resizeContainers(){
  if( _reusedEventDials_ != 0 ){
    LogInfo << getTitle() << ": reused " << _reusedEventDials_
            << " event dials; stored " << _dialFreeSlot_.getValue() << " interfaces." << std::endl;
  }
  std::vector<EventDialIndexEntry>().swap(_eventDialIndex_);
  _eventDialIndexSize_ = 0;
  _reusedEventDials_ = 0;
  LogDebugIf(GundamGlobals::isDebug()) << "Resizing containers of the dial collection \"" << this->getTitle() << "\" from "
                                       << _dialInterfaceList_.size() << " to " << _dialFreeSlot_.getValue() << std::endl;

  _dialInterfaceList_.resize(_dialFreeSlot_.getValue());
  _dialInterfaceList_.shrink_to_fit();
  this->setupDialInterfaceReferences();
}

void DialCollection::updateInputBuffers(){
  for( auto& inputBuffer : _dialInputBufferList_ ){ inputBuffer.update(); }
}

void DialCollection::setupDialInterfaceReferences(){
  // Infer the historical one-input-per-parameter layout for implicit dials.
  if( _dialInputBufferList_.empty() ){
    LogThrowIf(getSupervisedParameterSet() == nullptr, "Implicit dial inputs require an enclosing parameter set");
    if( _supervisedParameterIndex_ == -1 ){
      // one dial interface per parameter
      if (_dialInterfaceList_.size() != _parameterSetListPtr_->at(_supervisedParameterSetIndex_).getParameterList().size()) {
        LogError << "Nb of dial base don't match the number of parameters of the selected set: nDials="
                 << _dialInterfaceList_.size() << " != " << "nPars="
                 << _parameterSetListPtr_->at(_supervisedParameterSetIndex_).getParameterList().size()
                 << std::endl << "is the defined dial binning matching the number of parameters?" << std::endl;
        LogExit("Bad dial definition");
      }

      _dialInputBufferList_.resize(_dialInterfaceList_.size());
      for( int iDial = 0 ; iDial < int(_dialInterfaceList_.size()) ; iDial++ ){
        DialInputBuffer::ParameterReference p{};
        p.parSetIndex = _supervisedParameterSetIndex_;
        p.parIndex = iDial;
        _dialInputBufferList_[iDial].addParameterReference(p);
      }
    }
    else{
      // one parameter for every dial of the collection
      _dialInputBufferList_.resize(1);
      DialInputBuffer::ParameterReference p{};
      p.parSetIndex = _supervisedParameterSetIndex_;
      p.parIndex = _supervisedParameterIndex_;
      _dialInputBufferList_.back().addParameterReference(p);
    }
  }

  for( auto& inputBuffer : _dialInputBufferList_ ){ inputBuffer.setParSetRef( _parameterSetListPtr_ ); }

  if( _useMirrorDial_ ){
    for( auto& inputBuffer : _dialInputBufferList_ ){
      for( auto & inputParRef : inputBuffer.getInputParameterIndicesList() ){
        inputParRef.mirrorEdges.minValue = _mirrorLowEdge_;
        inputParRef.mirrorEdges.range = _mirrorRange_;
      }
    }
  }

  // initialize the input buffers
  for( auto& inputBuffer : _dialInputBufferList_ ){ inputBuffer.initialise(); }

  // Initializing dial interfaces:
  for( size_t iDial = 0 ; iDial < _dialInterfaceList_.size() ; iDial++ ){
    // Input buffers
    if( _dialInputBufferList_.size() == 1 ){
      _dialInterfaceList_[iDial].setInputBufferRef( &_dialInputBufferList_[0] );
    }
    else if( _dialInputBufferList_.size() == _dialInterfaceList_.size() ){
      _dialInterfaceList_[iDial].setInputBufferRef( &_dialInputBufferList_[iDial] );
    }
    else{
      LogThrow("DEV: size mismatch between input buffers and dial interfaces."
                   << std::endl << "interface = " << _dialInterfaceList_.size()
                   << std::endl << "input = " << _dialInputBufferList_.size()
      );
    }

    // Supervisor reference
    if( _dialResponseSupervisorList_.size() == 1 ){
      _dialInterfaceList_[iDial].setResponseSupervisorRef( &_dialResponseSupervisorList_[0] );
    }
    else if( _dialResponseSupervisorList_.size() == _dialInterfaceList_.size() ){
      _dialInterfaceList_[iDial].setResponseSupervisorRef( &_dialResponseSupervisorList_[iDial] );
    }
    else{
      LogThrow("DEV: size mismatch between response supervisors and dial interfaces."
                   << std::endl << "interface = " << _dialInterfaceList_.size()
                   << std::endl << "supervisor = " << _dialResponseSupervisorList_.size()
      );
    }
  }
  setupDialBinReferences();
}
void DialCollection::setupDialBinReferences(){
  const auto& bins = getBinning();
  if( bins.empty() ){ return; }
  if( _dialIndicesByBin_.empty() and bins.size() == 1 ){
    for( auto& interface : _dialInterfaceList_ ){ interface.setDialBinRef(&bins.front()); }
    return;
  }
  LogThrowIf(_dialIndicesByBin_.empty() and bins.size() != _dialInterfaceList_.size(),
             "Size mismatch between bins and dial interfaces in " << getTitle());
  for( size_t position = 0; position < bins.size(); ++position ){
    const int dialIndex = getDialIndexForBin(position);
    if( dialIndex >= 0 ){ _dialInterfaceList_.at(dialIndex).setDialBinRef(&bins[position]); }
  }
}
void DialCollection::registerBinning(BinningManager& manager_){
  auto bins = _binning_.bins;
  if( not bins ){
    bins = std::make_shared<const Binning>(std::move(_dialBinSet_.getBinList()));
  }
  _binning_ = manager_.registerBinning(std::move(bins));
  setupDialBinReferences();
}

// init protected
void DialCollection::readResponseSupervisorConfig(const ConfigReader& config_){
  // FieldFlag::DEPRECATED rejects configurations. Keep these keys readable
  // while warning users how to migrate them to the new response range.
  for( const auto& entry : {std::make_pair("minDialResponse", "min"),
                           std::make_pair("maxDialResponse", "max")} ){
    if( not config_.hasField(entry.first) ){ continue; }
    LogNotice << config_.getParentPath() << ": key \"" << config_.getConfigEntry(entry.first).first
               << "\" is deprecated. Use \"dialResponseLimits\" with \"" << entry.second << "\" instead. "
               << "Existing configurations remain supported." << std::endl;
  }
  GenericToolbox::Range limits;
  // Only final event weights are nonnegative by default. Variable responses
  // (including multipliers) and intermediate composite responses may be negative.
  limits.min = not _isCompositeNode_ and _applyToVariable_.empty()
      ? 0. : std::nan("unset");
  if( config_.hasField("dialResponseLimits") ){
    limits = config_.fetchValue<GenericToolbox::Range>("dialResponseLimits");
    for( const auto& entry : {std::make_pair("minDialResponse", limits.min),
                             std::make_pair("maxDialResponse", limits.max)} ){
      if( not config_.hasField(entry.first) ){ continue; }
      const double legacyLimit = config_.fetchValue<double>(entry.first);
      LogThrowIf(legacyLimit != entry.second and not (std::isnan(legacyLimit) and std::isnan(entry.second)),
                 "dialResponseLimits conflicts with " << entry.first);
    }
  }
  else{
    if( config_.hasField("minDialResponse") ){ limits.min = config_.fetchValue<double>("minDialResponse"); }
    if( config_.hasField("maxDialResponse") ){ limits.max = config_.fetchValue<double>("maxDialResponse"); }
  }
  LogThrowIf(limits.hasBothBounds() and limits.min > limits.max,
             "dialResponseLimits: min must not exceed max");

  const bool enableSmoothing = config_.hasField("enableResponseSmoothing")
      ? config_.fetchValue<bool>("enableResponseSmoothing") : false;
  GenericToolbox::Range widths;
  if( config_.hasField("dialResponseSmoothingWidth") ){
    const auto values = config_.fetchValue<JsonType>("dialResponseSmoothingWidth");
    auto readWidth = [](const JsonType& value_){
      LogThrowIf(not value_.is_number(), "dialResponseSmoothingWidth expects numeric widths");
      const double width = value_.get<double>();
      LogThrowIf(not std::isfinite(width) or width <= 0.,
                 "dialResponseSmoothingWidth must be finite and strictly positive. "
                 "Set enableResponseSmoothing to false to disable smoothing.");
      return width;
    };
    if( values.is_number() ){ widths.min = widths.max = readWidth(values); }
    else if( values.is_array() ){
      LogThrowIf(values.size() != 2, "dialResponseSmoothingWidth expects [lowerWidth, upperWidth]");
      // Unlike a limits range, widths must never be sorted by magnitude.
      widths.min = readWidth(values.at(0));
      widths.max = readWidth(values.at(1));
    }
    else{
      LogThrowIf(not values.is_object(), "dialResponseSmoothingWidth expects a scalar or a range");
      ConfigReader widthConfig(values);
      widthConfig.defineFields({{"min"}, {"max"}});
      widthConfig.checkConfiguration();
      LogThrowIf(not widthConfig.hasField("min") and not widthConfig.hasField("max"),
                 "dialResponseSmoothingWidth requires min or max");
      if( widthConfig.hasField("min") ){ widths.min = readWidth(widthConfig.fetchValue<JsonType>("min")); }
      if( widthConfig.hasField("max") ){ widths.max = readWidth(widthConfig.fetchValue<JsonType>("max")); }
    }
  }
  LogThrowIf(enableSmoothing and not config_.hasField("dialResponseSmoothingWidth"),
             "enableResponseSmoothing requires dialResponseSmoothingWidth");

  _responseSupervisor_ = DialResponseSupervisor();
  _responseSupervisor_.setMinResponse(limits.min);
  _responseSupervisor_.setMaxResponse(limits.max);
  if( enableSmoothing ){ _responseSupervisor_.setSmoothingWidths(widths.min, widths.max); }
}

void DialCollection::readVariableResponseConfig(const ConfigReader& config_){
  if( config_.hasField("applyToVariable") ){
    _applyToVariable_ = config_.fetchValue<std::string>("applyToVariable");
  }
  if( config_.hasField("variableResponseMode") ){
    LogThrowIf(config_.fetchValue<std::string>("variableResponseMode").empty(), "variableResponseMode must not be empty");
  }
  config_.fillEnum(_variableResponseMode_, "variableResponseMode");
  LogThrowIf(_variableResponseMode_ != VariableResponseMode::Multiply
             and _variableResponseMode_ != VariableResponseMode::Add
             and _variableResponseMode_ != VariableResponseMode::Override,
             "Invalid variableResponseMode: expected Multiply, Add, or Override");
  LogThrowIf(config_.hasField("applyToVariable") and _applyToVariable_.empty(), "applyToVariable must not be empty");
  LogThrowIf(config_.hasField("variableResponseMode") and _applyToVariable_.empty(),
             "variableResponseMode requires applyToVariable");
}

void DialCollection::readParametersFromConfig(const ConfigReader &config_) {
  readVariableResponseConfig(config_);
  // globals for the dialSet
  config_.fillValue(_enableDialsSummary_, "printDialSummary");
  config_.fillValue(_dialType_, "dialType");
  if( _dialType_ != DialType::ExternalWeight and _dialType_ != DialType::Formula
      and _dialType_ != DialType::CompiledLibDial and _dialType_ != DialType::Composite ){
    config_.fillValue(_dialOptions_, "options");
  }
  if( config_.hasField("dialBranchData") ){
    auto branchData = config_.fetchValue<ConfigReader>("dialBranchData");
    _dialLeafName_.clear();
    _dialParameterValuesBranch_.clear();
    _dialResponsesBranch_.clear();
    if( branchData.getConfig().is_string() ){
      _dialLeafName_ = branchData.getConfig().get<std::string>();
      LogThrowIf(_dialLeafName_.empty(), "dialBranchData must not be empty");
    }
    else{
      LogThrowIf(not branchData.getConfig().is_object(),
                 "dialBranchData must be a branch expression or {parameterValuesTArray, weightValuesTArray}");
      branchData.defineFields({{"parameterValuesTArray"}, {"weightValuesTArray"}});
      branchData.checkConfiguration();
      _dialParameterValuesBranch_ = branchData.fetchValue<std::string>("parameterValuesTArray");
      _dialResponsesBranch_ = branchData.fetchValue<std::string>("weightValuesTArray");
      LogThrowIf(_dialParameterValuesBranch_.empty() or _dialResponsesBranch_.empty(),
                 "dialBranchData requires non-empty parameterValuesTArray and weightValuesTArray branch names");
      LogThrowIf(_dialType_ != DialType::Spline and _dialType_ != DialType::Graph,
                 "TArray dialBranchData requires dialType Spline or Graph");
    }
  }
  readResponseSupervisorConfig(config_);
  config_.fillValue(_useMirrorDial_, "useMirrorDial");
  config_.fillValue(_mirrorLowEdge_, "mirrorLowEdge");
  config_.fillValue(_mirrorHighEdge_, "mirrorHighEdge");
  config_.fillValue(_allowDialExtrapolation_, "allowDialExtrapolation");
  config_.fillValue(_applyConditionStr_, "applyCondition");
  config_.fillValue(_definitionRange_, "definitionRange");
  config_.fillValue(_knotResponseLimits_, "knotResponseLimits");
  LogThrowIf(_knotResponseLimits_.hasBothBounds() and _knotResponseLimits_.min > _knotResponseLimits_.max,
             "knotResponseLimits: min must not exceed max");
  config_.fillValue(_mirrorDefinitionRange_, "mirrorDefinitionRange");

  if( config_.hasField("applyConditions") ){
    std::vector<std::string> conditionsList;

    for (auto &condEntry: config_.loop("applyConditions")) {
      condEntry.defineFields({
        {"exp", {"expression", "var", "variable"}},
        {"allowedRanges"},
        {"allowedValues"},
        {"excludedRanges"},
        {"excludedValues"},
      });

      if (condEntry.getConfig().is_string()) {
        conditionsList.emplace_back(condEntry.getConfig().get<std::string>());
      }
      else if (condEntry.getConfig().is_structured()) {
        auto expression = condEntry.fetchValue<std::string>("exp");
        std::stringstream ssCondEntry;

        // allowedRanges
        {
          std::vector<GenericToolbox::Range> allowedRanges;
          condEntry.fillValue(allowedRanges, "allowedRanges");
          if (not allowedRanges.empty()) {
            std::vector<std::string> allowedRangesCond;
            for (auto &allowedRange: allowedRanges) {
              LogThrowIf(allowedRange.min >= allowedRange.max,
                         "Invalid range bounds: min(" << allowedRange.min << ") max(" << allowedRange.max << ")")
              std::stringstream condSs;
              condSs << "(" << expression << " >= " << allowedRange.min;
              condSs << " && " << expression << " < " << allowedRange.max << ")";
              allowedRangesCond.emplace_back(condSs.str());
            }
            ssCondEntry << GenericToolbox::joinVectorString(allowedRangesCond, " || ");
          }
        }

        // allowedValues
        {
          std::vector<double> allowedValues{};
          condEntry.fillValue(allowedValues, "allowedValues");
          if (not allowedValues.empty()) {
            std::vector<std::string> allowedValuesCond;
            for (auto &allowedValue: allowedValues) {
              std::stringstream condSs;
              condSs << expression << " == " << allowedValue;
              allowedValuesCond.emplace_back(condSs.str());
            }
            if (not ssCondEntry.str().empty()) ssCondEntry << " || "; // allowed regions are linked with "OR"
            ssCondEntry << GenericToolbox::joinVectorString(allowedValuesCond, " || ");
          }
        }

        std::vector<GenericToolbox::Range> excludedRanges;
        std::vector<double> excludedValues;
        condEntry.fillValue(excludedRanges, "excludedRanges");
        condEntry.fillValue(excludedValues, "excludedValues");
        if (not excludedRanges.empty() or not excludedValues.empty()) {
          if (not ssCondEntry.str().empty()) {
            // exclusion ranges are linked with &&: they are supposed to prevail
            ssCondEntry.str("(" + ssCondEntry.str() + ")");
            // after that no parenthesis needed since only && will be used
          }

          {
            if (not excludedRanges.empty()) {
              std::vector<std::string> excludedRangesCond;
              for (auto &excludedRange: excludedRanges) {
                LogThrowIf(excludedRange.min >= excludedRange.max,
                           "Invalid range bounds: min(" << excludedRange.min << ") max(" << excludedRange.max
                                                        << ")")
                std::stringstream condSs;
                condSs << expression << " < " << excludedRange.min << " && ";
                condSs << expression << " >= " << excludedRange.max;
                excludedRangesCond.emplace_back(condSs.str());
              }
              if (not ssCondEntry.str().empty()) ssCondEntry << " && "; // allowed regions are linked with "OR"
              ssCondEntry << GenericToolbox::joinVectorString(excludedRangesCond, " && ");
            }
          }

          {
            if (not excludedValues.empty()) {
              std::vector<std::string> excludedValuesCond;
              for (auto &excludedValue: excludedValues) {
                std::stringstream condSs;
                condSs << expression << " == " << excludedValue;
                excludedValuesCond.emplace_back(condSs.str());
              }
              if (not ssCondEntry.str().empty()) ssCondEntry << " && "; // allowed regions are linked with "OR"
              ssCondEntry << GenericToolbox::joinVectorString(excludedValuesCond, " && ");
            }
          }
        }

        LogThrowIf(ssCondEntry.str().empty(), "Could not parse condition entry: " << condEntry)
        conditionsList.emplace_back(ssCondEntry.str());
      } else {
        LogThrow("Could not recognise condition entry: " << condEntry);
      }
    }

    LogThrowIf(conditionsList.empty(), "No apply condition was recognised.")
    _applyConditionStr_ = "( ";
    _applyConditionStr_ += GenericToolbox::joinVectorString(conditionsList, " ) && ( ");
    _applyConditionStr_ += " )";
  }

  if (_useMirrorDial_) {
    _mirrorRange_ = _mirrorHighEdge_ - _mirrorLowEdge_;
    LogThrowIf(_mirrorRange_ < 0, GET_VAR_NAME_VALUE(_mirrorHighEdge_) << " < " << GET_VAR_NAME_VALUE(_mirrorLowEdge_))
  }

  // safety: many users ask why do my parameter limits aren't taken into account? -> because the parameters limits should be
  // handled in the parameter definition section
  if( config_.hasField("parameterLimits") ){
    LogError << "\"parameterLimits\" should be set in the parameter definition section. Not the dial definition." << std::endl;
    LogError << "Please move it to the appropriate section in: ";
    if( _parameterSetListPtr_ != nullptr and _supervisedParameterSetIndex_ != -1 ){

      if( _supervisedParameterIndex_ != -1 ){
        LogError << (*_parameterSetListPtr_)[_supervisedParameterSetIndex_].getParameterList()[_supervisedParameterIndex_].getFullTitle();
      }
      else{
        LogError << (*_parameterSetListPtr_)[_supervisedParameterSetIndex_].getName();
      }

    }
    else{
      LogError << "[handled parameter unspecified]";
    }

    LogError << std::endl;
    LogThrow("parameterLimits should be specified in the parameter definition.");
  }
}
bool DialCollection::initializeNormDialsWithParBinning() {

  if( not _config_.hasField("parametersBinningPath") ){
    return false; // not defined
  }

  // Get global parameters from the main config
  this->readParametersFromConfig(_config_);

  // Read the binning
  LogDebugIf(GundamGlobals::isDebug()) << "Defining binned dials for " << getTitle() << std::endl;
  _dialBinSet_ = BinSet();
  _dialBinSet_.setName("parameterBinning");
  _dialBinSet_.configure( _config_.fetchValue<ConfigReader>("parametersBinningPath") );

  // By default use min dial response for norm dials
  _dialResponseSupervisorList_.resize( 1 );
  _dialResponseSupervisorList_[0] = _responseSupervisor_;

  _dialInterfaceList_.reserve( _dialBinSet_.getBinList().size() );
  for(const auto & bin : _dialBinSet_.getBinList()) {
    _dialInterfaceList_.emplace_back();
    _dialInterfaceList_.back().setDial( DialBaseObject(this->makeDial()) );
  }

  return true;
}

bool DialCollection::initializeDialsWithTabulation(const ConfigReader& dialsDefinition_) {
  // Initialize the Tabulated type.  That yaml for this is
  // tableConfig:
  //    - name: <table-name>                A table name passed to the library.
  //      libraryPath: <path-to-library>    Location of the library
  //      initFunction: <init-func-name>    Function called for initialization
  //      updateFunction: <update-func-name>    Function called to update table
  //      binningFunction: <bin-func-name>  Function to find bin index
  //      initArguments: [<arg1>, ...]      List of argument strings (e.g.
  //                                           input file names)
  //      bins:  <number>                   Number of bins in the table
  //      variables: [<var1>, <var2>, ... ] Variables used for binning the
  //                                           table "X" coordinate by the
  //                                           binning function.
  //
  //
  // If initFunction is provided it will be called with the signature:
  //
  //    extern "C"
  //    int initFunc(char* name, int argc, char* argv[], int bins)
  //
  //        name -- The name of the table
  //        argc -- number of arguments
  //        argv -- argument strings (0 is table name)
  //                arguments 1+ are defined by the library
  //        bins -- The size of the table.
  //
  // The function should return 0 for success, and any other value for failure
  //
  // The updateFunction signature is:
  //
  //    extern "C"
  //    int updateFunc(char* name,
  //                 double table[], int bins,
  //                 double par[], int npar)
  //
  //        name  -- table name
  //        table -- address of the table to update
  //        bins  -- The size of the table
  //        par   -- The parameters.  Must match parameters
  //                   define in the dial definition.
  //        npar  -- number of parameters
  //
  // The function should return 0 for success, and any other value for failure
  //
  // The table will be filled with "bins" values calculated with uniform
  // spacing between "low" and "high".  If bins is one, there must be one
  // value calculated for "low", if bins is two or more, then the first point
  // is located at "low", and the last point is located at "high".  The step
  // between the bins is (high-low)/(bins-1).  Examples:
  //
  //    bins = 2, low = 1.0, high = 6.0
  //       values calculated at 1.0 and 6.0
  //
  //    bins = 3, low = 1.0, high = 6.0
  //       values calculated at 1.0, 3.5, and 6.0
  //
  //    extern "C"
  //    double binFunc(char* name, int nvar, double varv[], int bins);
  //        name -- table name
  //        nvar -- number of (truth) variables used to find bin
  //        varv -- array of (truth) variables used to find bin
  //        bins -- The number of bins in the table.
  //
  // The function should return a double giving the fractional bin number
  // greater or equal to zero and LESS THAN the maximum number of bins.  The
  // integer part determines the index of the value below the value to be
  // interpolated, and the fractional part determines the interpolation
  // between the indexed bin, and the next.
  //
  // The code should be compiled with
  // gcc -fPIC -rdynamic --shared -o libLibraryName.so

  // Create a unique copy of this dial data so that it gets deleted if
  // there is a problem during initialization.
  std::unique_ptr<TabulatedDialFactory> tabulated
      = std::make_unique<TabulatedDialFactory>(dialsDefinition_);

  // Save the new object (the move releases the pointer).
  _dialCollectionData_.emplace_back(std::move(tabulated));

  // Get the index of the new dial collection data entry.  This is "back()",
  // but the index will be needed for the update closure, so use that instead.
  int index = _dialCollectionData_.size()-1;

  for (const std::string& var :
       getCollectionData<TabulatedDialFactory>(index)->getBinningVariables()) {
    addExtraLeafName(var);
  }

  addUpdate(
      [index](DialCollection* dc){
        dc->getCollectionData<TabulatedDialFactory>(index)
        ->updateTable(dc->getDialInputBufferList().front());
      });

  return true;
}
bool DialCollection::initializeDialsWithKriging(const ConfigReader& dialsDefinition_){
  // Initialize the Tabulated type.  That yaml for this is
  // tableConfig:
  //    - name: <table-name>                A table name passed to the library.
  //      libraryPath: <path-to-library>    Location of the library
  //      initFunction: <init-func-name>    Function called for initialization
  //      updateFunction: <update-func-name>    Function called to update table
  //      binningFunction: <bin-func-name>  Function to find bin index
  //      initArguments: [<arg1>, ...]      List of argument strings (e.g.
  //                                           input file names)
  //      bins:  <number>                   Number of bins in the table
  //      variables: [<var1>, <var2>, ... ] Variables used for binning the
  //                                           table "X" coordinate by the
  //                                           binning function.
  //
  //
  // If initFunction is provided it will be called with the signature:
  //
  //    extern "C"
  //    int initFunc(char* name, int argc, char* argv[], int bins)
  //
  //        name -- The name of the table
  //        argc -- number of arguments
  //        argv -- argument strings (0 is table name)
  //                arguments 1+ are defined by the library
  //        bins -- The size of the table.
  //
  // The function should return 0 for success, and any other value for failure
  //
  // The updateFunction signature is:
  //
  //    extern "C"
  //    int updateFunc(char* name,
  //                 double table[], int bins,
  //                 double par[], int npar)
  //
  //        name  -- table name
  //        table -- address of the table to update
  //        bins  -- The size of the table
  //        par   -- The parameters.  Must match parameters
  //                   define in the dial definition.
  //        npar  -- number of parameters
  //
  // The function should return 0 for success, and any other value for failure
  //
  // The table will be filled with "bins" values calculated with uniform
  // spacing between "low" and "high".  If bins is one, there must be one
  // value calculated for "low", if bins is two or more, then the first point
  // is located at "low", and the last point is located at "high".  The step
  // between the bins is (high-low)/(bins-1).  Examples:
  //
  //    bins = 2, low = 1.0, high = 6.0
  //       values calculated at 1.0 and 6.0
  //
  //    bins = 3, low = 1.0, high = 6.0
  //       values calculated at 1.0, 3.5, and 6.0
  //
  //    extern "C"
  //    double weightFunc(char* name, int bins,
  //                      int nvar, double varv[],
  //                      int maxEntries,
  //                      int indices[], double weights[]);
  //        name -- table name
  //        bins -- The number of bins in the table.
  //        nvar -- number of (truth) variables used to find bin
  //        varv -- array of (truth) variables used to find bin
  //        maxEntries -- size of the indices and weights arrays
  //        indices -- array of returned indices
  //        weights -- array of returned weights.
  //
  // The function should fill the indices and weights arrays with the
  // kriging weights.  The indices should always be inside the table since
  // the dial won't do bounds checking (for efficiency).
  //
  // The code should be compiled with
  // gcc -fPIC -rdynamic --shared -o libLibraryName.so

  // Create a unique copy of this dial data so that it gets deleted if
  // there is a problem during initialization.
  std::unique_ptr<KrigedDialFactory> kriged
      = std::make_unique<KrigedDialFactory>(dialsDefinition_);

  // Save the new object (the move releases the pointer).
  _dialCollectionData_.emplace_back(std::move(kriged));

  // Get the index of the new dial collection data entry.  This is "back()",
  // but the index will be needed for the update closure, so use that instead.
  int index = _dialCollectionData_.size()-1;

  for (const std::string& var :
       getCollectionData<KrigedDialFactory>(index)->getWeightVariables()) {
    addExtraLeafName(var);
  }

  addUpdate(
      [index](DialCollection* dc){
        dc->getCollectionData<KrigedDialFactory>(index)
        ->updateTable(dc->getDialInputBufferList().front());
      });

  LogDebug << "Initialize dial with kriging" << std::endl;

  return true;
}

bool DialCollection::initializeDialsWithExternalWeight(const ConfigReader& dialsDefinition_){
  LogThrowIf(not dialsDefinition_.hasField("options"),
             "ExternalWeight dial requires an options configuration block.");

  auto externalWeightFactory = std::make_unique<ExternalWeightDialFactory>();
  externalWeightFactory->configure(dialsDefinition_.fetchValue<ConfigReader>("options"));
  _dialCollectionData_.emplace_back(std::move(externalWeightFactory));

  int index = int(_dialCollectionData_.size()) - 1;

  for( const auto& var : getCollectionData<ExternalWeightDialFactory>(index)->getInputEventVarNameList() ){
    addExtraLeafName(var);
  }

  auto* externalWeight = getCollectionData<ExternalWeightDialFactory>(index);
  if( externalWeight->useBinnedWeights() ){
    _dialBinSet_ = externalWeight->getBinning();
    _dialInterfaceList_.reserve(_dialBinSet_.getBinList().size());
    for( std::size_t iBin = 0 ; iBin < _dialBinSet_.getBinList().size() ; ++iBin ){
      _dialInterfaceList_.emplace_back();
      _dialInterfaceList_.back().setDial(
          DialBaseObject(externalWeight->makeBinnedDial(iBin))
      );
    }
  }

  addUpdate(
      [index](DialCollection* dc){
        dc->getCollectionData<ExternalWeightDialFactory>(index)
          ->updateWeights(dc->getDialInputBufferList().front());
      });

  return true;
}

bool DialCollection::initializeBinnedDials(const ConfigReader& dialsDefinition) {
  const bool treeBinning = dialsDefinition.hasField("dialsBinningDefinition");
  LogThrowIf(treeBinning and dialsDefinition.hasField("binning"),
             "Specify either binning or dialsBinningDefinition, not both");
  if( not treeBinning and not dialsDefinition.hasField("binning") ){ return false; }

  LogInfo << "Defining binned dials for " << getTitle() << std::endl;
  _dialBinSet_ = BinSet();
  _dialBinSet_.setName("dial binning");
  if( not treeBinning ){
    _dialBinSet_.configure(dialsDefinition.fetchValue<ConfigReader>("binning"));
  }
  // Keep bins and dials in source order.

  // Get the filename for a file with the object array of dials (graphs)
  // that will be applied based on the binning.
  auto filePath = dialsDefinition.fetchValue<std::string>("dialsFilePath", "");
  auto objPath = dialsDefinition.fetchValue<std::string>("dialsTreePath", "");
  auto branchName = dialsDefinition.fetchValue<std::string>("dialsBranch", "");
  LogThrowIf(dialsDefinition.hasField("dialsBranch") and branchName.empty(), "dialsBranch must not be empty");

  // Merge redundant declarations only when they identify the same source.
  auto mergePath = [](std::string& target_, const std::string& value_, const char* field_){
    LogThrowIf(value_.empty(), "Empty " << field_ << " in binned dial path");
    LogThrowIf(not target_.empty() and target_ != value_, "Conflicting " << field_ << " in binned dial definition");
    target_ = value_;
  };
  const auto branchSeparator = objPath.rfind(':');
  if( branchSeparator != std::string::npos ){
    mergePath(branchName, objPath.substr(branchSeparator + 1), "dialsBranch");
    objPath.resize(branchSeparator);
    LogThrowIf(objPath.empty(), "Empty dialsTreePath in binned dial path");
  }
  if( dialsDefinition.hasField("binnedDialsPath") ){
    const auto path = dialsDefinition.fetchValue<std::string>("binnedDialsPath");
    const auto source = GenericToolbox::parseRootObjectPath(path);
    const auto branchSeparator = source.objectPath.rfind(':');
    LogThrowIf(not source.hasObjectPath or branchSeparator == std::string::npos,
               "binnedDialsPath must use file.root:tree:branch syntax: " << path);
    mergePath(filePath, source.filePath, "dialsFilePath");
    mergePath(objPath, source.objectPath.substr(0, branchSeparator), "dialsTreePath");
    mergePath(branchName, source.objectPath.substr(branchSeparator + 1), "dialsBranch");
  }
  LogThrowIf(not branchName.empty() and (objPath.empty() or dialsDefinition.hasField("dialsList")),
             "An explicit binned dial branch requires a tree and cannot be combined with dialsList");
  LogThrowIf(treeBinning and (objPath.empty() or dialsDefinition.hasField("dialsList")),
             "dialsBinningDefinition requires a TTree source and cannot be combined with dialsList");
  LogThrowIf(filePath.empty(), "Missing dialsFilePath or binnedDialsPath for binned dials");
  filePath = GenericToolbox::expandEnvironmentVariables(filePath);

  LogThrowIf(not GenericToolbox::doesTFileIsValid(filePath), "Could not open: " << filePath);
  std::unique_ptr<TFile> dialsTFile{TFile::Open(filePath.c_str())};
  LogThrowIf(dialsTFile==nullptr, "Could not open: " << filePath);

  if      ( dialsDefinition.hasField("dialsList") ) {
    auto* dialsList = dialsTFile->Get<TObjArray>(dialsDefinition.fetchValue<std::string>("dialsList").c_str());

    LogThrowIf(
        dialsList==nullptr,
        "Could not find dialsList: " << dialsDefinition.fetchValue<std::string>("dialsList")
    );
    LogThrowIf(
        dialsList->GetEntries() != _dialBinSet_.getBinList().size(),
        this->getTitle() << ": Number of dials (" << dialsList->GetEntries()
                         << ") don't match the number of bins " << _dialBinSet_.getBinList().size()
    );

    int disabledDials{0};
    int nBins(static_cast<int>(_dialBinSet_.getBinList().size()));
    _dialIndicesByBin_.assign(nBins, -1);
    _dialInterfaceList_.reserve( nBins ); // at most
    for( int iBin = 0 ; iBin < nBins ; iBin++ ){
      _verboseShortCircuit_ = true;
      auto dial = DialBaseObject( this->makeDial( dialsList->At(iBin) ) );
      _verboseShortCircuit_ = false;

      if( dial.get() == nullptr ) {
        LogDebugIf(GundamGlobals::isDebug()) << getTitle() << " -> "
                 << _dialBinSet_.getBinList()[iBin].getSummary()
                 << " -> " << _verboseShortCircuitStr_ << std::endl;
        ++disabledDials;
        continue;
      }

      _dialIndicesByBin_[iBin] = _dialInterfaceList_.size();
      _dialInterfaceList_.emplace_back();
      _dialInterfaceList_.back().setDial( dial );
    }

    if( disabledDials != 0 ){
      LogNotice << "Disabled " << disabledDials << " null dials out of " << nBins << std::endl;
    }

  }

    ///////////////////////////////////////////////////////////////////////
  else if ( not objPath.empty() ) {
    auto* dialsTTree = dialsTFile->Get<TTree>(objPath.c_str());
    LogThrowIf(dialsTTree== nullptr, objPath << " within " << filePath << " could not be opened.")

    const bool explicitBranch = not branchName.empty();
    if( not explicitBranch ){
      // Preserve the historical choice based on dialType.
      if( _dialType_ == DialType::Spline ){ branchName = "Spline"; }
      if( _dialType_ == DialType::Graph ){ branchName = "Graph"; }
      LogNotice << "Implicit binned dial branch selection is deprecated for " << getTitle()
                 << ". Set dialsBranch explicitly (legacy branch: " << branchName
                 << "), or use file:tree:branch in binnedDialsPath." << std::endl;
    }
    auto* branch = dialsTTree->GetBranch(branchName.c_str());
    LogThrowIf(branch == nullptr, "Could not find binned dial branch " << branchName << " in " << objPath);
    auto* branchClass = TClass::GetClass(branch->GetClassName());
    const bool graphBranch = explicitBranch
                             ? branchClass != nullptr and branchClass->InheritsFrom(TGraph::Class())
                             : _dialType_ == DialType::Graph;
    const bool splineBranch = explicitBranch
                              ? branchClass != nullptr and branchClass->InheritsFrom(TSpline3::Class())
                              : _dialType_ == DialType::Spline;
    LogThrowIf(not graphBranch and not splineBranch,
               "Binned dial branch " << branchName << " must contain TGraph or TSpline3 objects");

    TSpline3* splinePtr = nullptr;
    TGraph* graphPtr = nullptr;
    // Read only the curve and the explicitly declared binning branches.
    dialsTTree->SetBranchStatus("*", false);
    dialsTTree->SetBranchStatus(branchName.c_str(), true);
    if( branch->GetListOfBranches()->GetEntries() != 0 ){
      dialsTTree->SetBranchStatus((branchName + ".*").c_str(), true);
    }
    const int branchStatus = graphBranch ? dialsTTree->SetBranchAddress(branchName.c_str(), &graphPtr)
                                         : dialsTTree->SetBranchAddress(branchName.c_str(), &splinePtr);
    LogThrowIf(branchStatus < 0, "Could not bind binned dial branch " << branchName << " in " << objPath);

    struct BinningDimension {
      std::string name;
      TLeaf* minLeaf{nullptr};
      TLeaf* maxLeaf{nullptr};
      bool isValue{false};
    };
    std::vector<BinningDimension> dimensions;
    if( treeBinning ){
      auto definition = dialsDefinition.fetchValue<ConfigReader>("dialsBinningDefinition");
      LogThrowIf(not definition.getConfig().is_array() or definition.getConfig().empty(),
                 "dialsBinningDefinition must be a non-empty list");
      auto getScalarLeaf = [&](const std::string& name_) -> TLeaf* {
        auto* scalarBranch = dialsTTree->GetBranch(name_.c_str());
        LogThrowIf(name_.empty() or scalarBranch == nullptr,
                   "Could not find binning branch " << name_ << " in " << objPath);
        LogThrowIf(scalarBranch->GetListOfLeaves()->GetEntries() != 1,
                   "Binning branch " << name_ << " must contain one numeric scalar");
        auto* leaf = static_cast<TLeaf*>(scalarBranch->GetListOfLeaves()->At(0));
        const std::vector<std::string> numericTypes{
            "Bool_t", "Char_t", "UChar_t", "Short_t", "UShort_t", "Int_t", "UInt_t",
            "Long_t", "ULong_t", "Long64_t", "ULong64_t", "Float_t", "Double_t", "Float16_t", "Double32_t"};
        LogThrowIf(leaf->GetLeafCount() != nullptr or leaf->GetLenStatic() != 1
                   or leaf->InheritsFrom("TLeafC")
                   or std::find(numericTypes.begin(), numericTypes.end(), leaf->GetTypeName()) == numericTypes.end(),
                   "Binning branch " << name_ << " must contain one numeric scalar");
        dialsTTree->SetBranchStatus(name_.c_str(), true);
        return leaf;
      };
      for( auto entry : definition.loop() ){
        entry.clearFields();
        entry.defineFields({{"name"}, {"valueBranch"}, {"minValueBranch"}, {"maxBranchValue"}});
        entry.checkConfiguration();
        BinningDimension dimension;
        entry.fillValue(dimension.name, "name");
        LogThrowIf(dimension.name.empty(), "dialsBinningDefinition requires a non-empty name");
        LogThrowIf(std::any_of(dimensions.begin(), dimensions.end(), [&](const BinningDimension& other_){
          return other_.name == dimension.name;
        }), "Duplicate binning variable " << dimension.name);
        dimension.isValue = entry.hasField("valueBranch");
        LogThrowIf(dimension.isValue ? (entry.hasField("minValueBranch") or entry.hasField("maxBranchValue"))
                                     : (not entry.hasField("minValueBranch") or not entry.hasField("maxBranchValue")),
                   "Binning variable " << dimension.name
                   << " requires either valueBranch or both minValueBranch and maxBranchValue");
        dimension.minLeaf = getScalarLeaf(entry.fetchValue<std::string>(dimension.isValue ? "valueBranch" : "minValueBranch"));
        dimension.maxLeaf = dimension.isValue ? dimension.minLeaf
                                             : getScalarLeaf(entry.fetchValue<std::string>("maxBranchValue"));
        dimensions.emplace_back(dimension);
      }
    }

    const Long64_t nEntries = dialsTTree->GetEntries();
    LogThrowIf(not treeBinning and nEntries != _dialBinSet_.getBinList().size(),
               getTitle() << ": Number of tree entries (" << nEntries
               << ") does not match the number of bins " << _dialBinSet_.getBinList().size());
    auto& bins = _dialBinSet_.getBinList();
    if( treeBinning ){ bins.reserve(nEntries); }
    _dialIndicesByBin_.assign(nEntries, -1);
    _dialInterfaceList_.reserve(nEntries);
    LogInfo << "Reading binned dials from " << filePath << ":" << objPath << ":" << branchName << std::endl;
    for( Long64_t iEntry = 0 ; iEntry < nEntries ; ++iEntry ){
      LogThrowIf(dialsTTree->GetEntry(iEntry) <= 0, "Could not read binned dial entry " << iEntry);
      if( treeBinning ){
        auto& bin = bins.emplace_back(int(iEntry));
        bin.setIsZeroWideRangesTolerated(true);
        for( const auto& dimension : dimensions ){
          const double min = dimension.minLeaf->GetValue();
          const double max = dimension.maxLeaf->GetValue();
          LogThrowIf(dimension.isValue ? not std::isfinite(min)
                                      : (std::isnan(min) or std::isnan(max) or min >= max),
                     "Invalid bin bounds for " << dimension.name << " at tree entry " << iEntry
                     << ": [" << min << ", " << max << "]");
          bin.addBinEdge(dimension.name, min, max);
        }
      }

      const TObject* initializer = graphBranch ? static_cast<TObject*>(graphPtr) : static_cast<TObject*>(splinePtr);
      auto dial = makeDial(initializer);
      if( dial == nullptr ){ continue; }
      _dialIndicesByBin_[iEntry] = _dialInterfaceList_.size();
      _dialInterfaceList_.emplace_back();
      _dialInterfaceList_.back().setDial(DialBaseObject(std::move(dial)));
    }
    if( treeBinning ){
      _dialBinSet_.sortBinEdges();
      _dialBinSet_.checkBinning();
    }
  } // Splines in TTree
  else{
    LogError << "Neither binnedDialsPath, dialsTreePath nor dialsList are provided..." << std::endl;
    return false;
  }
  return true;
}

bool DialCollection::initializeDialsWithDefinition() {

  auto dialsDefinition = _config_;
  if( _config_.hasField("dialsDefinitions") ) {
    // Fetch the dialSet corresponding to the selected parameter
    dialsDefinition = this->fetchDialsDefinition(_config_.fetchValue<ConfigReader>("dialsDefinitions"));
    prepareConfig(dialsDefinition);
  }

  if( dialsDefinition.getConfig().empty() ) {return false;}

  if( not dialsDefinition.fetchValue("isEnabled", true) ){
    LogDebug << "DialSet is disabled." << std::endl;
    return true;
  }

  this->readParametersFromConfig( ConfigReader(dialsDefinition) );

  LogThrowIf(dialsDefinition.hasField("binning") and dialsDefinition.hasField("dialsBinningDefinition"),
             "Specify either binning or dialsBinningDefinition, not both");
  LogThrowIf(dialsDefinition.hasField("dialsBinningDefinition")
             and _dialType_ != DialType::Graph and _dialType_ != DialType::Spline,
             "dialsBinningDefinition requires Graph or Spline dials");

  if( _dialType_ == DialType::Composite ){
    LogThrowIf(dialsDefinition.hasField("binning") or dialsDefinition.hasField("dialsBinningDefinition") or hasDialBranchData(),
               "Composite: put binning and dialBranchData on individual nodes");
    std::vector<DialInputBuffer::ParameterReference> parameters;
    for( const auto& input : _config_.fetchValue<JsonType>("dialInputList") ){
      parameters.emplace_back(resolveParameterInput(input));
    }
    _isEventByEvent_ = false;
    _dialInterfaceList_.emplace_back();
    _dialInterfaceList_.back().setDial(DialBaseObject(std::make_unique<CompositeDial>(
        dialsDefinition.fetchValue<ConfigReader>("options"), int(parameters.size()), [&](const JsonType& input_){
          const auto reference = resolveParameterInput(input_);
          const auto position = std::find_if(parameters.begin(), parameters.end(), [&](const auto& parameter_){
            return parameter_.parSetIndex == reference.parSetIndex and parameter_.parIndex == reference.parIndex;
          });
          return position == parameters.end() ? -1 : int(std::distance(parameters.begin(), position));
        })));
  }
  else if( _dialType_ == DialType::Norm ) {
    // This dial collection is a normalization, so there is a single dial.
    // Create it here.
    _isEventByEvent_ = false;
    _dialInterfaceList_.emplace_back();
    _dialInterfaceList_.back().setDial( DialBaseObject(makeDial()) );
  }
  else if( _dialType_ == DialType::Formula ){
    // This dial collection calculates a function of the parameter values, so it
    // is a single dial for all events.  Create the dial here.
    _isEventByEvent_ = false;

    if( dialsDefinition.hasField("binning") ){
      auto binning = dialsDefinition.fetchValue("binning", ConfigReader());

      LogInfo << "Defining binned dials for " << getTitle() << std::endl;
      _dialBinSet_ = BinSet();
      _dialBinSet_.setName( "formula binning" );
      _dialBinSet_.configure( ConfigReader(binning) );

      _dialInterfaceList_.reserve( _dialBinSet_.getBinList().size() );
      for( auto& bin : _dialBinSet_.getBinList() ){

        _dialInterfaceList_.emplace_back();
        _dialInterfaceList_.back().setDial( DialBaseObject(makeDial( dialsDefinition, &bin )) );

        for( auto& var : bin.getEdgesList() ){
          auto& formula = ((RootFormula*) _dialInterfaceList_.back().getDialBaseRef())->getFormula();
          if( formula.GetParNumber(var.varName.c_str()) >= 0 ){
            formula.SetParameter(var.varName.c_str(), var.getCenterValue());
          }
        }
      }

    }
    else{
      _dialInterfaceList_.emplace_back();
      _dialInterfaceList_.back().setDial( DialBaseObject(makeDial( dialsDefinition )) );
    }

  }
  else if( _dialType_ == DialType::CompiledLibDial ){
    // This dial collection calculates a function of the parameter values so it
    // is a single dial for all events.  Create the dial here.
    _isEventByEvent_ = false;

    _dialInterfaceList_.emplace_back();
    _dialInterfaceList_.back().setDial( DialBaseObject(makeDial( dialsDefinition )) );
  }
  else if( _dialType_ == DialType::Tabulated ) {
    // This dial uses a precalculated table to apply weight to each event
    // (e.g. it might be used to implement neutrino osillations).  It has a
    // different weight for each event.
    _isEventByEvent_ = true;
    LogThrowIf(not initializeDialsWithTabulation(dialsDefinition),
               "Error initializing dials with tabulation");
  }
  else if( _dialType_ == DialType::Kriged ) {
    // This dial uses a precalculated table to apply weight to each event
    // (e.g. it might be used to implement neutrino osillations).  It has a
    // different weight for each event.
    _isEventByEvent_ = true;
    LogThrowIf(not initializeDialsWithKriging(dialsDefinition),
               "Error initializing dials with kriging");
  }
  else if( _dialType_ == DialType::ExternalWeight ) {
    LogThrowIf(not initializeDialsWithExternalWeight(dialsDefinition),
               "Error initializing dials with external weights");
    auto* externalWeight = getCollectionData<ExternalWeightDialFactory>(_dialCollectionData_.size() - 1);
    _isEventByEvent_ = not externalWeight->useBinnedWeights();
  }
  else if( dialsDefinition.hasField("binning") or dialsDefinition.hasField("dialsBinningDefinition") ) {
    // This dial collection is binned with different weights for each bin.
    // Create the dials here.
    _isEventByEvent_ = false;

    LogThrowIf(not initializeBinnedDials(dialsDefinition), "Error initializing binned dials");
  }
  else if (hasDialBranchData()) {
    // Branch data defines an event-by-event dial from a ROOT object
    // or a pair of TArray branches.  The generation of the dials will be handled in
    // DataDispenser.
    _isEventByEvent_ = true;
  }
  else{
    LogError << "The dial does not match a known dial type." << std::endl;
    LogError << "  dialType:     " << _dialType_ << std::endl;
    LogError << "  dialOptions:  " << _dialOptions_ << std::endl;
    LogError << "  dialLeafName: " << _dialLeafName_ << std::endl;
    LogThrow("Invalid dial type");
  }

  _dialResponseSupervisorList_.emplace_back(_responseSupervisor_);

  return true;
}

ConfigReader DialCollection::fetchDialsDefinition(const ConfigReader& definitionsList_) const {
  auto* parSetPtr = this->getSupervisedParameterSet();
  LogThrowIf(parSetPtr == nullptr, "Can't fetch dial definition of parameter: par ref not set.");
  auto* par = &parSetPtr->getParameterList()[_supervisedParameterIndex_];
  for(size_t iDial = 0 ; iDial < definitionsList_.getConfig().size() ; iDial++ ){
    if( par->getName().empty() ){
      if( par->getParameterIndex() == iDial ){
        return ConfigReader(definitionsList_.getConfig().at(iDial));
      }
    }
    else if( par->getName() == GenericToolbox::Json::fetchValue<std::string>(definitionsList_.getConfig().at(iDial), {{"name"}, {"parameterName"}}, "") ){
      return ConfigReader(definitionsList_.getConfig().at(iDial));
    }
  }
  return {};
}

void DialCollection::update() {
  for( auto& func : _dialCollectionCallbacks_ ){
    func(this);
  }
}

void DialCollection::addUpdate(const std::function<void(DialCollection* dc)>& callback) {
  _dialCollectionCallbacks_.emplace_back(callback);
}

void DialCollection::printConfiguration() const {

  LogInfo << "DialCollection: " << this->getTitle() << std::endl;

}



std::unique_ptr<DialBase> DialCollection::makeDial() const{ return std::make_unique<Norm>(); }
std::unique_ptr<DialBase> DialCollection::makeDial(const TObject* src_) const {
  std::unique_ptr<DialBase> out{nullptr};

  // always returns an invalid ptr if
  if( src_ == nullptr ){ return out; }

  if     ( _dialType_ == DialType::Graph   ){ out = makeGraphDial(src_); }
  else if( _dialType_ == DialType::Spline  ){ out = makeSplineDial(src_); }
  else if( _dialType_ == DialType::Surface ){ out = makeSurfaceDial(src_); }
  else{
    LogError << this->getSummary() << std::endl;
    LogThrow(this->getTitle() << ": invalid dial type to init with TObject: " << _dialType_);
  }

  if( out != nullptr ){
    out->setAllowExtrapolation( _allowDialExtrapolation_ );
  }

  return out;
}
std::unique_ptr<DialBase> DialCollection::makeDial(const ConfigReader& config_, const Bin* bin_) const{
  std::unique_ptr<DialBase> dialBase{nullptr};
  std::string dialType{};

  config_.fillValue(dialType, "dialType");

  if( dialType == "Formula" or dialType == "RootFormula" ){
    dialBase = std::make_unique<RootFormula>();
    auto* rootFormulaPtr{(RootFormula*) dialBase.get()};
    auto formulaConfig = config_.fetchValue("options", JsonType());
    rootFormulaPtr->setFormulaStr( GenericToolbox::Json::fetchValue<std::string>(formulaConfig, "formulaStr") );
    LogThrowIf(not config_.hasField("dialInputList") and not _config_.hasField("dialInputList"),
               "Formula requires an explicit named dialInputList");
    const auto inputs = config_.hasField("dialInputList") ? config_.fetchValue<JsonType>("dialInputList")
                                                        : _config_.fetchValue<JsonType>("dialInputList");
    LogThrowIf(not inputs.is_array(), "Formula dialInputList must be a list");
    std::vector<std::string> inputNames;
    for( const auto& input : inputs ){
      LogThrowIf(not input.is_object() or not input.contains("name"), "Formula input requires a name");
      inputNames.emplace_back(GenericToolbox::Json::fetchValue<std::string>(input, "name"));
    }
    std::vector<std::string> constantNames;
    if( bin_ != nullptr ){
      for( const auto& edge : bin_->getEdgesList() ){ constantNames.emplace_back(edge.varName); }
    }
    rootFormulaPtr->setInputNames(inputNames, constantNames);
  }
  else if( dialType == "CompiledLibDial" ){
    dialBase = std::make_unique<CompiledLibDial>();
    auto* compiledLibDialPtr{(CompiledLibDial*) dialBase.get()};

    auto formulaConfig(config_.fetchValue<JsonType>("options"));

    bool success = compiledLibDialPtr->loadLibrary( GenericToolbox::Json::fetchValue<std::string>(formulaConfig, "libraryFile") );
    if( not success ){
      LogThrow("Could not load CompiledLibDial. " << GenericToolbox::Json::fetchValue(formulaConfig, "messageOnError", std::string("")) );
    }
  }
  else{ LogThrow("Unknown dial type: " << dialType); }

  return dialBase;
}

std::unique_ptr<DialBase> DialCollection::makeGraphDial(const TObject* src_) const {
  // always returns an invalid ptr if
  if( src_ == nullptr ){ return nullptr; }

  std::vector<DialUtils::DialPoint> splinePointList{};
  if( src_->InheritsFrom(TGraph::Class()) ){
    splinePointList = DialUtils::getPointListNoSlope((TGraph *)src_);
  }
  else{
    // try something else (from TSpline3 for instance):
    splinePointList = DialUtils::getPointList(src_);
  }

  checkDialPointList(splinePointList);

  std::unique_ptr<DialBase> out{nullptr};
  if( makeDialShortCircuit(splinePointList, out) ){ return out; }

  return makeGraphDial(splinePointList);
}
std::unique_ptr<DialBase> DialCollection::makeSplineDial(const TObject* src_) const{
  // always returns an invalid ptr if
  if( src_ == nullptr ){ return nullptr; }

  // The types of cubic splines are "not-a-knot", "natural", "catmull-rom",
  // and "ROOT".  The "not-a-knot" spline will give the same curve as ROOT
  // (and might be implemented with at TSpline3).  The "ROOT" spline will use
  // an actual TSpline3 (and is slow).  The "natural" and "catmull-rom"
  // splines are just as expected (you can see the underlying math on
  // Wikipedia or another source).  Be careful about the order since later
  // conditionals can override earlier ones.
  std::string splType = "not-a-knot";  // The default.
  if( _dialOptions_.find("akima") != std::string::npos ) splType = "akima";
  if( _dialOptions_.find("catmull") != std::string::npos) splType = "catmull-rom";
  if( _dialOptions_.find("natural") != std::string::npos) splType = "natural";
  if( _dialOptions_.find("not-a-knot") != std::string::npos) splType = "not-a-knot";
  if( _dialOptions_.find("pixar") != std::string::npos) {
    splType = "catmull-rom";
    // sneaky output... logger would tattle on me.
    static bool woody=true;
    if (woody) std::cout << std::endl << std::endl << "You got a friend in me!" << std::endl;
    woody=false;
  }
  if( _dialOptions_.find("ROOT") != std::string::npos) splType = "ROOT";


  // Get the numeric tolerance for when a uniform spline can be used.  We
  // should be able to set this in the DialSubType.
  const double defUniformityTolerance{16*std::numeric_limits<float>::epsilon()};
  double uniformityTolerance{defUniformityTolerance};
  if (_dialOptions_.find("uniformity(") != std::string::npos) {
    std::size_t bg = _dialOptions_.find("uniformity(");
    bg = _dialOptions_.find('(',bg);
    std::size_t en = _dialOptions_.find(')',bg);
    LogThrowIf(en == std::string::npos,
               "Invalid spline uniformity with dialSubType: " << _dialOptions_
               << " dial: " << getTitle());
    en = en - bg;
    std::string uniformityString = _dialOptions_.substr(bg+1,en-1);
    std::istringstream unif(uniformityString);
    unif >> uniformityTolerance;
  }

  // With a definition range, extract graph coordinates before constructing
  // a spline so discarded knots never influence the derivatives.
  const auto* graph = _definitionRange_.hasBound() and src_->InheritsFrom(TGraph::Class())
      ? static_cast<const TGraph*>(src_) : nullptr;
  const bool buildSlopesFromKnots = graph != nullptr;
  auto splinePointList = buildSlopesFromKnots ? DialUtils::getPointListNoSlope(graph) : DialUtils::getPointList(src_);
  if( buildSlopesFromKnots and std::any_of(splinePointList.begin(), splinePointList.end(),
        [](const auto& point){ return not std::isfinite(point.x) or not std::isfinite(point.y); }) ){
    return nullptr;
  }
  const bool responsesChanged = checkDialPointList(splinePointList);

  std::unique_ptr<DialBase> out;

  if( makeDialShortCircuit(splinePointList, out) ) {
    // dial short circuit has been processed
    return out;
  }

  ////////////////////////////////////////////////////////////////
  // Compute slopes from the final knots when they were not read from ROOT
  // or when the response limits changed the ordinates.
  if     ( splType == "catmull-rom" ){ DialUtils::fillCatmullRomSlopes(splinePointList); }
  else if( splType == "akima" ){ DialUtils::fillAkimaSlopes(splinePointList); }
  else if( splType != "ROOT" and (buildSlopesFromKnots or responsesChanged) ){
    const auto spline = DialUtils::buildTSpline3(splinePointList);
    for( auto& point : splinePointList ){
      point.slope = spline.Derivative(point.x);
      if( not std::isfinite(point.slope) ){ return nullptr; }
    }
  }

  ///////////////////////////////////////////////////////////
  // Create the right kind low level spline class base on all of the previous
  // queries.  This is pushing the if-elseif-elseif limit so watch for when it
  // should change to the do-while-false idiom.  Make sure the individual
  // conditionals are less than 10 lines.
  ///////////////////////////////////////////////////////////
  if      ( splType == "ROOT" ){
    // The ROOT implementation of the spline has been explicitly requested, so
    // use it.
    auto rootSpline = std::make_unique<RootSpline>();
    rootSpline->buildDial(splinePointList);
    out = std::move(rootSpline);
  }
  else {

    bool isMonotonic = ( _dialOptions_.find("monotonic") != std::string::npos );

    // If there are only two points, then force a catmull-rom.  This could be
    // handled using a graph, but Catmull-Rom is fast, and works better with the
    // GPU.  The isMonotonic is forced to false so that this uses CompactSpline
    // instead of MonotonicSpline.
    // NOTE: THIS SHOULD NOT HAPPEN -> <= 2 points graphs should be intercepted before
    if( splinePointList.size() <= 2 ){ splType = "catmull-rom"; isMonotonic = false; }

    if( splType == "catmull-rom" ){
      // Catmull-Rom is handled as a special case because it ignores the slopes,
      // and has an explicit monotonic implementatino.  It also must have
      // uniformly spaced knots.
      if( not DialUtils::isUniform(splinePointList, uniformityTolerance) ){
        LogError << "Catmull-rom splines need a uniformly spaced points"
                 << " Dial: " << getTitle()
                 << std::endl;
        double step = (splinePointList.back().x-splinePointList.front().x)/(static_cast<double>(splinePointList.size())-1.);
        for (int i = 0; i<splinePointList.size()-1; ++i) {
          LogError << i << " --  X: " << splinePointList[i].x
                   << " X+1: " << splinePointList[i+1].x
                   << " step: " << step
                   << " error: " << splinePointList[i+1].x - splinePointList[i].x - step
                   << std::endl;
        }
        // If the user specified a tolerance then crash, otherwise trust the
        // user knows that it's not uniform and continue.
        LogThrowIf(uniformityTolerance != defUniformityTolerance, "Invalid catmull-rom inputs -- Nonuniform spacing");
      }

      if( isMonotonic ) {
        // MonotonicSpline class is CATMULL-ROM with MONOTONIC option -> TODO: make that explicit in the class name
        auto monotonicSpline = std::make_unique<MonotonicSpline>();
        monotonicSpline->buildDial(splinePointList);
        out = std::move(monotonicSpline);
      }
      else {
        auto compactSpline = std::make_unique<CompactSpline>();
        compactSpline->buildDial(splinePointList);
        out = std::move(compactSpline);
      }
    }
    else{
      ////////////////////////////////////////////////////////////////
      // Check if the spline is supposed to be monotonic and condition the slopes
      // if necessary.  The Catmull-Rom
      // splines have a special implementation for monotonic splines, so save a
      // flag that can be checked later.
      ////////////////////////////////////////////////////////////////
      if( isMonotonic ) {
        DialUtils::applyMonotonicCondition(splinePointList);
      }

      if( DialUtils::isUniform(splinePointList, uniformityTolerance) ){
        // Haven't matched a specific special case, but we have uniformly spaced
        // knots so we can use the faster UniformSpline implementation.
        auto uniformSpline = std::make_unique<UniformSpline>();
        uniformSpline->buildDial(splinePointList);
        out = std::move(uniformSpline);
      }
      else {
        // Haven't matched a specific special case, and the knots are not
        // uniformly spaced, so we have to use the GeneralSpline implemenatation
        // which can handle any kind of cubic spline.
        auto generalSpline = std::make_unique<GeneralSpline>();
        generalSpline->buildDial(splinePointList);
        out = std::move(generalSpline);
      }
    }

  }

  // A two-point Graph is an affine response and retains the original domain.
  // Check the effective spline slopes as well as the knot coordinates.
  if( splType != "ROOT" and isAffine(splinePointList, true)
      and (dynamic_cast<const GeneralSpline*>(out.get()) != nullptr
           or DialUtils::isUniform(splinePointList, 64 * std::numeric_limits<double>::epsilon())) ){
    return makeGraphDial(splinePointList);
  }

  // Pass the ownership without any constraints!
  return out;

}
std::unique_ptr<DialBase> DialCollection::makeSurfaceDial(const TObject* src_) const{
  // always returns an invalid ptr if
  if( src_ == nullptr ){ return nullptr; }

  auto* srcObject = dynamic_cast<const TH2*>(src_);

  LogThrowIf(srcObject == nullptr, "Surface dial initializers must be a TH2");

  // Stuff the created dial into a unique_ptr, so it will be properly deleted
  // in the event of an exception.
  std::unique_ptr<DialBase> dialBase;

  if (_dialOptions_ == "Bilinear") {
    // Basic coding: Give a hint to the reader and put likely branch "first".
    // Do we really expect the cached version more than the uncached?
    auto bilinear = std::make_unique<Bilinear>();
    bilinear->buildDial(*srcObject);
    dialBase = std::move(bilinear);
  }
  else if (_dialOptions_ == "Bicubic") {
    auto bicubic = std::make_unique<Bicubic>();
    bicubic->buildDial(*srcObject);
    dialBase = std::move(bicubic);
  }

  if (not dialBase) {
    LogError << "Invalid dialSubType value: " << _dialOptions_ << std::endl;
    LogError << "Valid dialSubType values are: Bilinear, Bicubic" << std::endl;
    LogThrow("Invalid Surface dialSubType");
  }

  // Pass the ownership without any constraints!
  return dialBase;
}

bool DialCollection::checkDialPointList(std::vector<DialUtils::DialPoint>& pointList_) const{

  if( _definitionRange_.hasBound() and not std::all_of(pointList_.begin(), pointList_.end(), [&](DialUtils::DialPoint dialPoint){ return _definitionRange_.isInBounds(dialPoint.x); }) ){
    auto temp{pointList_}; temp.clear();
    for( auto& point : pointList_ ) {
      if( not _definitionRange_.isInBounds(point.x) ){ continue; }
      temp.emplace_back(point);
    }
    pointList_ = std::move(temp);
  }

  std::sort(pointList_.begin(), pointList_.end(),
    [](const DialUtils::DialPoint& a_, const DialUtils::DialPoint& b_){
      return a_.x < b_.x; // a goes first?
    });

  bool responsesChanged{false};
  if( _knotResponseLimits_.hasBound() ){
    for( auto& point : pointList_ ){
      if( _knotResponseLimits_.isBelowMin(point.y) ){
        point.y = _knotResponseLimits_.min;
        responsesChanged = true;
      }
      if( _knotResponseLimits_.isAboveMax(point.y) ){
        point.y = _knotResponseLimits_.max;
        responsesChanged = true;
      }
    }
  }

  if( _mirrorDefinitionRange_.hasBound() ){
    // TODO: process mirroring options
    LogExit("_mirrorDefinitionRange_ not implemented yet.");
  }

  return responsesChanged;
}
bool DialCollection::makeDialShortCircuit(const std::vector<DialUtils::DialPoint>& pointList_, std::unique_ptr<DialBase>& dial_) const{
  dial_ = nullptr;

  if( pointList_.empty() ){ return true; }

  if( pointList_.size() == 1 or DialUtils::isFlat(pointList_) ){
    // it's flat, let's shortcut

    if( not _isCompositeNode_
        and (_applyToVariable_.empty() or _variableResponseMode_ == VariableResponseMode::Multiply)
        and std::abs( pointList_[0].y - 1.0 ) < 2 * std::numeric_limits<float>::epsilon()
        and _responseSupervisor_.process(1.) == 1. ){
      // one! no need for a dial
      if(_verboseShortCircuit_){ _verboseShortCircuitStr_ = "No dial: response is always 1."; }
      return true;
    }

    // Do the unique_ptr dance in case there are exceptions.
    auto dialBase = std::make_unique<Shift>();
    dialBase->setShiftValue(pointList_[0].y);
    dial_ = std::move(dialBase);
    if(_verboseShortCircuit_){ _verboseShortCircuitStr_ = "Shift dial: response is flat."; }
    return true;
  }

#define SHORT_CIRCUIT_SMALL_SPLINES
#ifdef  SHORT_CIRCUIT_SMALL_SPLINES
  if( pointList_.size() <= 2 ) {
    if(_verboseShortCircuit_){ _verboseShortCircuitStr_ = "Graph dial: 2 points dial."; }
    dial_ = makeGraphDial(pointList_);
    return true;
  }
#endif

  return false;
}
std::unique_ptr<DialBase> DialCollection::makeGraphDial(const std::vector<DialUtils::DialPoint>& pointList_) const{

  if( pointList_.empty() or pointList_.size() == 1 ){
    // for sure, it's a short circuit
    std::unique_ptr<DialBase> out{nullptr};
    makeDialShortCircuit(pointList_, out);
    return out;
  }

  auto dial = std::make_unique<Graph>();
  if( isAffine(pointList_, false) ){
    if( _allowDialExtrapolation_ and std::all_of(pointList_.begin(), pointList_.end(),
          [](const DialUtils::DialPoint& point_){ return point_.x == point_.y; }) ){
      return std::make_unique<Norm>();
    }
    dial->buildDial(std::vector<DialUtils::DialPoint>{pointList_.front(), pointList_.back()});
  }
  else{ dial->buildDial(pointList_); }
  return dial;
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
