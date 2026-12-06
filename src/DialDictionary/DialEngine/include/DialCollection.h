//
// Created by Adrien Blanchet on 29/11/2022.
//

#ifndef GUNDAM_DIALCOLLECTION_H
#define GUNDAM_DIALCOLLECTION_H

#include "DialBase.h"
#include "EventFormula.h"
#include "DialUtils.h"
#include "DialInterface.h"
#include "DialInputBuffer.h"
#include "DialResponseSupervisor.h"
#include "SampleSet.h"
#include "BinSet.h"
#include "BinningManager.h"

#include "GenericToolbox.Wrappers.h"

#include <vector>
#include <string>
#include <memory>
#include <sstream>
#include <mutex>
#include <unordered_map>

class DialCollection : public JsonBaseClass {

public:
#define ENUM_NAME DialType
#define ENUM_FIELDS \
  ENUM_FIELD( Unset, 0 ) \
  ENUM_FIELD( Norm ) \
  ENUM_FIELD( Graph ) \
  ENUM_FIELD( Spline ) \
  ENUM_FIELD( Surface ) \
  ENUM_FIELD( Formula ) \
  ENUM_FIELD( CompiledLibDial ) \
  ENUM_FIELD( Tabulated ) \
  ENUM_FIELD( Kriged ) \
  ENUM_FIELD( ExternalWeight ) \
  ENUM_FIELD( Composite )
#define ENUM_DICT \
   ENUM_DICT_ENTRY("Normalization", "Norm") \
   ENUM_DICT_ENTRY("RootFormula", "Formula") \
   ENUM_DICT_ENTRY("ExternalWeightResponse", "ExternalWeight")
#include "GenericToolbox.MakeEnum.h"
  MAKE_ENUM_JSON_INTERFACE(DialType);

#define ENUM_NAME VariableResponseMode
#define ENUM_FIELDS \
  ENUM_FIELD( Multiply ) \
  ENUM_FIELD( Add ) \
  ENUM_FIELD( Override )
#include "GenericToolbox.MakeEnum.h"
  MAKE_ENUM_JSON_INTERFACE(VariableResponseMode);

  static void prepareConfig(ConfigReader &config_);

public:
  DialCollection() = delete;
  explicit DialCollection(std::vector<ParameterSet> *targetParameterSetListPtr): _parameterSetListPtr_(targetParameterSetListPtr) {}

  // A base class for any specialized DialCollection data needed by a
  // particular implementation.  For example, the Tabulated dials use this to
  // keep track of the external libraries needed to fill the tables.
  struct CollectionData {
    CollectionData() = default;
    virtual ~CollectionData() = default;
  };

  // setters
  void setIndex(int index){ _index_ = index; }
  void setSupervisedParameterIndex(int supervisedParameterIndex){ _supervisedParameterIndex_ = supervisedParameterIndex; }
  void setSupervisedParameterSetIndex(int supervisedParameterSetIndex){ _supervisedParameterSetIndex_ = supervisedParameterSetIndex; }
  void setParameterSetList(std::vector<ParameterSet>* parameterSetList_){ _parameterSetListPtr_ = parameterSetList_; }
  void setIsCompositeNode(bool isCompositeNode_){ _isCompositeNode_ = isCompositeNode_; }
  void setCompositeParentIndex(int index_){ _compositeParentIndex_ = index_; }

  // const getters
  auto getSupervisedParameterSetIndex() const{ return _supervisedParameterSetIndex_; }

  // Query if this has one DialBaseObject per event, or if DialBaseObjects are
  // shared between events.  Used to decide how to attach to events in
  // DataDispenser.
  [[nodiscard]] bool isEventByEvent() const {return _isEventByEvent_;}

  // Raw TGraph memoization is valid only for immutable, shareable definitions.
  // ROOT splines and event-dependent factories retain their construction path.
  [[nodiscard]] bool canReuseGraphInput() const{
    return (_dialType_ == DialType::Graph or _dialType_ == DialType::Spline)
        and _dialOptions_.find("ROOT") == std::string::npos
        and _eventFormulaDefinition_ == nullptr
        and _dialInputBufferList_.size() == 1 and _dialResponseSupervisorList_.size() == 1;
  }

  // Check if the dial is enabled during this run
  [[nodiscard]] bool isEnabled() const{ return _isEnabled_; }
  [[nodiscard]] const auto& getEventFormulaDefinition() const{ return _eventFormulaDefinition_; }
  [[nodiscard]] DialInputBuffer::ParameterReference::MirrorEdges getEventInputMirrorEdges() const{
    return {_useMirrorDial_ ? _mirrorLowEdge_ : std::nan("unset"), _mirrorRange_};
  }
  [[nodiscard]] bool isCompositeNode() const{ return _isCompositeNode_; }
  [[nodiscard]] int getCompositeParentIndex() const{ return _compositeParentIndex_; }

  // Check if the DialBase should be allowed to calculate an extrapolation out
  // outside of the defined parameter bounds.
  [[nodiscard]] bool isAllowDialExtrapolation() const{ return _allowDialExtrapolation_; }

  // The location in the cache for this dialCollection that can be used to
  // indentify the collection.
  [[nodiscard]] int getIndex() const{ return _index_; }

  // If it exists, then this is the name of a leaf in the input file
  // containing data to weight the event in the entry.  This is empty if the
  // dial is not event-by-event, or if the dial is not based on a "spline"
  // (e.g. it might be an tabulated event-by-event dial).
  [[nodiscard]] const std::string &getDialLeafName() const{ return _dialLeafName_; }

  [[nodiscard]] bool hasDialBranchData() const{ return not _dialLeafName_.empty() or not _dialParameterValuesBranch_.empty(); }
  [[nodiscard]] const std::string& getDialParameterValuesBranch() const{ return _dialParameterValuesBranch_; }
  [[nodiscard]] const std::string& getDialResponsesBranch() const{ return _dialResponsesBranch_; }

  [[nodiscard]] const ConfigReader& getDialBinningConfig() const{ return _dialBinSet_.getConfig(); }
  [[nodiscard]] const Binning& getBinning() const{
    return _binning_.bins ? *_binning_.bins : _dialBinSet_.getBinList();
  }
  [[nodiscard]] BinningId getBinningId() const{ return _binning_.id; }
  [[nodiscard]] int getDialIndexForBin(int binPosition_) const{
    if( binPosition_ < 0 ){ return -1; }
    return _dialIndicesByBin_.empty() ? binPosition_ : _dialIndicesByBin_[binPosition_];
  }
  void registerBinning(BinningManager& manager_);
  void setDialBinSet(BinSet binSet_){ _dialBinSet_ = std::move(binSet_); }
  [[nodiscard]] const std::vector<std::string> &getDataSetNameList() const{ return _dataSetNameList_; }

  // A formula string to decide if the dial should be applied to an event.
  // The dial should be applied if this returns a non-zero value.
  [[nodiscard]] const std::string &getApplyConditionStr() const{ return _applyConditionStr_; }

  [[nodiscard]] auto& getDialType() const{ return _dialType_; }
  [[nodiscard]] auto& getDialOptions() const{ return _dialOptions_; }

  [[nodiscard]] const std::string& getApplyToVariable() const{ return _applyToVariable_; }
  [[nodiscard]] VariableResponseMode getVariableResponseMode() const{ return _variableResponseMode_; }

  // mutable getters

  // One interface per DialBase.  The interface groups the input buffer,
  // response supervisor, dialBase (what actually calculates the weight) into
  // a single object and provide the methods to calculate the dial weight.
  std::vector<DialInterface> &getDialInterfaceList(){ return _dialInterfaceList_; }
  const std::vector<DialInterface>& getDialInterfaceList() const{ return _dialInterfaceList_; }

  // The different sets of parameters to use for the interfaces.  There is a
  // single set of inputs for each DialBase in the collection, or a different
  // set of parameters for each DialBase (i.e. the number of DialInputBuffer
  // objects is 1, or _dialBaseList_.size()).  set, but for
  std::vector<DialInputBuffer> &getDialInputBufferList(){ return _dialInputBufferList_; }

  // non-trivial getters
  [[nodiscard]] bool isDatasetValid(const std::string& datasetName_) const;
  std::string getTitle() const;
  std::string getSummary(bool shallow_ = true) const;
  Parameter* getSupervisedParameter() const;
  ParameterSet* getSupervisedParameterSet() const;

  // core
  void clear();
  // Preserve static definitions, but discard state belonging to the previous load.
  void resetForLoad();

  // Called after the DialCollection has been fully initialized, and reclaims
  // any unused space.
  void resizeContainers();

  // After the DialCollection is fully initialized, setup all the pointers
  // in the DialInterface objects.  This is used after the size of the
  // DialCollection has changed to fix any pointer issues.
  void setupDialInterfaceReferences();
  void setupDialBinReferences();

  // Keep one interface per bin while sharing identical immutable curves.
  void deduplicateBinnedDials();

  // Update the dial collection.  Most dial collections don't need an update,
  // but this provides a handle for collections that precalculate values prior
  // to doing the event reweighting.  An example of that would be the
  // Tabulated dials (which can be used in implement things like oscillation
  // weights).  Update callbacks are std::function<void(DialCollection*)>, and
  // can be added with addUpdate();
  void update();

  // Add a dial collection update callback.  These are called in the order
  // that they are added.  They are activated by the "update()" method.
  void addUpdate(const std::function<void(DialCollection* dc)>& callback);

  // Check if the dial will need to be recalculated.  A recalculation
  // happens when a parameter value has changed since the last calculation.
  // This also checks if a dial has been masked, and flags that the
  // Dial calculation should be ignored.  That can only happen before the
  // reweight calculation has been "frozen".
  void updateInputBuffers();

  // Loading only: store a branch dial, reusing an identical lightweight dial.
  // Returns an interface index; no interface pointers may be retained while loading.
  // Optionally report whether the stored definition has a finite, shareable
  // signature. Norm/Shift signatures do not use the spline payload API.
  size_t storeEventDial(std::unique_ptr<DialBase> dial_, bool* hasFiniteSignature_ = nullptr);

  // Return the next preallocated slot. Thread safe for event dial factories.
  size_t getNextDialFreeSlot(){ return _dialFreeSlot_++; }
  size_t getDialFreeSlotIndex() const { return _dialFreeSlot_.getValue(); }

  // Provide access to a collection data.  The ownership is retained by
  // the collection.
  template <typename T>
  T* getCollectionData(int i=0) const {return dynamic_cast<T*>(_dialCollectionData_[i].get());}

  // Add an extra leaf name needed for this dial
  void addExtraLeafName(const std::string& leaf) {_globalDialExtraLeafNames_.emplace_back(leaf);}

  std::vector<std::string>& getExtraLeafNames() {return _globalDialExtraLeafNames_;}

  void invalidateCachedInputBuffers(){ for( auto& inputBuffer : _dialInputBufferList_ ){ inputBuffer.invalidateBuffers(); }}

  void printConfiguration() const;

  // methods to generate dials with factory
  std::unique_ptr<DialBase> makeDial() const;
  std::unique_ptr<DialBase> makeDial(const TObject* src_) const;
  std::unique_ptr<DialBase> makeDial(const ConfigReader& config_, const Bin* bin_ = nullptr) const;

protected:
  void configureImpl() override;
  void initializeImpl() override;

  void prepareCompositeInputs(ConfigReader& config_);
  [[nodiscard]] DialInputBuffer::ParameterReference resolveParameterInput(const JsonType& input_) const;
  bool initializeNormDialsWithParBinning();
  bool initializeDialsWithDefinition();
  bool initializeBinnedDials(const ConfigReader& dialsDefinition);
  bool initializeDialsWithTabulation(const ConfigReader& dialsDefinition);
  bool initializeDialsWithKriging(const ConfigReader& dialsDefinition);
  bool initializeDialsWithExternalWeight(const ConfigReader& dialsDefinition);

  void readVariableResponseConfig(const ConfigReader& config_);
  void readResponseSupervisorConfig(const ConfigReader& config_);
  void readParametersFromConfig(const ConfigReader &config_);
  ConfigReader fetchDialsDefinition(const ConfigReader &definitionsList_) const;

  // factory
  std::unique_ptr<DialBase> makeGraphDial(const TObject* src_) const;
  std::unique_ptr<DialBase> makeSplineDial(const TObject* src_) const;
  std::unique_ptr<DialBase> makeSurfaceDial(const TObject* src_) const;

  bool checkDialPointList(std::vector<DialUtils::DialPoint>& pointList_) const;
  bool makeDialShortCircuit(const std::vector<DialUtils::DialPoint>& pointList_, std::unique_ptr<DialBase>& dial_) const;
  std::unique_ptr<DialBase> makeGraphDial(const std::vector<DialUtils::DialPoint>& pointList_) const;

private:
  void growEventDialIndex();

  // parameters
  bool _isEventByEvent_{false};
  bool _isCompositeNode_{false};
  int _compositeParentIndex_{-1};
  bool _isEnabled_{true};
  bool _useMirrorDial_{false};
  bool _enableDialsSummary_{false};
  bool _allowDialExtrapolation_{true};
  int _index_{-1};
  DialResponseSupervisor _responseSupervisor_{};
  double _mirrorLowEdge_{std::nan("unset")};
  double _mirrorHighEdge_{std::nan("unset")};
  double _mirrorRange_{std::nan("unset")};
  std::string _applyConditionStr_{};
  std::string _dialLeafName_{};
  std::string _dialParameterValuesBranch_{};
  std::string _dialResponsesBranch_{};

  std::string _applyToVariable_{};
  VariableResponseMode _variableResponseMode_{VariableResponseMode::Multiply};

  DialType _dialType_{DialType::Norm}; // Graph, Spline...
  std::string _dialOptions_{}; // monotonic, catmull-rom...
  std::vector<std::string> _dataSetNameList_{};
  std::vector<std::string> _globalDialExtraLeafNames_{};
  GenericToolbox::Range _definitionRange_{std::nan("unset"),std::nan("unset")};
  GenericToolbox::Range _knotResponseLimits_{};
  GenericToolbox::Range _mirrorDefinitionRange_{std::nan("unset"),std::nan("unset")};

  // internal
  bool _verboseShortCircuit_{false};
  mutable std::string _verboseShortCircuitStr_{};
  int _supervisedParameterIndex_{-1};
  int _supervisedParameterSetIndex_{-1};
  BinSet _dialBinSet_{};
  BinningReference _binning_;
  std::vector<int> _dialIndicesByBin_;

  // One interface per DialBase.  The interface groups the input buffer,
  // response supervisor, dialBase (what actually calculates the weight) into
  // a single object and provide the methods to calculate the dial weight.
  std::vector<DialInterface> _dialInterfaceList_{};

  // The different sets of parameters to use for the interfaces.  There is a
  // single set of inputs for each DialBase in the collection, or a different
  // set of parameters for each DialBase (i.e. the number of DialInputBuffer
  // objects is 1, or _dialBaseList_.size()).  set, but for
  std::vector<DialInputBuffer> _dialInputBufferList_{};
  std::shared_ptr<const EventFormula::Definition> _eventFormulaDefinition_{};

  // The response supervisors (which apply an upper and lower clamp).  There
  // is a single supervisor for all the interfaces, or one for each
  // DialBase object in the collection (just like for the
  // _dialInputBufferList_.
  std::vector<DialResponseSupervisor> _dialResponseSupervisorList_{};

  GenericToolbox::Atomic<size_t> _dialFreeSlot_{0};
  GenericToolbox::NoCopyWrapper<std::mutex> _eventDialMutex_{};
  // Flat, open-addressed loading index: avoid a heap allocation per unique dial.
  // The full signature is still compared before two interfaces are shared.
  struct EventDialIndexEntry{
    size_t hash{0};
    size_t interfaceIndex{size_t(-1)};
  };
  std::vector<EventDialIndexEntry> _eventDialIndex_{};
  size_t _eventDialIndexSize_{0};
  size_t _reusedEventDials_{0};

  // A pointer to dial specific data
  std::vector<std::shared_ptr<DialCollection::CollectionData>>  _dialCollectionData_;

  // The callbacks for this dial collection
  std::vector<std::function<void(DialCollection*)>> _dialCollectionCallbacks_;

  // external refs
  std::vector<ParameterSet>* _parameterSetListPtr_{nullptr};

};
#endif //GUNDAM_DIALCOLLECTION_H

// Local Variables:
// mode:c++
// c-basic-offset:2
// End:
