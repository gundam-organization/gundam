#ifndef GUNDAM_COMPOSITE_DIAL_H
#define GUNDAM_COMPOSITE_DIAL_H

#include "DialBase.h"
#include "DialInterface.h"
#include "EventFormula.h"
#include "ConfigUtils.h"

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

class DialCollection;

// The collection holds an unbound graph. EventDialCache binds each node to
// the ordinary dial selected for that event by DataDispenser.
class CompositeDial : public DialBase {
public:
  struct Input {
    std::string name;
    int bufferIndex{-1};
    int nodeIndex{-1};
    std::string eventVariable;
  };
  struct NodeSettings {
    DialResponseSupervisor supervisor;
    std::vector<DialInputBuffer::ParameterReference::MirrorEdges> mirrorEdges;
    std::shared_ptr<const EventFormula::Definition> eventFormula;
  };
  class NodeSettingsCache {
  public:
    const NodeSettings* get(
        const DialInterface& interface_,
        const std::optional<DialInputBuffer::ParameterReference::MirrorEdges>& configuredMirrorEdges_,
        size_t parameterInputCount_,
        const std::shared_ptr<const EventFormula::Definition>& eventFormula_);
  private:
    std::mutex _mutex_;
    std::vector<std::unique_ptr<const NodeSettings>> _entries_;
  };
  struct Node {
    std::string name;
    std::shared_ptr<const ConfigReader> config;
    std::vector<Input> inputs;
    int collectionIndex{-1};
    std::optional<DialInputBuffer::ParameterReference::MirrorEdges> configuredMirrorEdges;
    std::shared_ptr<NodeSettingsCache> settingsCache{std::make_shared<NodeSettingsCache>()};
  };
  struct NodeBinding {
    std::shared_ptr<const DialBase> dial;
    const NodeSettings* settings{nullptr}; // owned by the shared graph definition
    size_t firstEventValue{0};
  };

  CompositeDial(ConfigReader config_, const std::vector<std::string>& parameterNames_);
  CompositeDial(ConfigReader config_, int inputCount_, const std::function<int(const JsonType&)>& findInput_);
  [[nodiscard]] std::unique_ptr<DialBase> clone() const override { return std::make_unique<CompositeDial>(*this); }
  [[nodiscard]] std::string getDialTypeName() const override { return "Composite"; }
  [[nodiscard]] double evalResponse(const DialInputBuffer& input_) const override;
  [[nodiscard]] std::string getSummary() const override;

  auto& getNodes(){
    if( _definition_.use_count() != 1 ){ _definition_ = std::make_shared<Definition>(*_definition_); }
    return _definition_->nodes;
  }
  [[nodiscard]] const auto& getNodes() const { return _definition_->nodes; }
  [[nodiscard]] bool isBound() const { return _isBound_; }
  [[nodiscard]] int getInputCount() const { return _inputCount_; }
  [[nodiscard]] const auto& getNodeBindings() const { return _nodeBindings_; }
  [[nodiscard]] const double* getNodeEventValues(const NodeBinding& binding_) const;
  void bind(const std::function<const DialInterface*(int)>& findInterface_, const Event* event_ = nullptr,
            const std::function<const DialCollection&(int)>& findCollection_ = {});

private:
  int _inputCount_{0};
  int _outputIndex_{-1};
  bool _isBound_{false};
  // Collection setup detaches on modification; event copies share the graph.
  struct Definition {
    std::vector<Node> nodes;
    std::vector<int> evaluationOrder;
  };
  std::shared_ptr<Definition> _definition_{std::make_shared<Definition>()};
  std::vector<NodeBinding> _nodeBindings_;
  std::vector<double> _eventValues_;
};

#endif
