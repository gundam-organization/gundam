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
  struct Output {
    int nodeIndex;
    std::string variable;
    std::string mode;
  };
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
    const NodeSettings* get(const DialInterface& interface_, size_t inputCount_,
        const std::optional<DialInputBuffer::ParameterReference::MirrorEdges>& mirror_,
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
    std::optional<DialInputBuffer::ParameterReference::MirrorEdges> mirrorEdges;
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
  [[nodiscard]] bool hasAnalyticGradient() const override;
  [[nodiscard]] double evalGradient(const DialInputBuffer& input_, int iInput_) const override;
  [[nodiscard]] std::vector<double> evalGradients(const DialInputBuffer& input_) const override;
  [[nodiscard]] std::string getSummary() const override;

  auto& getNodes(){
    if( _definition_.use_count() != 1 ){ _definition_ = std::make_shared<Definition>(*_definition_); }
    return _definition_->nodes;
  }
  [[nodiscard]] const auto& getNodes() const { return _definition_->nodes; }
  [[nodiscard]] const auto& getEvaluationOrder() const { return _definition_->evaluationOrder; }
  [[nodiscard]] const auto& getOutputs() const { return _definition_->outputs; }
  [[nodiscard]] std::vector<double> evalOutputs(const DialInputBuffer& input_) const;
  [[nodiscard]] std::vector<double> evalOutputGradients(const DialInputBuffer& input_, int nodeIndex_) const;
  void prepareEventInputs(const std::vector<DialCollection>& collections_);
  [[nodiscard]] int getOutputIndex() const { return _outputIndex_; }
  [[nodiscard]] bool isBound() const { return _isBound_; }
  [[nodiscard]] int getInputCount() const { return _inputCount_; }
  auto& getNodeBindings(){ return _nodeBindings_; }
  [[nodiscard]] const auto& getNodeBindings() const { return _nodeBindings_; }
  [[nodiscard]] const double* getNodeEventValues(const NodeBinding& binding_) const;
  [[nodiscard]] double getNodeEventValue(int nodeIndex_, std::size_t eventIndex_) const;
  void bind(const std::function<const DialInterface*(int)>& findInterface_, const Event* event_ = nullptr,
            const std::function<const DialCollection&(int)>& findCollection_ = {});

private:
  [[nodiscard]] DialInputBuffer makeNodeInputs(const Node& node_, const NodeBinding& binding_, const DialInputBuffer& input_,
      const std::vector<double>& responses_, std::vector<double>* mirrorGradients_ = nullptr) const;
  [[nodiscard]] std::vector<double> evalNodes(const DialInputBuffer& input_) const;
  [[nodiscard]] DialInputBuffer bindEventInputs(int index_, const DialInputBuffer& input_) const;
  int _inputCount_{0};
  int _outputIndex_{-1};
  bool _isBound_{false};
  // Definition copies detach only during collection setup. Event bindings keep
  // their own curves and response settings while sharing the complete graph.
  struct Definition {
    std::vector<Node> nodes;
    std::vector<int> evaluationOrder;
    std::vector<Output> outputs;
    struct EventInput {
      std::string name;
      DialInputBuffer::ParameterReference::MirrorEdges mirror;
    };
    std::vector<EventInput> eventInputs;
    std::vector<std::vector<std::size_t>> eventInputIndices;
  };
  std::shared_ptr<Definition> _definition_{std::make_shared<Definition>()};
  std::vector<NodeBinding> _nodeBindings_;
  std::vector<double> _eventValues_;
};

// Each scalar dial selects one output from the same event-bound graph.
class CompositeOutputDial : public DialBase {
public:
  class Evaluation {
  public:
    explicit Evaluation(std::shared_ptr<const CompositeDial> graph_) : _graph_(std::move(graph_)) {}
    [[nodiscard]] const CompositeDial& getGraph() const { return *_graph_; }
    double eval(const DialInputBuffer& input_, std::size_t output_);

  private:
    std::shared_ptr<const CompositeDial> _graph_;
    std::mutex _mutex_;
    std::uint64_t _revision_{0};
    std::vector<double> _inputs_;
    std::vector<double> _responses_;
  };

  CompositeOutputDial(std::shared_ptr<Evaluation> evaluation_, std::size_t output_)
      : _evaluation_(std::move(evaluation_)), _output_(output_) {}
  [[nodiscard]] const CompositeDial& getGraph() const { return _evaluation_->getGraph(); }
  [[nodiscard]] std::size_t getOutput() const { return _output_; }
  [[nodiscard]] std::unique_ptr<DialBase> clone() const override { return std::make_unique<CompositeOutputDial>(*this); }
  [[nodiscard]] std::string getDialTypeName() const override { return "CompositeOutput"; }
  [[nodiscard]] double evalResponse(const DialInputBuffer& input_) const override { return _evaluation_->eval(input_, _output_); }
  [[nodiscard]] bool hasAnalyticGradient() const override { return getGraph().hasAnalyticGradient(); }
  [[nodiscard]] std::vector<double> evalGradients(const DialInputBuffer& input_) const override;
  [[nodiscard]] double evalGradient(const DialInputBuffer& input_, int index_) const override {
    return evalGradients(input_).at(index_);
  }

private:
  std::shared_ptr<Evaluation> _evaluation_;
  std::size_t _output_;
};

#endif
