#include "CompositeDial.h"
#include "DialCollection.h"
#include "Bicubic.h"
#include "Bilinear.h"
#include "RootFormula.h"

#include "Logger.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>

CompositeDial::CompositeDial(ConfigReader config_, const std::vector<std::string>& parameterNames_)
    : CompositeDial(std::move(config_), int(parameterNames_.size()), [&](const JsonType& input_){
        const auto name = input_.at("parameterName").get<std::string>();
        const auto position = std::find(parameterNames_.begin(), parameterNames_.end(), name);
        return position == parameterNames_.end() ? -1 : int(std::distance(parameterNames_.begin(), position));
      }){}

CompositeDial::CompositeDial(ConfigReader config_, int inputCount_, const std::function<int(const JsonType&)>& findInput_)
    : _inputCount_(inputCount_){
  config_.clearFields();
  config_.defineFields({{"nodes"}, {"output"}, {"outputs"}});
  config_.checkConfiguration();
  auto nodes = config_.fetchValue<ConfigReader>("nodes");
  LogThrowIf(not nodes.getConfig().is_array() or nodes.getConfig().empty(),
             "Composite: nodes must be a non-empty list");
  std::map<std::string, int> nodeIndices;
  for( auto nodeConfig : nodes.loop() ){
    DialCollection::prepareConfig(nodeConfig);
    const auto name = nodeConfig.fetchValue<std::string>("name");
    LogThrowIf(name.empty() or nodeIndices.count(name), "Composite: empty or duplicate node name: " << name);
    nodeIndices[name] = int(_definition_->nodes.size());
    Node node;
    node.name = name;
    node.config = std::make_shared<ConfigReader>(nodeConfig);
    _definition_->nodes.emplace_back(std::move(node));
  }
  const auto findOutput = [&](const std::string& name){
    LogThrowIf(not nodeIndices.count(name), "Composite: unknown output node: " << name);
    return nodeIndices.at(name);
  };
  LogThrowIf(config_.hasField("output") == config_.hasField("outputs"),
             "Composite: specify exactly one of output and outputs");
  if( config_.hasField("output") ){
    _outputIndex_ = findOutput(config_.fetchValue<std::string>("output"));
  }
  else{
    auto outputs = config_.fetchValue<ConfigReader>("outputs");
    LogThrowIf(not outputs.getConfig().is_array() or outputs.getConfig().empty(),
               "Composite: outputs must be a non-empty list");
    for( auto output : outputs.loop() ){
      output.defineFields({{"node"}, {"applyToVariable"}, {"variableResponseMode"}});
      output.checkConfiguration();
      const auto variable = output.fetchValue("applyToVariable", std::string());
      LogThrowIf(variable.empty() and (output.hasField("applyToVariable") or output.hasField("variableResponseMode")),
                 "Composite: variable output requires a non-empty applyToVariable");
      const auto mode = output.fetchValue("variableResponseMode", std::string("Multiply"));
      LogThrowIf(mode != "Multiply" and mode != "Add" and mode != "Override",
                 "Composite: expected variableResponseMode Multiply, Add or Override");
      const auto node = findOutput(output.fetchValue<std::string>("node"));
      LogThrowIf(std::any_of(_definition_->outputs.begin(), _definition_->outputs.end(),
                           [&](const Output& other){ return other.variable == variable; }),
                 "Composite: duplicate output destination " << variable);
      _definition_->outputs.push_back({node, variable, mode});
    }
    _outputIndex_ = _definition_->outputs.front().nodeIndex;
  }
  for( auto& node : _definition_->nodes ){
    const auto inputs = node.config->fetchValue<ConfigReader>("dialInputList");
    const bool nested = node.config->fetchValue<DialCollection::DialType>("dialType") == DialCollection::DialType::Composite;
    LogThrowIf(not inputs.getConfig().is_array() or (inputs.getConfig().empty() and not nested),
               "Composite node " << node.name << ": dialInputList must be a non-empty list");
    for( auto source : inputs.loop() ){
      source.defineFields({{"name"}, {"parameterName"}, {"parameterIndex"}, {"parameterSetName"},
                           {"dialResponse"}, {"eventVariable"}});
      source.checkConfiguration();
      const int sourceCount = int(source.hasField("parameterName")) + int(source.hasField("parameterIndex"))
                              + int(source.hasField("dialResponse")) + int(source.hasField("eventVariable"));
      LogThrowIf(sourceCount != 1, "Composite node " << node.name << ": expected exactly one input source");
      Input input;
      if( node.config->fetchValue<DialCollection::DialType>("dialType") == DialCollection::DialType::Formula ){
        input.name = source.fetchValue("name", std::string());
        LogThrowIf(input.name.empty(), "Composite Formula input requires a name");
      }
      if( source.hasField("parameterName") or source.hasField("parameterIndex") ){
        input.bufferIndex = findInput_(source.getConfig());
        LogThrowIf(input.bufferIndex < 0 or input.bufferIndex >= _inputCount_,
                   "Composite: unresolved parameter input for node " << node.name);
      }
      else if( source.hasField("dialResponse") ){
        const auto dependency = source.fetchValue<std::string>("dialResponse");
        LogThrowIf(not nodeIndices.count(dependency),
                   "Composite node " << node.name << ": unknown dialResponse: " << dependency);
        input.nodeIndex = nodeIndices.at(dependency);
      }
      else{
        input.eventVariable = source.fetchValue<std::string>("eventVariable");
        input.eventVariable = GenericToolbox::trimString(input.eventVariable, " ");
        if( input.eventVariable.size() >= 2 and input.eventVariable.front() == '[' and input.eventVariable.back() == ']' ){
          input.eventVariable = input.eventVariable.substr(1, input.eventVariable.size() - 2);
        }
        LogThrowIf(input.eventVariable.empty(), "Composite node " << node.name << ": eventVariable must not be empty");
      }
      node.inputs.emplace_back(input);
    }
  }
  std::vector<int> state(_definition_->nodes.size(), 0);
  std::function<void(int)> visit = [&](int index_){
    LogThrowIf(state[index_] == 1, "Composite: dependency cycle at node " << _definition_->nodes[index_].name);
    if( state[index_] == 2 ){ return; }
    state[index_] = 1;
    for( const auto& input : _definition_->nodes[index_].inputs ){
      if( input.nodeIndex >= 0 ){ visit(input.nodeIndex); }
    }
    state[index_] = 2;
    _definition_->evaluationOrder.emplace_back(index_);
  };
  visit(_outputIndex_);
  for( const auto& output : getOutputs() ){ visit(output.nodeIndex); }
  // Reject disconnected nodes rather than loading and updating unused factories.
  LogThrowIf(_definition_->evaluationOrder.size() != _definition_->nodes.size(), "Composite: every node must contribute to output");
}

const CompositeDial::NodeSettings* CompositeDial::NodeSettingsCache::get(
    const DialInterface& interface_, size_t inputCount_,
    const std::optional<DialInputBuffer::ParameterReference::MirrorEdges>& mirror_,
    const std::shared_ptr<const EventFormula::Definition>& eventFormula_){
  const auto& supervisor = *interface_.getResponseSupervisorRef();
  const auto& inputs = interface_.getInputBufferRef()->getInputParameterIndicesList();
  LogThrowIf(not mirror_ and inputs.size() != inputCount_, "Composite node input buffer size mismatch");
  // Configured nodes use collection-wide mirroring, including response slots.
  // A directly bound interface can provide individual mirrors for each slot.
  const auto mirrorAt = [&](size_t index_) -> const auto& {
    return mirror_ ? *mirror_ : inputs[index_].mirrorEdges;
  };
  const auto equal = [](double left_, double right_){
    return left_ == right_ or (std::isnan(left_) and std::isnan(right_));
  };
  std::lock_guard<std::mutex> lock(_mutex_);
  for( const auto& settings : _entries_ ){
    if( settings->eventFormula != eventFormula_ or not settings->supervisor.isEquivalentTo(supervisor)
        or settings->mirrorEdges.size() != inputCount_ ){ continue; }
    bool matches = true;
    for( size_t index = 0; index < inputCount_; ++index ){
      const auto& stored = settings->mirrorEdges[index];
      const auto& requested = mirrorAt(index);
      if( not equal(stored.minValue, requested.minValue) or not equal(stored.range, requested.range) ){
        matches = false;
        break;
      }
    }
    if( matches ){ return settings.get(); }
  }
  auto settings = std::make_unique<NodeSettings>();
  settings->supervisor = supervisor;
  settings->eventFormula = eventFormula_;
  settings->mirrorEdges.reserve(inputCount_);
  for( size_t index = 0; index < inputCount_; ++index ){ settings->mirrorEdges.emplace_back(mirrorAt(index)); }
  return _entries_.emplace_back(std::move(settings)).get();
}

const double* CompositeDial::getNodeEventValues(const NodeBinding& binding_) const{
  if( binding_.settings->eventFormula == nullptr or not getOutputs().empty() ){ return nullptr; }
  return _eventValues_.data() + binding_.firstEventValue;
}

double CompositeDial::getNodeEventValue(int nodeIndex_, std::size_t eventIndex_) const {
  if( getOutputs().empty() ){
    return _eventValues_.at(_nodeBindings_.at(nodeIndex_).firstEventValue + eventIndex_);
  }
  return _eventValues_.at(_definition_->eventInputIndices.at(nodeIndex_).at(eventIndex_));
}

void CompositeDial::prepareEventInputs(const std::vector<DialCollection>& collections_){
  if( getOutputs().empty() ){ return; }
  auto& definition = *_definition_;
  definition.eventInputs.clear();
  definition.eventInputIndices.clear();
  definition.eventInputIndices.resize(definition.nodes.size());
  for( std::size_t index = 0; index < definition.nodes.size(); ++index ){
    const auto& collection = collections_.at(definition.nodes[index].collectionIndex);
    const auto& formula = collection.getEventFormulaDefinition();
    if( formula == nullptr ){ continue; }
    const auto& mirror = collection.getEventInputMirrorEdges();
    for( const auto& name : formula->eventVariables ){
      auto found = std::find_if(definition.eventInputs.begin(), definition.eventInputs.end(), [&](const auto& entry){
        return entry.name == name and
            ((std::isnan(entry.mirror.minValue) and std::isnan(mirror.minValue)) or
             (entry.mirror.minValue == mirror.minValue and entry.mirror.range == mirror.range));
      });
      const auto slot = std::size_t(found - definition.eventInputs.begin());
      if( found == definition.eventInputs.end() ){ definition.eventInputs.push_back({name, mirror}); }
      definition.eventInputIndices[index].push_back(slot);
    }
  }
}

DialInputBuffer CompositeDial::bindEventInputs(int index_, const DialInputBuffer& input_) const{
  const auto& binding = _nodeBindings_[index_];
  const auto& formula = *binding.settings->eventFormula;
  if( getOutputs().empty() ){ return EventFormula::bindInputs(formula, getNodeEventValues(binding), input_); }
  std::vector<double> values;
  values.reserve(formula.inputs.size());
  const auto& indices = _definition_->eventInputIndices[index_];
  for( const auto& source : formula.inputs ){
    values.push_back(source.eventIndex >= 0 ? _eventValues_[indices.at(source.eventIndex)]
                                           : input_.getInputBuffer().at(source.parameterIndex));
  }
  DialInputBuffer buffer;
  buffer.setInputValues(std::move(values));
  return buffer;
}

void CompositeDial::bind(const std::function<const DialInterface*(int)>& findInterface_, const Event* event_,
                        const std::function<const DialCollection&(int)>& findCollection_){
  _isBound_ = false;
  _eventValues_.clear();
  _nodeBindings_.resize(_definition_->nodes.size());
  if( event_ != nullptr and not getOutputs().empty() ){
    _eventValues_.reserve(_definition_->eventInputs.size());
    for( const auto& input : _definition_->eventInputs ){
      _eventValues_.push_back(EventFormula::readEventValue(input.name, *event_, input.mirror));
    }
  }
  else if( event_ != nullptr ){
    size_t eventValueCount{0};
    for( const auto& node : _definition_->nodes ){
      const auto& formula = findCollection_(node.collectionIndex).getEventFormulaDefinition();
      if( formula != nullptr ){ eventValueCount += formula->eventVariables.size(); }
    }
    _eventValues_.reserve(eventValueCount);
  }
  for( size_t index = 0; index < _definition_->nodes.size(); ++index ){
    const auto& node = _definition_->nodes[index];
    auto& binding = _nodeBindings_[index];
    const auto* interface = findInterface_(node.collectionIndex);
    LogThrowIf(interface == nullptr or interface->getDialBaseRef() == nullptr,
               "Composite: node " << node.name << " has no dial for this event (dataset, condition, bin or empty dial)");
    if( const auto* composite = dynamic_cast<const CompositeDial*>(interface->getDialBaseRef());
        composite != nullptr and not composite->isBound() ){
      auto bound = std::make_shared<CompositeDial>(*composite);
      bound->bind(findInterface_, event_, findCollection_);
      binding.dial = std::move(bound);
    }
    else{ binding.dial = interface->getDial().dialPtr; }
    const auto parameterInputCount = std::count_if(node.inputs.begin(), node.inputs.end(),
        [](const Input& input_){ return input_.eventVariable.empty(); });
    std::shared_ptr<const EventFormula::Definition> eventFormula;
    if( event_ != nullptr ){
      const auto& collection = findCollection_(node.collectionIndex);
      eventFormula = collection.getEventFormulaDefinition();
      if( eventFormula != nullptr and getOutputs().empty() ){
        binding.firstEventValue = _eventValues_.size();
        EventFormula::appendEventValues(_eventValues_, *eventFormula, *event_, collection.getEventInputMirrorEdges());
      }
    }
    binding.settings = node.settingsCache->get(*interface, parameterInputCount, node.mirrorEdges, eventFormula);
    const auto type = node.config->fetchValue<std::string>("dialType");
    const bool surface = dynamic_cast<const Bilinear*>(binding.dial.get()) != nullptr
                         or dynamic_cast<const Bicubic*>(binding.dial.get()) != nullptr;
    LogThrowIf((surface or type == "Surface") and node.inputs.size() != 2,
               "Composite node " << node.name << ": Surface requires exactly two inputs");
    LogThrowIf((type == "Normalization" or type == "Norm" or type == "Graph" or type == "Spline")
               and node.inputs.size() != 1,
               "Composite node " << node.name << ": " << type << " requires exactly one input");
    if( const auto* formula = dynamic_cast<const RootFormula*>(binding.dial.get()) ){
      LogThrowIf(formula->getInputCount() != node.inputs.size(),
                 "Composite node " << node.name << ": named input count mismatch");
    }
  }
  _isBound_ = true;
}

DialInputBuffer CompositeDial::makeNodeInputs(
    const Node& node_, const NodeBinding& binding_, const DialInputBuffer& input_, const std::vector<double>& responses_,
    std::vector<double>* mirrorGradients_) const {
  std::vector<double> values;
  values.reserve(node_.inputs.size());
  size_t iParameter = 0;
  for( const auto& source : node_.inputs ){
    // EventFormula supplies its loaded event values itself.
    if( not source.eventVariable.empty() ){ continue; }
    double value = source.bufferIndex >= 0 ? input_.getInputBuffer()[source.bufferIndex]
                                          : responses_[source.nodeIndex];
    const auto& edges = binding_.settings->mirrorEdges[iParameter++];
    double slope = 1.;
    if( not std::isnan(edges.minValue) ){
      const double raw = std::fmod(value - edges.minValue, 2 * edges.range);
      value = std::abs(raw);
      slope = raw < 0 ? -1. : 1.;
      if( value > edges.range ){
        value = 2 * edges.range - value;
        slope = -slope;
      }
      value += edges.minValue;
    }
    values.emplace_back(value);
    if( mirrorGradients_ != nullptr ){ mirrorGradients_->emplace_back(slope); }
  }
  DialInputBuffer buffer;
  buffer.setInputValues(std::move(values));
  return buffer;
}

std::vector<double> CompositeDial::evalNodes(const DialInputBuffer& input_) const {
  LogThrowIf(not _isBound_, "Composite: graph has not been bound to an event");
  LogThrowIf(input_.getBufferSize() != _inputCount_, "Composite: input count mismatch");
  std::vector<double> responses(_definition_->nodes.size());
  for( int index : _definition_->evaluationOrder ){
    const auto& node = _definition_->nodes[index];
    const auto& binding = _nodeBindings_[index];
    auto buffer = makeNodeInputs(node, binding, input_, responses);
    if( binding.settings->eventFormula ){
      buffer = bindEventInputs(index, buffer);
    }
    responses[index] = binding.settings->supervisor.process(binding.dial->evalResponse(buffer));
  }
  return responses;
}

double CompositeDial::evalResponse(const DialInputBuffer& input_) const {
  return evalNodes(input_)[_outputIndex_];
}

std::vector<double> CompositeDial::evalOutputs(const DialInputBuffer& input_) const {
  const auto nodes = evalNodes(input_);
  std::vector<double> responses;
  responses.reserve(getOutputs().size());
  for( const auto& output : getOutputs() ){ responses.push_back(nodes[output.nodeIndex]); }
  return responses;
}

bool CompositeDial::hasAnalyticGradient() const {
  LogThrowIf(not _isBound_, "Composite: analytic gradient requires an event-bound graph");
  for( int index : _definition_->evaluationOrder ){
    const auto& node = _definition_->nodes[index];
    const auto& binding = _nodeBindings_[index];
    try{
      LogThrowIf(binding.dial == nullptr or not binding.dial->hasAnalyticGradient(),
                 "Unsupported analytic gradient");
      for( const auto& edges : binding.settings->mirrorEdges ){
        LogThrowIf(not std::isnan(edges.minValue) and
                   (not std::isfinite(edges.minValue) or not std::isfinite(edges.range) or edges.range <= 0.),
                   "Invalid mirror bounds for composite gradient");
      }
    }
    catch( const std::exception& error ){
      // LogThrow stringifies its stream expression for what(), losing the
      // evaluated node name. Preserve the complete path for callers too.
      const std::string message = "Composite node " + node.name + ": " + error.what();
      LogError << message << std::endl;
      throw std::runtime_error(message);
    }
  }
  return true;
}

std::vector<double> CompositeDial::evalGradients(const DialInputBuffer& input_) const {
  return evalOutputGradients(input_, _outputIndex_);
}

std::vector<double> CompositeDial::evalOutputGradients(const DialInputBuffer& input_, int nodeIndex_) const {
  LogThrowIf(not _isBound_, "Composite: graph has not been bound to an event");
  LogThrowIf(input_.getBufferSize() != _inputCount_, "Composite: input count mismatch");
  // All scratch is call-local: bound curves and graphs may be shared by workers.
  std::vector<double> responses(_definition_->nodes.size());
  std::vector<DialInputBuffer> inputs(_definition_->nodes.size());
  std::vector<std::vector<double>> mirrorGradients(_definition_->nodes.size());
  std::vector<double> supervisorGradients(_definition_->nodes.size());
  for( int index : _definition_->evaluationOrder ){
    const auto& node = _definition_->nodes[index];
    const auto& binding = _nodeBindings_[index];
    inputs[index] = makeNodeInputs(node, binding, input_, responses, &mirrorGradients[index]);
    if( binding.settings->eventFormula ){
      inputs[index] = bindEventInputs(index, inputs[index]);
    }
    const double raw = binding.dial->evalResponse(inputs[index]);
    responses[index] = binding.settings->supervisor.process(raw);
    supervisorGradients[index] = binding.settings->supervisor.evalDerivative(raw);
  }
  std::vector<double> adjoints(_definition_->nodes.size(), 0.);
  std::vector<double> result(_inputCount_, 0.);
  adjoints.at(nodeIndex_) = 1.;
  for( auto position = _definition_->evaluationOrder.rbegin(); position != _definition_->evaluationOrder.rend(); ++position ){
    const int index = *position;
    if( supervisorGradients[index] == 0. or adjoints[index] == 0. ){ continue; }
    const auto& node = _definition_->nodes[index];
    const auto& binding = _nodeBindings_[index];
    std::vector<double> local;
    if( const auto& formula = binding.settings->eventFormula ){
      local.resize(mirrorGradients[index].size());
      for( size_t i = 0; i < local.size(); ++i ){
        local[i] = EventFormula::evalParameterGradient(*binding.dial, *formula, inputs[index], int(i));
      }
    }
    else { local = binding.dial->evalGradients(inputs[index]); }
    LogThrowIf(local.size() != mirrorGradients[index].size(),
               "Composite node " << node.name << ": gradient size mismatch");
    size_t iParameter = 0;
    for( const auto& source : node.inputs ){
      if( not source.eventVariable.empty() ){ continue; }
      const double contribution = adjoints[index] * supervisorGradients[index] * local[iParameter] * mirrorGradients[index][iParameter];
      ++iParameter;
      if( source.bufferIndex >= 0 ){ result[source.bufferIndex] += contribution; }
      else{ adjoints[source.nodeIndex] += contribution; }
    }
  }
  return result;
}

double CompositeDial::evalGradient(const DialInputBuffer& input_, int iInput_) const {
  LogThrowIf(iInput_ < 0 or iInput_ >= _inputCount_, "Composite: invalid gradient input index " << iInput_);
  return evalGradients(input_)[iInput_];
}

std::string CompositeDial::getSummary() const {
  std::stringstream ss;
  ss << "Composite: " << _definition_->nodes.size() << " nodes, output=" << _definition_->nodes[_outputIndex_].name;
  return ss.str();
}

double CompositeOutputDial::Evaluation::eval(const DialInputBuffer& input_, std::size_t output_){
  std::lock_guard<std::mutex> lock(_mutex_);
  const auto& values = input_.getInputBuffer();
  const bool sameValues = values.size() == _inputs_.size() and
      (values.empty() or std::memcmp(values.data(), _inputs_.data(), values.size() * sizeof(double)) == 0);
  if( _responses_.empty() or _revision_ != input_.getRevision() or not sameValues ){
    auto updated = _graph_->evalOutputs(input_);
    _inputs_ = values;
    _responses_ = std::move(updated);
    _revision_ = input_.getRevision();
  }
  return _responses_.at(output_);
}

std::vector<double> CompositeOutputDial::evalGradients(const DialInputBuffer& input_) const {
  const auto& graph = getGraph();
  return graph.evalOutputGradients(input_, graph.getOutputs().at(_output_).nodeIndex);
}
