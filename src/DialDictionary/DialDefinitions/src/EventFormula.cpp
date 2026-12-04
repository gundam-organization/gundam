#include "EventFormula.h"
#include "RootFormula.h"
#include "Event.h"

#include "Logger.h"

#include <cmath>
#include <sstream>
#include <utility>

EventFormula::EventFormula(const DialBase* formula_, std::shared_ptr<const Definition> definition_,
                           const Event& event_, const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_)
    : _formula_(formula_), _definition_(std::move(definition_)) {
  const auto* formula = dynamic_cast<const RootFormula*>(_formula_);
  LogThrowIf(formula == nullptr or _definition_ == nullptr, "EventFormula requires a Formula and an input definition");
  LogThrowIf(formula->getInputCount() != _definition_->inputs.size(),
             "EventFormula: named input count mismatch");
  _eventValues_.reserve(_definition_->eventVariables.size());
  appendEventValues(_eventValues_, *_definition_, event_, mirrorEdges_);
}
void EventFormula::appendEventValues(std::vector<double>& values_, const Definition& definition_, const Event& event_,
                                     const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_){
  for( const auto& name : definition_.eventVariables ){
    values_.push_back(readEventValue(name, event_, mirrorEdges_));
  }
}

double EventFormula::readEventValue(const std::string& name_, const Event& event_,
                                   const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_){
  const auto& variables = event_.getVariables();
  const auto index = variables.findVarIndex(name_, false);
  LogThrowIf(index < 0,
             "EventFormula: missing eventVariable \"" << name_ << "\" on event " << event_);
  double value = variables.getVarList().at(index).getVarAsDouble();
  if( not std::isnan(mirrorEdges_.minValue) ){
    value = std::abs(std::fmod(value - mirrorEdges_.minValue, 2 * mirrorEdges_.range));
    if( value > mirrorEdges_.range ){ value = 2 * mirrorEdges_.range - value; }
    value += mirrorEdges_.minValue;
  }
  return value;
}

DialInputBuffer EventFormula::bindInputs(const Definition& definition_, const double* eventValues_,
                                        const DialInputBuffer& input_){
  std::vector<double> values;
  values.reserve(definition_.inputs.size());
  for( const auto& source : definition_.inputs ){
    values.emplace_back(source.eventIndex >= 0 ? eventValues_[source.eventIndex]
                                             : input_.getInputBuffer().at(source.parameterIndex));
  }
  DialInputBuffer buffer;
  buffer.setInputValues(std::move(values));
  return buffer;
}

double EventFormula::evalResponse(const DialInputBuffer& input_) const {
  return _formula_->evalResponse(bindInputs(*_definition_, _eventValues_.data(), input_));
}

bool EventFormula::hasAnalyticGradient() const {
  return _formula_->hasAnalyticGradient();
}

double EventFormula::evalGradient(const DialInputBuffer& input_, int iInput_) const {
  if( iInput_ < 0 or size_t(iInput_) >= input_.getInputBuffer().size() ){ return 0.; }
  return evalParameterGradient(*_formula_, *_definition_, bindInputs(*_definition_, _eventValues_.data(), input_), iInput_);
}
double EventFormula::evalParameterGradient(const DialBase& formula_, const Definition& definition_,
                                           const DialInputBuffer& boundInput_, int parameterIndex_){
  double gradient{0.};
  // The caller indexes the collection's parameter-only input buffer. Map it
  // into the formula's mixed layout and keep loaded event values constant.
  for( size_t i = 0; i < definition_.inputs.size(); ++i ){
    const auto& source = definition_.inputs[i];
    if( source.eventIndex < 0 and source.parameterIndex == parameterIndex_ ){
      gradient += formula_.evalGradient(boundInput_, int(i));
    }
  }
  return gradient;
}

std::string EventFormula::getSummary() const {
  std::stringstream ss;
  ss << _formula_->getSummary() << ", loaded event inputs: ";
  for( size_t i = 0 ; i < _eventValues_.size() ; ++i ){
    if( i != 0 ){ ss << ", "; }
    ss << _definition_->eventVariables[i] << "=" << _eventValues_[i];
  }
  return ss.str();
}
