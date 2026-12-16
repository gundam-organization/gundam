#ifndef GUNDAM_EVENT_FORMULA_H
#define GUNDAM_EVENT_FORMULA_H

#include "DialBase.h"

#include <memory>
#include <string>
#include <vector>

class Event;

// Binds a shared Formula dial to the loaded inputs of one event. Parameter
// values still come from the collection's ordinary, shared DialInputBuffer.
class EventFormula : public DialBase {
public:
  struct Input {
    int parameterIndex{-1};
    int eventIndex{-1};
  };
  struct Definition {
    std::vector<Input> inputs;
    std::vector<std::string> eventVariables;
  };

  EventFormula(const DialBase* formula_, std::shared_ptr<const Definition> definition_,
               const Event& event_, const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_);
  [[nodiscard]] std::unique_ptr<DialBase> clone() const override { return std::make_unique<EventFormula>(*this); }
  [[nodiscard]] std::string getDialTypeName() const override { return "EventFormula"; }
  [[nodiscard]] bool hasAnalyticGradient() const override;
  [[nodiscard]] double evalGradient(const DialInputBuffer& input_, int iInput_) const override;
  [[nodiscard]] double evalResponse(const DialInputBuffer& input_) const override;
  [[nodiscard]] std::string getSummary() const override;
  [[nodiscard]] const DialBase* getFormula() const{ return _formula_; }
  [[nodiscard]] const Definition& getDefinition() const{ return *_definition_; }
  [[nodiscard]] const std::vector<double>& getEventValues() const{ return _eventValues_; }

  [[nodiscard]] static double readEventValue(const std::string& name_, const Event& event_,
      const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_);
  static void appendEventValues(std::vector<double>& values_, const Definition& definition_, const Event& event_,
                                const DialInputBuffer::ParameterReference::MirrorEdges& mirrorEdges_);
  [[nodiscard]] static DialInputBuffer bindInputs(const Definition& definition_, const double* eventValues_,
                                                  const DialInputBuffer& input_);
  [[nodiscard]] static double evalParameterGradient(const DialBase& formula_, const Definition& definition_,
                                                      const DialInputBuffer& boundInput_, int parameterIndex_);

private:
  // Owned by the source DialCollection, like the input buffer and supervisor.
  const DialBase* _formula_;
  std::shared_ptr<const Definition> _definition_;
  std::vector<double> _eventValues_;
};

#endif
