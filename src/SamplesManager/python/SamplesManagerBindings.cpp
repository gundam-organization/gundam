#include "PythonInterface.h"
#include "SampleSet.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

#include <type_traits>

void PythonInterface::bindSamplesManager(pybind11::module_& module){
  pybind11::class_<EventUtils::Indices>(module, "EventIndices")
  .def_readwrite("dataset", &EventUtils::Indices::dataset)
  .def_readwrite("treeFile", &EventUtils::Indices::treeFile)
  .def_readwrite("sample", &EventUtils::Indices::sample)
  .def_readwrite("bin", &EventUtils::Indices::bin)
  .def_readwrite("entry", &EventUtils::Indices::entry)
  .def_readwrite("treeEntry", &EventUtils::Indices::treeEntry)
  .def("getSummary", &EventUtils::Indices::getSummary)
  ;

  pybind11::class_<EventUtils::Weights>(module, "EventWeights")
  .def_readwrite("base", &EventUtils::Weights::base)
  .def_readwrite("current", &EventUtils::Weights::current)
  .def("resetCurrentWeight", &EventUtils::Weights::resetCurrentWeight)
  .def("getSummary", &EventUtils::Weights::getSummary)
  ;

  pybind11::class_<VariableHolder>(module, "VariableHolder")
  .def("getVarAsDouble", &VariableHolder::getVarAsDouble)
  .def("setValue", [](VariableHolder& this_, const pybind11::object& value_){
    const auto& type = this_.get().getType();
    // Preserve the stored type and refresh the double cache via VariableHolder::set.
    if( type == typeid(bool) ){ this_.set(value_.cast<bool>()); }
    else if( type == typeid(char) ){
      using CharValue = std::conditional<std::is_signed<char>::value, signed char, unsigned char>::type;
      this_.set(static_cast<char>(value_.cast<CharValue>()));
    }
    else if( type == typeid(signed char) ){ this_.set(value_.cast<signed char>()); }
    else if( type == typeid(unsigned char) ){ this_.set(value_.cast<unsigned char>()); }
    else if( type == typeid(short) ){ this_.set(value_.cast<short>()); }
    else if( type == typeid(unsigned short) ){ this_.set(value_.cast<unsigned short>()); }
    else if( type == typeid(int) ){ this_.set(value_.cast<int>()); }
    else if( type == typeid(unsigned int) ){ this_.set(value_.cast<unsigned int>()); }
    else if( type == typeid(long) ){ this_.set(value_.cast<long>()); }
    else if( type == typeid(unsigned long) ){ this_.set(value_.cast<unsigned long>()); }
    else if( type == typeid(long long) ){ this_.set(value_.cast<long long>()); }
    else if( type == typeid(unsigned long long) ){ this_.set(value_.cast<unsigned long long>()); }
    else if( type == typeid(float) ){ this_.set(value_.cast<float>()); }
    else if( type == typeid(double) ){ this_.set(value_.cast<double>()); }
    else { throw pybind11::type_error("setValue requires a stored scalar numeric variable."); }
  }, pybind11::arg("value"), "Set a scalar variable, preserving its C++ type and refreshing its cached double.")
  .def("getValue", [](const VariableHolder& this_) -> pybind11::object {
    const auto& value = this_.get();
    const auto& type = value.getType();
    // Read integers directly to preserve precision beyond the double cache.
    if( type == typeid(char) ){ return pybind11::int_(value.getValue<char>()); }
    if( type == typeid(signed char) ){ return pybind11::int_(value.getValue<signed char>()); }
    if( type == typeid(unsigned char) ){ return pybind11::int_(value.getValue<unsigned char>()); }
    if( type == typeid(short) ){ return pybind11::int_(value.getValue<short>()); }
    if( type == typeid(unsigned short) ){ return pybind11::int_(value.getValue<unsigned short>()); }
    if( type == typeid(int) ){ return pybind11::int_(value.getValue<int>()); }
    if( type == typeid(unsigned int) ){ return pybind11::int_(value.getValue<unsigned int>()); }
    if( type == typeid(long) ){ return pybind11::int_(value.getValue<long>()); }
    if( type == typeid(unsigned long) ){ return pybind11::int_(value.getValue<unsigned long>()); }
    if( type == typeid(long long) ){ return pybind11::int_(value.getValue<long long>()); }
    if( type == typeid(unsigned long long) ){ return pybind11::int_(value.getValue<unsigned long long>()); }
    return pybind11::float_(this_.getVarAsDouble());
  }, "Return the stored integer exactly, or the cached double as a Python float.")
  ;

  pybind11::bind_vector<std::vector<VariableHolder>>(module, "VariableHolderList");

  pybind11::class_<VariableCollection>(module, "VariableCollection")
  .def("getNameList", [](const VariableCollection& this_){
    auto* nameListPtr = this_.getNameListPtr();
    if( nameListPtr == nullptr ){ return std::vector<std::string>{}; }
    return *this_.getNameListPtr();
  }, pybind11::return_value_policy::copy)
  .def("getVarList", pybind11::overload_cast<>(&VariableCollection::getVarList),
       pybind11::return_value_policy::reference_internal)
  .def("fetchVariable", pybind11::overload_cast<const std::string&>(&VariableCollection::fetchVariable),
       pybind11::return_value_policy::reference_internal)
  .def("findVarIndex", &VariableCollection::findVarIndex,
       pybind11::arg("leafName"),
       pybind11::arg("throwIfNotFound") = true)
  .def("empty", &VariableCollection::empty)
  .def("getSummary", &VariableCollection::getSummary)
  ;

  pybind11::class_<Event>(module, "Event")
  .def("getIndices", pybind11::overload_cast<>(&Event::getIndices),
       pybind11::return_value_policy::reference_internal)
  .def("getWeights", pybind11::overload_cast<>(&Event::getWeights),
       pybind11::return_value_policy::reference_internal)
  .def("getVariables", pybind11::overload_cast<>(&Event::getVariables),
       pybind11::return_value_policy::reference_internal)
  .def("getSize", &Event::getSize)
  .def("getEventWeight", &Event::getEventWeight)
  .def("getSummary", &Event::getSummary,
       pybind11::arg("printVars") = true)
  ;

  pybind11::bind_vector<std::vector<Event>>(module, "EventList");
  pybind11::class_<BinningResponse::BinFraction>(module, "BinFraction")
  .def_readonly("binIndex", &BinningResponse::BinFraction::binIndex)
  .def_readonly("fraction", &BinningResponse::BinFraction::fraction)
  ;

  pybind11::class_<BinningResponse::EventResponse>(module, "EventBinningResponse")
  .def_readonly("binFractions", &BinningResponse::EventResponse::binFractions)
  .def_readonly("outsideFraction", &BinningResponse::EventResponse::outsideFraction)
  ;

  pybind11::class_<Histogram::BinContent>(module, "HistogramBinContent")
  .def(pybind11::init())
  .def_readwrite("sumWeights", &Histogram::BinContent::sumWeights)
  .def_readwrite("sqrtSumSqWeights", &Histogram::BinContent::sqrtSumSqWeights)
  ;

  pybind11::bind_vector<std::vector<Histogram::BinContent>>(module, "HistogramBinContentList");

  pybind11::class_<Histogram::BinContext>(module, "HistogramBinContext")
  .def_property_readonly("bin", &Histogram::BinContext::getBin,
                         pybind11::return_value_policy::reference_internal)
  .def("getBin", &Histogram::BinContext::getBin,
       pybind11::return_value_policy::reference_internal)
  ;

  pybind11::bind_vector<std::vector<Histogram::BinContext>>(module, "HistogramBinContextList");

  pybind11::class_<Histogram>(module, "Histogram")
  .def("getNbBins", &Histogram::getNbBins)
  .def("getBinningId", &Histogram::getBinningId)
  .def("isBinningResponseEnabled", &Histogram::isBinningResponseEnabled)
  .def("evaluateBinningResponse", &Histogram::evaluateBinningResponse)
  .def("evaluateEventBinningResponse", &Histogram::evaluateEventBinningResponse)
  .def("getOutsideBinContent", pybind11::overload_cast<>(&Histogram::getOutsideBinContent), pybind11::return_value_policy::reference_internal)
  .def("refillHistogram", &Histogram::refillHistogram, pybind11::arg("iThread") = -1)
  .def("getBinContentList", pybind11::overload_cast<>(&Histogram::getBinContentList),
       pybind11::return_value_policy::reference_internal)
  .def("getBinContextList", pybind11::overload_cast<>(&Histogram::getBinContextList),
       pybind11::return_value_policy::reference_internal)
  ;

  pybind11::class_<Sample>(module, "Sample")
  .def("setUseDynamicBinning", &Sample::setUseDynamicBinning)
  .def("isUseDynamicBinning", &Sample::isUseDynamicBinning)
  .def("updateEventBinning", pybind11::overload_cast<>(&Sample::updateEventBinning),
       "Reassign events in a dynamic sample; propagate afterwards to refill its histogram.")
  .def("isEnabled", &Sample::isEnabled)
  .def("isEventMcThrowDisabled", &Sample::isEventMcThrowDisabled)
  .def("getIndex", &Sample::getIndex)
  .def("getName", &Sample::getName)
  .def("getSelectionCutsStr", &Sample::getSelectionCutsStr)
  .def("getSampleWeightFormulaStr", &Sample::getSampleWeightFormulaStr)
  .def("getHistogram", pybind11::overload_cast<>(&Sample::getHistogram), pybind11::return_value_policy::reference_internal)
  .def("getEventList", pybind11::overload_cast<>(&Sample::getEventList), pybind11::return_value_policy::reference_internal)
  .def("getSumWeights", &Sample::getSumWeights)
  .def("getNbBinnedEvents", &Sample::getNbBinnedEvents)
  .def("getSummary", &Sample::getSummary)
  ;

  pybind11::bind_vector<std::vector<Sample>>(module, "SampleList");

  pybind11::class_<SampleSet>(module, "SampleSet")
  .def("getSampleList", pybind11::overload_cast<>(&SampleSet::getSampleList),
       pybind11::return_value_policy::reference_internal)
  .def("getEventVariableNameList", pybind11::overload_cast<>(&SampleSet::getEventVariableNameList),
       pybind11::return_value_policy::reference_internal)
  .def("empty", &SampleSet::empty)
  .def("getNbOfEvents", &SampleSet::getNbOfEvents)
  .def("getSampleBreakdown", &SampleSet::getSampleBreakdown)
  .def("copyHistBinContentFrom", &SampleSet::copyHistBinContentFrom)
  ;
}
