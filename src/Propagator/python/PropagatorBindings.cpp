#include "PythonInterface.h"
#include "Propagator.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

void PythonInterface::bindPropagator(pybind11::module_& module){
  pybind11::class_<Propagator>(module, "Propagator")
  .def(pybind11::init())
  .def("setIThrow", &Propagator::setIThrow)
  .def("getIThrow", &Propagator::getIThrow)
  .def("propagateParameters", &Propagator::propagateParameters)
  .def("getCpuPropagationTimings", [](const Propagator& this_){
    pybind11::dict timings;
    timings["dialUpdateSeconds"] = this_.getDialManager().getUpdateTimer().eval().count();
    timings["reweightSeconds"] = this_.reweightTimer.eval().count();
    timings["histogramFillSeconds"] = this_.refillHistogramTimer.eval().count();
    timings["additiveResponseSeconds"] = this_.additiveResponseTimer.eval().count();
    return timings;
  }, "Return original CPU stage times in seconds, averaged over the last ten propagations.")
  .def("throwToyParameters", &Propagator::throwToyParameters, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("throwStatErrors", &Propagator::throwStatErrors, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("updateEventSampleBinning", &Propagator::updateEventSampleBinning,
       "Reassign events in all dynamic samples; propagate afterwards to refill histograms.")
  .def("initialize", pybind11::overload_cast<>(&Propagator::initialize), pybind11::return_value_policy::reference)
  .def("getSampleSet", pybind11::overload_cast<>(&Propagator::getSampleSet), pybind11::return_value_policy::reference_internal)
  .def("getEventDialCache", pybind11::overload_cast<>(&Propagator::getEventDialCache), pybind11::return_value_policy::reference_internal)
  .def("getParametersManager", pybind11::overload_cast<>(&Propagator::getParametersManager), pybind11::return_value_policy::reference)
  .def("copyHistBinContentFrom", pybind11::overload_cast<const Propagator&>(&Propagator::copyHistBinContentFrom), pybind11::return_value_policy::reference)
  .def("writeParameterStateTree", &Propagator::writeParameterStateTree)
  ;
}
