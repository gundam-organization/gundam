#include "PythonInterface.h"
#include "ParameterGradient.h"
#include "ParametersManager.h"
#include "TMatrixDSym.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

void PythonInterface::bindParametersManager(pybind11::module_& module){
  pybind11::class_<ParameterGradient>(module, "ParameterGradient")
  .def(pybind11::init())
  .def("getValue", &ParameterGradient::getValue, pybind11::arg("parameter"))
  .def("resetValue", &ParameterGradient::resetValue, pybind11::arg("parameter"))
  ;

  pybind11::class_<Parameter>(module, "Parameter")
  .def("getName", &Parameter::getName)
  .def("getFullTitle", &Parameter::getFullTitle)
  .def("isEnabled", &Parameter::isEnabled)
  .def("isFixed", &Parameter::isFixed)
  .def("isPenaltyDisabled", &Parameter::isPenaltyDisabled)
  .def("isInDomain", &Parameter::isInDomain, pybind11::arg("value"), pybind11::arg("verbose") = false)
  .def("isValidValue", &Parameter::isValidValue)
  .def("toNormalizedValue", [](const Parameter& this_, double value_){
    return ParameterSet::toNormalizedParValue(value_, this_);
  }, pybind11::arg("value"))
  .def("isFree", &Parameter::isFree)
  .def("getStepSize", &Parameter::getStepSize)
  .def("getPriorValue", &Parameter::getPriorValue)
  .def("getStdDevValue", &Parameter::getStdDevValue)
  .def("getThrowValue", &Parameter::getThrowValue)
  .def("getParameterValue", &Parameter::getParameterValue)
  .def("getParameterLimits", [](const Parameter& this_){ return std::make_pair(this_.getParameterLimits().min, this_.getParameterLimits().max); })
  .def("getPhysicalLimits", [](const Parameter& this_){ return std::make_pair(this_.getPhysicalLimits().min, this_.getPhysicalLimits().max); })
  .def("getSummary", &Parameter::getSummary)
  .def("setParameterValue", &Parameter::setParameterValue, pybind11::arg("parameterValue"), pybind11::arg("force") = false)
  .def("setIsFixed", &Parameter::setIsFixed)
  ;

  pybind11::class_<TMatrixDSym, std::shared_ptr<TMatrixDSym>>(module, "TMatrixDSym")
  .def("GetNrows", &TMatrixDSym::GetNrows)
  .def("GetNcols", &TMatrixDSym::GetNcols)
  .def("__getitem__", [](const TMatrixDSym& this_, pybind11::tuple idx_){
    if( idx_.size() != 2 ){ throw pybind11::index_error("TMatrixDSym indices must be a tuple of two integers."); }
    return this_(idx_[0].cast<int>(), idx_[1].cast<int>());
  })
  .def("__setitem__", [](TMatrixDSym& this_, pybind11::tuple idx_, double value_){
    if( idx_.size() != 2 ){ throw pybind11::index_error("TMatrixDSym indices must be a tuple of two integers."); }
    this_(idx_[0].cast<int>(), idx_[1].cast<int>()) = value_;
  })
  ;

  pybind11::bind_vector<std::vector<Parameter>>(module, "ParameterList");
  pybind11::bind_vector<std::vector<Parameter*>>(module, "ParameterPtrList");

  pybind11::class_<ParameterSet>(module, "ParameterSet")
  .def(pybind11::init())
  .def("isEnabled", &ParameterSet::isEnabled)
  .def("isEnableEigenDecomp", &ParameterSet::isEnableEigenDecomp)
  .def("getName", &ParameterSet::getName)
  .def("getParameterList", pybind11::overload_cast<>(&ParameterSet::getParameterList), pybind11::return_value_policy::reference_internal)
  .def("getEigenParameterList", pybind11::overload_cast<>(&ParameterSet::getEigenParameterList), pybind11::return_value_policy::reference_internal)
  .def("getEffectiveParameterList", pybind11::overload_cast<>(&ParameterSet::getEffectiveParameterList), pybind11::return_value_policy::reference_internal)
  .def("getPriorCorrelationMatrix", pybind11::overload_cast<>(&ParameterSet::getPriorCorrelationMatrix, pybind11::const_))
  .def("getPriorCovarianceMatrix", pybind11::overload_cast<>(&ParameterSet::generatePriorCovarianceMatrix, pybind11::const_))
  .def("getPriorFullCovarianceMatrix", pybind11::overload_cast<>(&ParameterSet::getPriorFullCovarianceMatrix, pybind11::const_))
  .def("propagateOriginalToEigen", &ParameterSet::propagateOriginalToEigen)
  .def("propagateEigenToOriginal", &ParameterSet::propagateEigenToOriginal)
  ;

  pybind11::bind_vector<std::vector<ParameterSet>>(module, "ParameterSetList");

  pybind11::class_<ParametersManager>(module, "ParametersManager")
  .def(pybind11::init())
  .def("throwParameters", &ParametersManager::throwParameters)
  .def("exportParameterInjectorConfig", &ParametersManager::exportParameterInjectorConfig)
  .def("injectParameterValues", &ParametersManager::injectParameterValues)
  .def("injectParameterValues", [](ParametersManager& self, const std::string& jsonString){ self.injectParameterValues(JsonType::parse(jsonString)); })
  .def("getParameterSetsList", pybind11::overload_cast<>(&ParametersManager::getParameterSetsList), pybind11::return_value_policy::reference_internal)
  ;
}
