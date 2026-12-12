#include "PythonInterface.h"
#include "ParameterGradient.h"
#include "LikelihoodInterface.h"
#include "ParameterScanner.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

void PythonInterface::bindStatisticalInference(pybind11::module_& module){
  auto likelihoodInterfaceClass = pybind11::class_<LikelihoodInterface>(module, "LikelihoodInterface");

  auto dataTypeClass = pybind11::class_<LikelihoodInterface::DataType>(likelihoodInterfaceClass, "DataType")
  .def(pybind11::init())
  .def(pybind11::init([](const std::string& name_){
    auto dataType{LikelihoodInterface::DataType::toEnum(name_, true)};
    if( dataType.value == static_cast<LikelihoodInterface::DataType::EnumTypeName>(LikelihoodInterface::DataType::overflowValue) ){
      throw pybind11::value_error("Unknown DataType: " + name_);
    }
    return dataType;
  }), pybind11::arg("name"))
  .def_static("toEnum", [](const std::string& name_, bool ignoreCase_){
    auto dataType{LikelihoodInterface::DataType::toEnum(name_, ignoreCase_)};
    if( dataType.value == static_cast<LikelihoodInterface::DataType::EnumTypeName>(LikelihoodInterface::DataType::overflowValue) ){
      throw pybind11::value_error("Unknown DataType: " + name_);
    }
    return dataType;
  }, pybind11::arg("name"), pybind11::arg("ignoreCase") = true)
  .def_static("generateVectorStr", &LikelihoodInterface::DataType::generateVectorStr)
  .def("toString", [](const LikelihoodInterface::DataType& this_){ return this_.toString(); })
  .def("__str__", [](const LikelihoodInterface::DataType& this_){ return this_.toString(); })
  .def("__repr__", [](const LikelihoodInterface::DataType& this_){ return "DataType." + this_.toString(); })
  .def("__eq__", [](const LikelihoodInterface::DataType& lhs_, const LikelihoodInterface::DataType& rhs_){ return lhs_ == rhs_; })
  ;
  dataTypeClass.attr("Asimov") = pybind11::cast(LikelihoodInterface::DataType(LikelihoodInterface::DataType::Asimov));
  dataTypeClass.attr("Toy") = pybind11::cast(LikelihoodInterface::DataType(LikelihoodInterface::DataType::Toy));
  dataTypeClass.attr("RealData") = pybind11::cast(LikelihoodInterface::DataType(LikelihoodInterface::DataType::RealData));

  pybind11::class_<GaussianConstraint>(module, "GaussianConstraint")
  .def("getName", &GaussianConstraint::getName)
  .def("isEnabled", &GaussianConstraint::isEnabled)
  .def("getFormula", &GaussianConstraint::getFormula)
  .def("getMean", &GaussianConstraint::getMean)
  .def("getStdDev", &GaussianConstraint::getStdDev)
  .def("evalFormula", &GaussianConstraint::evalFormula)
  .def("evalResidual", &GaussianConstraint::evalResidual)
  .def("eval", &GaussianConstraint::eval)
  ;

  pybind11::class_<ExternalConstraints>(module, "ExternalConstraints")
  .def("isEnabled", &ExternalConstraints::isEnabled)
  .def("getGaussianConstraintList", &ExternalConstraints::getGaussianConstraintList, pybind11::return_value_policy::reference_internal)
  .def("eval", &ExternalConstraints::eval)
  ;
  likelihoodInterfaceClass
  .def(pybind11::init())
  .def("getSummary", &LikelihoodInterface::getSummary, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getSampleBreakdownTable", &LikelihoodInterface::getSampleBreakdownTable, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getLastLikelihood", &LikelihoodInterface::getLastLikelihood, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getLastPenaltyLikelihood", &LikelihoodInterface::getLastPenaltyLikelihood, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getExternalConstraints", &LikelihoodInterface::getExternalConstraints, pybind11::return_value_policy::reference_internal)
  .def("getLastStatLikelihood", &LikelihoodInterface::getLastStatLikelihood, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("evalGradient", pybind11::overload_cast<ParameterGradient&>(&LikelihoodInterface::propagateAndEvalGradient),
       pybind11::arg("gradient"))
  .def("propagateAndEvalLikelihood", &LikelihoodInterface::propagateAndEvalLikelihood, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("setForceAsimovData", &LikelihoodInterface::setForceAsimovData, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("setCurrentParameterValuesAsPrior", &LikelihoodInterface::setCurrentParameterValuesAsPrior, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("setDataType", &LikelihoodInterface::setDataType, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getModelPropagator", pybind11::overload_cast<>(&LikelihoodInterface::getModelPropagator), pybind11::return_value_policy::reference)
  .def("getDataPropagator", pybind11::overload_cast<>(&LikelihoodInterface::getDataPropagator), pybind11::return_value_policy::reference)
  .def("getDatasetManager", pybind11::overload_cast<>(&LikelihoodInterface::getDatasetManager), pybind11::return_value_policy::reference_internal)
  .def("getDatasetList", pybind11::overload_cast<>(&LikelihoodInterface::getDatasetList), pybind11::return_value_policy::reference)
  .def("initialize", pybind11::overload_cast<>(&LikelihoodInterface::initialize), pybind11::return_value_policy::reference)
  ;

  pybind11::class_<ParameterScanner>(module, "ParameterScanner")
  .def(pybind11::init())
  .def("initialize", pybind11::overload_cast<>(&ParameterScanner::initialize), pybind11::return_value_policy::reference)
  ;
}
