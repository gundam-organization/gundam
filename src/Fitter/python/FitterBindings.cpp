#include "PythonInterface.h"
#include "FitterEngine.h"
#include "RootMinimizer.h"
#include "GundamApp.h"
#include "GundamOutputManager.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

void PythonInterface::bindFitter(pybind11::module_& module){
  const auto scanWithOutput = [](MinimizerBase& minimizer_, GundamOutputManager& output_, const std::string& subFolder_){
    if( not output_.isOpen() ){
      throw pybind11::value_error("Open the ROOT output file before scanning parameters.");
    }
    output_.directory(subFolder_).write([&](TDirectory* directory){ minimizer_.scanParameters(directory); });
  };

  // no CTOR here
  pybind11::class_<MinimizerBase>(module, "MinimizerBase")
  .def("useNormalizedFitSpace", &MinimizerBase::useNormalizedFitSpace)
  .def("isRootMinimizer", [](const MinimizerBase& this_){
    return dynamic_cast<const RootMinimizer*>(&this_) != nullptr;
  })
  .def("scanParameters", scanWithOutput, pybind11::arg("output"), pybind11::arg("subFolder") = "scan",
     pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("scanParameters", [scanWithOutput](MinimizerBase& this_, GundamApp& app_, const std::string& subFolder_){
    scanWithOutput(this_, app_.getOutputManager(), subFolder_);
  }, pybind11::arg("app"), pybind11::arg("subFolder") = "scan",
     pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("minimize", &MinimizerBase::minimize)
  .def("getMinimizerStatus", &MinimizerBase::getMinimizerStatus)
  .def("checkFlatDirections", &MinimizerBase::checkFlatDirections, pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("throwPostfitParameters", &MinimizerBase::throwPostfitParameters)
  .def("setDisableCalcError", &MinimizerBase::setDisableCalcError)
  .def("fetchNbDegreeOfFreedom", &MinimizerBase::fetchNbDegreeOfFreedom)
  .def("getMinimizerFitParameterPtr", pybind11::overload_cast<>(&MinimizerBase::getMinimizerFitParameterPtr),
       pybind11::return_value_policy::reference_internal)
  .def("evalFit", [](MinimizerBase& this_, const std::vector<double>& parArray_){
    if( parArray_.size() != this_.getMinimizerFitParameterPtr().size() ){
      throw pybind11::value_error("Fit point dimension does not match the fit parameter count.");
    }
    return this_.evalFit(parArray_.data());
  }, pybind11::arg("parArray"))
  .def("evalFitGradientAt", [](MinimizerBase& this_, const std::vector<double>& parameters_){
    if( parameters_.size() != this_.getMinimizerFitParameterPtr().size() ){
      throw pybind11::value_error("Gradient point dimension does not match the fit parameter count.");
    }
    std::vector<double> gradient(parameters_.size());
    this_.evalFitGradientAt(parameters_.data(), gradient.data());
    return gradient;
  }, pybind11::arg("parameters"))
  .def("evalFitGradient", &MinimizerBase::evalFitGradient)
  .def("getGradient", &MinimizerBase::getGradient, pybind11::return_value_policy::reference_internal)
  .def("getMinimizerFitParameterList", pybind11::overload_cast<>(&MinimizerBase::getMinimizerFitParameterPtr),
       pybind11::return_value_policy::reference_internal)
  ;

  pybind11::class_<RootMinimizer, MinimizerBase>(module, "RootMinimizer")
  .def("getFunctionPrecision", &RootMinimizer::getFunctionPrecision)
  .def("getNbFunctionCalls", &RootMinimizer::getNbFunctionCalls)
  .def("getEdm", &RootMinimizer::getEdm)
  .def("updateFitParameterSettings", &RootMinimizer::updateFitParameterSettings)
  .def("isUsingAnalyticGradient", &RootMinimizer::isUsingAnalyticGradient)
  .def("getNbGradientCalls", &RootMinimizer::getNbGradientCalls)
  .def("hasConverged", &RootMinimizer::hasConverged)
  .def("isMinimizeDone", &RootMinimizer::isMinimizeDone)
  .def("throwPostfitParameters", &RootMinimizer::throwPostfitParameters)
  ;

  pybind11::class_<FitterEngine>(module, "FitterEngine")
  .def(pybind11::init())
  // .def("setSaveDir", pybind11::overload_cast<TDirectory*>(&FitterEngine::setSaveDir)) // CAN'T EXPOSE ROOT PTRs
  .def("setOutput", &FitterEngine::setOutput, pybind11::arg("directory"), pybind11::keep_alive<1, 2>())
  .def("setOutput", [](FitterEngine& fitter_, GundamOutputManager& output_, const std::string& subFolder_){
    fitter_.setOutput(output_.directory(subFolder_));
  }, pybind11::arg("output"),
       pybind11::arg("subFolder") = "FitterEngine", pybind11::keep_alive<1, 2>())
  .def("setSaveDir", [](FitterEngine& fitter_, GundamApp& app_, const std::string& subFolder_){
    fitter_.setOutput(app_.getOutputManager().directory(subFolder_));
  }, pybind11::keep_alive<1, 2>())
  .def("setConfig", pybind11::overload_cast<const ConfigReader&>(&FitterEngine::setConfig))
  .def("setDoAllParamVariations", &FitterEngine::setDoAllParamVariations)
  .def("setIsDryRun", &FitterEngine::setIsDryRun)
  .def("configure", pybind11::overload_cast<const ConfigReader&>(&FitterEngine::configure))
  .def("configure", pybind11::overload_cast<>(&FitterEngine::configure))
  .def("initialize", &FitterEngine::initialize)
  .def_static("setRandomSeed", &FitterEngine::setRandomSeed)
  .def("fit", &FitterEngine::fit)
  .def("getMinimizer", pybind11::overload_cast<>(&FitterEngine::getMinimizer), pybind11::return_value_policy::reference)
  .def("getLikelihoodInterface", pybind11::overload_cast<>(&FitterEngine::getLikelihoodInterface), pybind11::return_value_policy::reference)
  .def("getParameterScanner", pybind11::overload_cast<>(&FitterEngine::getParameterScanner), pybind11::return_value_policy::reference)
  .def("getTFilePath", &FitterEngine::getTFilePath)
  .def("evaluateLikelihood", &FitterEngine::evaluateLikelihood)
  .def("evalGradient", &FitterEngine::evalGradient, pybind11::arg("gradient"))
#ifdef GUNDAM_USING_BACKENDS
  .def("getBackendsManager", pybind11::overload_cast<>(&FitterEngine::getBackendsManager), pybind11::return_value_policy::reference_internal)
#endif
  ;
}
