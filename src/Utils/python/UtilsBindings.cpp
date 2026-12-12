#include "PythonInterface.h"
#include "Bin.h"
#include "ConfigUtils.h"
#include "GundamApp.h"
#include "GundamOutputManager.h"
#include "OpaqueVectors.h"
#include "GenericToolbox.Root.h"
#ifdef GUNDAM_USING_BACKENDS
#include "BackendFactory.h"
#endif

#include "GenericToolbox.String.h"
#include "GenericToolbox.Utils.h"
#include "Logger.h"

#include <pybind11/stl.h>
#include <pybind11/functional.h>

void PythonInterface::bindUtils(pybind11::module_& module){
  // JsonType for the return type
  pybind11::class_<JsonType>(module, "JsonType")
  .def(pybind11::init())
  .def(pybind11::init([](const std::string& jsonString_){ return JsonType::parse(jsonString_);}), pybind11::arg("jsonString"))
  .def("toString", [](const JsonType& this_, bool shallow_){ return GenericToolbox::Json::toReadableString(this_, shallow_); }, pybind11::arg("shallow") = false)
  ;


  // basic function to get sub-parts of Json
  auto gtModule = module.def_submodule("GenericToolbox");
  gtModule.def_submodule("Json")
  .def("cd", &GenericToolbox::Json::cd)
  ;

  pybind11::class_<GenericToolbox::TFilePath>(gtModule, "TFilePath")
  .def("getSubDir", &GenericToolbox::TFilePath::getSubDir)
  ;



  // ConfigUtils namespace
  auto configUtilsModule = module.def_submodule("ConfigUtils");
  pybind11::class_<ConfigUtils::ConfigBuilder>(configUtilsModule, "ConfigBuilder")
  .def(pybind11::init())
  .def(pybind11::init<const std::string&>())
  .def(pybind11::init<const JsonType&>())
  .def("setConfig", pybind11::overload_cast<const std::string&>(&ConfigUtils::ConfigBuilder::setConfig))
  .def("setConfigFromYamlString", &ConfigUtils::ConfigBuilder::setConfigFromYamlString)
  .def("setConfig", pybind11::overload_cast<const JsonType&>(&ConfigUtils::ConfigBuilder::setConfig))
  .def("setConfig", pybind11::overload_cast<const JsonType&>(&ConfigUtils::ConfigBuilder::setConfig))
  .def("getConfig", pybind11::overload_cast<>(&ConfigUtils::ConfigBuilder::getConfig, pybind11::const_), pybind11::return_value_policy::reference)
  .def("flatOverride", pybind11::overload_cast<const std::string&>(&ConfigUtils::ConfigBuilder::flatOverride))
  .def("flatOverride", pybind11::overload_cast<const std::vector<std::string>&>(&ConfigUtils::ConfigBuilder::flatOverride))
  .def("override", pybind11::overload_cast<const std::string&>(&ConfigUtils::ConfigBuilder::override))
  .def("override", pybind11::overload_cast<const std::vector<std::string>&>(&ConfigUtils::ConfigBuilder::override))
  .def("override", pybind11::overload_cast<const JsonType&>(&ConfigUtils::ConfigBuilder::override))
#ifdef GUNDAM_USING_BACKENDS
  .def("setBackendOverride", [](ConfigUtils::ConfigBuilder& builder_, const std::string& backend_){
    LogThrowIf(not Backends::isBackendAvailable(backend_), "Unavailable backend: " << backend_);
    auto& config = builder_.getConfig()["fitterEngineConfig"]["likelihoodInterfaceConfig"]["backendManagerConfig"];
    config["isEnabled"] = true;
    for( const auto& name : Backends::getCompiledBackendNames() ){
      if( backend_ == name or backend_ == GenericToolbox::toLowerCase(name) ){
        config["useBackend"] = name;
        break;
      }
    }
    config.erase("type");
  }, pybind11::arg("backend"), "Select the backend for fitter initialization, preserving configured backend options.")
#endif
  .def("setAnalyticGradientOverride", [](ConfigUtils::ConfigBuilder& builder_, bool enabled_){
    auto& fitterConfig = builder_.getConfig()["fitterEngineConfig"];
    if( fitterConfig.contains("mcmcConfig") ){
      if( not fitterConfig.contains("minimizerConfig") ){
        fitterConfig["mcmcConfig"]["useAnalyticGradient"] = enabled_;
        return;
      }
      if( fitterConfig.at("minimizerConfig") == fitterConfig.at("mcmcConfig") ){
        fitterConfig.erase("mcmcConfig");
      }
    }
    fitterConfig["minimizerConfig"]["useAnalyticGradient"] = enabled_;
  }, pybind11::arg("enabled"), "Override the fitter minimizer's use of the analytic gradient.")
  .def("toString", &ConfigUtils::ConfigBuilder::toString)
  .def("exportToJsonFile", &ConfigUtils::ConfigBuilder::exportToJsonFile)
  ;

  auto configReaderClass = pybind11::class_<ConfigUtils::ConfigReader>(configUtilsModule, "ConfigReader")
  .def(pybind11::init())
  .def(pybind11::init<const JsonType&>())
  .def("defineField", &ConfigUtils::ConfigReader::defineField)
  .def("fetchValueConfigReader", static_cast<ConfigUtils::ConfigReader (ConfigUtils::ConfigReader::*)(const std::string&) const>(
    &ConfigUtils::ConfigReader::fetchValue<ConfigUtils::ConfigReader>))
  ;

  pybind11::class_<ConfigUtils::ConfigReader::FieldDefinition>(configReaderClass, "FieldDefinition")
  .def(pybind11::init())
  .def(pybind11::init<std::string, std::vector<std::string>, std::string>(), pybind11::arg("name"), pybind11::arg("path") = std::vector<std::string>{}, pybind11::arg("defaultValue") = "")
  ;

  pybind11::class_<GundamOutputTDirectory>(module, "GundamOutputTDirectory");
  auto outputManagerClass = pybind11::class_<GundamOutputManager>(module, "GundamOutputManager");
  pybind11::enum_<GundamOutputManager::Mode>(outputManagerClass, "Mode")
  .value("Direct", GundamOutputManager::Mode::Direct)
  .value("Threaded", GundamOutputManager::Mode::Threaded)
  ;
  outputManagerClass
  .def(pybind11::init())
  .def(pybind11::init<const std::string&, GundamOutputManager::Mode>(),
       pybind11::arg("path"), pybind11::arg("mode") = GundamOutputManager::Mode::Direct)
  .def("open", &GundamOutputManager::open, pybind11::arg("path"),
       pybind11::arg("mode") = GundamOutputManager::Mode::Direct)
  .def("isOpen", &GundamOutputManager::isOpen)
  .def("close", &GundamOutputManager::close)
  .def("directory", &GundamOutputManager::directory, pybind11::arg("path") = "",
       pybind11::keep_alive<0, 1>())
  .def("__enter__", [](GundamOutputManager& output_) -> GundamOutputManager& { return output_; },
       pybind11::return_value_policy::reference_internal)
  .def("__exit__", [](GundamOutputManager& output_, pybind11::object, pybind11::object, pybind11::object){
    output_.close();
  })
  ;

  pybind11::class_<GundamApp>(module, "GundamApp")
  .def(pybind11::init<std::string>())
  .def("openOutputFile", &GundamApp::openOutputFile)
  .def("writeAppInfo", &GundamApp::writeAppInfo)
  .def("getOutputManager", &GundamApp::getOutputManager, pybind11::return_value_policy::reference_internal)
  // .def("getOutfilePtr", &GundamApp::getOutfilePtr) // CAN'T EXPOSE ROOT PTRs
  ;

  pybind11::class_<Bin::Edges>(module, "BinEdges")
  .def("getCenterValue", &Bin::Edges::getCenterValue)
  .def("getSummary", &Bin::Edges::getSummary, pybind11::arg("shallow") = true)
  .def_readonly("isConditionVar", &Bin::Edges::isConditionVar)
  .def_readonly("index", &Bin::Edges::index)
  .def_readonly("varIndexCache", &Bin::Edges::varIndexCache)
  .def_readonly("min", &Bin::Edges::min)
  .def_readonly("max", &Bin::Edges::max)
  .def_readonly("varName", &Bin::Edges::varName)
  ;

  pybind11::bind_vector<std::vector<Bin::Edges>>(module, "BinEdgesList");

  pybind11::class_<Bin>(module, "Bin")
  .def("isZeroWideRangesTolerated", &Bin::isZeroWideRangesTolerated)
  .def("getIndex", &Bin::getIndex)
  .def("getFormulaStr", &Bin::getFormulaStr)
  .def("getTreeFormulaStr", &Bin::getTreeFormulaStr)
  .def("getEdgesList", [](const Bin& bin_){ return bin_.getEdgesList(); })
  .def("buildVariableNameList", &Bin::buildVariableNameList)
  .def("getVolume", &Bin::getVolume)
  .def("isVariableSet", &Bin::isVariableSet)
  .def("getSummary", &Bin::getSummary, pybind11::arg("shallow") = true)
  ;
}
