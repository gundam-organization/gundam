//
// Created by Adrien Blanchet on 05/12/2023.
//

#include "PythonInterface.h"
#include "EventDialCache.h"
#include "FitterEngine.h"
#include "RootMinimizer.h"
#include "DatasetDefinition.h"
#include "Event.h"
#include "Histogram.h"
#include "Parameter.h"
#include "ParameterGradient.h"
#include "ParameterSet.h"
#include "ParametersManager.h"
#include "Sample.h"
#include "SampleSet.h"
#include "ConfigUtils.h"
#include "GundamApp.h"
#include "GundamOutputManager.h"
#include "GundamUtils.h"

#ifdef GUNDAM_USING_CACHE_MANAGER
#include "CacheManager.h"
#endif

#ifdef GUNDAM_USING_BACKENDS
#include "BackendFactory.h"
#include "CpuBackend.h"
#ifdef GUNDAM_USING_CUDA
#include "CudaBackend.h"
#endif
#ifdef __APPLE__
#include "MpsBackend.h"
#endif
#endif

#include "GenericToolbox.Fs.h"
#include "GenericToolbox.Os.h"
#include "GenericToolbox.Root.h"
#include "GenericToolbox.String.h"
#include "GenericToolbox.Utils.h"

#include "Logger.h"

#include "TMatrixDSym.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/functional.h>
#include <pybind11/chrono.h>
#include <pybind11/stl_bind.h>

#include <cstdio>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <string>
#include <type_traits>
#include <unistd.h>

PYBIND11_MAKE_OPAQUE(std::vector<EventDialCache::CacheEntry>);
PYBIND11_MAKE_OPAQUE(std::vector<EventDialCache::DialResponseCache>);
PYBIND11_MAKE_OPAQUE(std::vector<Bin::Edges>);
PYBIND11_MAKE_OPAQUE(std::vector<Histogram::BinContent>);
PYBIND11_MAKE_OPAQUE(std::vector<Histogram::BinContext>);
PYBIND11_MAKE_OPAQUE(std::vector<Event>);
PYBIND11_MAKE_OPAQUE(std::vector<Parameter>);
PYBIND11_MAKE_OPAQUE(std::vector<Parameter*>);
PYBIND11_MAKE_OPAQUE(std::vector<ParameterSet>);
PYBIND11_MAKE_OPAQUE(std::vector<Sample>);
PYBIND11_MAKE_OPAQUE(std::vector<VariableHolder>);

namespace {

void setRuntimeWorkingDirectory(const std::string& dirPath_, bool createIfMissing_){
  auto expandedDirPath = GenericToolbox::expandEnvironmentVariables(dirPath_);

  if( expandedDirPath.empty() ){
    throw pybind11::value_error("Runtime working directory cannot be empty.");
  }

  if( not GenericToolbox::isDir(expandedDirPath) ){
    if( createIfMissing_ ){
      GenericToolbox::mkdir(expandedDirPath);
    }
    if( not GenericToolbox::isDir(expandedDirPath) ){
      throw pybind11::value_error("Runtime working directory does not exist: " + expandedDirPath);
    }
  }

  if( chdir(expandedDirPath.c_str()) != 0 ){
    throw std::runtime_error("Could not set runtime working directory to \"" + expandedDirPath + "\": " + std::strerror(errno));
  }
}

void flushOutput(){
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
  if( Logger::getStreamBufferSupervisorPtr() != nullptr ){
    Logger::getStreamBufferSupervisorPtr()->flush();
  }
}

}


PYBIND11_MODULE(GUNDAM, module) {
  GenericToolbox::TablePrinter::setDefaultMaxLineWidth(0);
  module.doc() = "GUNDAM engine interface for python";
  module.attr("__version__") = GundamUtils::getVersionFullStr();
  module.def("isBackendAvailable", [](const std::string& backend_){
#ifdef GUNDAM_USING_BACKENDS
    return Backends::isBackendAvailable(backend_);
#else
    (void) backend_;
    return false;
#endif
  }, pybind11::arg("backend"), "Check backend build support and device visibility without initializing a fitter.");

  // GundamGlobals namespace
  module.def("setNumberOfThreads", &GundamGlobals::setNumberOfThreads, "Set the number of threads for Gundam");
  module.def("disableLegacyCacheManager", []{
#ifdef GUNDAM_USING_CACHE_MANAGER
    Cache::Manager::SetIsEnabled(false);
#endif
  }, "Disable the legacy accelerator cache before initializing the fitter.");
  module.def("enableLegacyCacheManager", []{
#ifdef GUNDAM_USING_CACHE_MANAGER
    Cache::Manager::SetIsEnabled(true);
#endif
  }, "Enable the legacy accelerator cache (on the GPU when built with CUDA) before initializing the fitter.");
  module.def("setLightOutputMode", &GundamGlobals::setLightOutputMode, "Reduce the amount of outputs in the root files");
  module.def("setIsDebug", &GundamGlobals::setIsDebug, "Enables debug printouts");
  module.def("setRuntimeWorkingDirectory", &setRuntimeWorkingDirectory,
             pybind11::arg("dirPath"),
             pybind11::arg("createIfMissing") = false,
             "Set the process working directory used by GUNDAM to resolve relative runtime paths.");
  module.def("getRuntimeWorkingDirectory", &GenericToolbox::getCurrentWorkingDirectory,
             "Get the process working directory used by GUNDAM to resolve relative runtime paths.");
  module.def("flushOutput", &flushOutput, "Flush Python-adjacent C/C++ output streams used by GUNDAM.");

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

  pybind11::class_<DialInputBuffer>(module, "DialInputBuffer")
  .def("update", &DialInputBuffer::update)
  .def("getSummary", &DialInputBuffer::getSummary)
  .def("invalidateBuffers", &DialInputBuffer::invalidateBuffers)
  ;

  pybind11::class_<DialInterface>(module, "DialInterface")
  .def("evalResponse", &DialInterface::evalResponse)
  .def("getSourceKnotPositions", &DialInterface::getSourceKnotPositions)
  .def("getDialBinRef", &DialInterface::getDialBinRef, pybind11::return_value_policy::reference_internal)
  .def("getInputBuffer", &DialInterface::getInputBuffer, pybind11::return_value_policy::reference_internal)
  .def("getSummary", &DialInterface::getSummary, pybind11::arg("shallow") = true);

  pybind11::class_<EventDialCache::DialResponseCache>(module, "DialResponseCache")
  .def_readwrite("response", &EventDialCache::DialResponseCache::response)
  .def("update", &EventDialCache::DialResponseCache::update)
  .def("getResponse", &EventDialCache::DialResponseCache::getResponse)
  .def_property_readonly("dialInterface", [](EventDialCache::DialResponseCache& this_){return this_.dialInterface;}, pybind11::return_value_policy::reference_internal)
  .def("getDialInterface", [](EventDialCache::DialResponseCache& this_){return this_.dialInterface;}, pybind11::return_value_policy::reference_internal)
  ;

  pybind11::bind_vector<std::vector<EventDialCache::DialResponseCache>>(module, "DialResponseCacheList");

  pybind11::class_<EventDialCache::CacheEntry>(module, "EventDialCacheEntry")
  .def_property_readonly("event", [](EventDialCache::CacheEntry& this_){return this_.event;}, pybind11::return_value_policy::reference_internal)
  .def_property_readonly("dialResponseCacheList", [](EventDialCache::CacheEntry& this_) -> std::vector<EventDialCache::DialResponseCache>& {return this_.dialResponseCacheList;}, pybind11::return_value_policy::reference_internal)
  .def("getEvent", [](EventDialCache::CacheEntry& this_){return this_.event;}, pybind11::return_value_policy::reference_internal)
  .def("getDialResponseCacheList", [](EventDialCache::CacheEntry& this_) -> std::vector<EventDialCache::DialResponseCache>& {return this_.dialResponseCacheList;}, pybind11::return_value_policy::reference_internal)
  .def("getSummary", &EventDialCache::CacheEntry::getSummary, pybind11::arg("shallow") = true)
  .def("getDialIndicesAffecting", &EventDialCache::CacheEntry::getDialIndicesAffecting, pybind11::arg("parameter_"))
  ;

  pybind11::bind_vector<std::vector<EventDialCache::CacheEntry>>(module, "EventDialCacheEntryList");

  pybind11::class_<EventDialCache>(module, "EventDialCache")
  .def("hasVariableResponses", &EventDialCache::hasVariableResponses)
  .def("getCacheMemorySize", &EventDialCache::getCacheMemorySize,
       "Allocated bytes in cache vector buffers; excludes events, dial objects and allocator overhead.")
  .def("getFillIndex", &EventDialCache::getFillIndex)
  .def("getCache", pybind11::overload_cast<>(&EventDialCache::getCache), pybind11::return_value_policy::reference_internal)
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

  pybind11::class_<Propagator>(module, "Propagator")
  .def("setIThrow", &Propagator::setIThrow)
  .def("getIThrow", &Propagator::getIThrow)
  .def(pybind11::init())
  .def("propagateParameters", &Propagator::propagateParameters)
  .def("getCpuPropagationTimings", [](const Propagator& this_){
    pybind11::dict timings;
    timings["dialUpdateSeconds"] = this_.getDialManager().getUpdateTimer().eval().count();
    timings["reweightSeconds"] = this_.reweightTimer.eval().count();
    timings["histogramFillSeconds"] = this_.refillHistogramTimer.eval().count();
    timings["additiveResponseSeconds"] = this_.additiveResponseTimer.eval().count();
    return timings;
  }, "Return CPU stage times in seconds, averaged over the last ten propagations.")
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

  pybind11::class_<DatasetDefinition>(module, "DatasetDefinition")
  .def("initialize", pybind11::overload_cast<>(&DatasetDefinition::initialize), pybind11::return_value_policy::reference)
  ;

  pybind11::class_<ParameterGradient>(module, "ParameterGradient")
  .def(pybind11::init())
  .def("getValue", &ParameterGradient::getValue, pybind11::arg("parameter"))
  .def("resetValue", &ParameterGradient::resetValue, pybind11::arg("parameter"))
  ;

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

  pybind11::class_<DatasetManager>(module, "DatasetManager")
  .def(pybind11::init())
  .def("getDatasetList", pybind11::overload_cast<>(&DatasetManager::getDatasetList), pybind11::return_value_policy::reference_internal)
  .def("setDebugLoadDatasetFraction", &DatasetManager::setDebugLoadDatasetFraction, pybind11::arg("fraction"))
  ;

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
  .def("updateFitParameterSettings", &RootMinimizer::updateFitParameterSettings)
  .def("getFunctionPrecision", &RootMinimizer::getFunctionPrecision)
  .def("isUsingAnalyticGradient", &RootMinimizer::isUsingAnalyticGradient)
  .def("getNbFunctionCalls", &RootMinimizer::getNbFunctionCalls)
  .def("getEdm", &RootMinimizer::getEdm)
  .def("getNbGradientCalls", &RootMinimizer::getNbGradientCalls)
  .def("hasConverged", &RootMinimizer::hasConverged)
  .def("isMinimizeDone", &RootMinimizer::isMinimizeDone)
  .def("throwPostfitParameters", &RootMinimizer::throwPostfitParameters)
  ;

#ifdef GUNDAM_USING_BACKENDS
  module.def("probeCpuWeightCounters", [](){
    Backends::CpuWeightProbe probe;
    probe.begin();
    probe.end();
    return probe.report().dump();
  });
  pybind11::class_<Backends::BackendTimingSummary>(module, "BackendTimingSummary")
  .def_readonly("uniqueDialCount", &Backends::BackendTimingSummary::uniqueDialCount)
  .def_readonly("eventDialIndexCount", &Backends::BackendTimingSummary::eventDialIndexCount)
  .def_readonly("parameterUploadSeconds", &Backends::BackendTimingSummary::parameterUploadSeconds)
  .def_readonly("commandEncodeSeconds", &Backends::BackendTimingSummary::commandEncodeSeconds)
  .def_readonly("deviceWaitSeconds", &Backends::BackendTimingSummary::deviceWaitSeconds)
  .def_readonly("histogramReadbackSeconds", &Backends::BackendTimingSummary::histogramReadbackSeconds)
  .def_readonly("eventWeightReadbackSeconds", &Backends::BackendTimingSummary::eventWeightReadbackSeconds)
  .def_readonly("eventStateReadbackSeconds", &Backends::BackendTimingSummary::eventStateReadbackSeconds)
  .def_readonly("likelihoodReadbackBytes", &Backends::BackendTimingSummary::likelihoodReadbackBytes)
  .def_readonly("likelihoodDeviceSeconds", &Backends::BackendTimingSummary::likelihoodDeviceSeconds)
  .def_readonly("likelihoodHostSeconds", &Backends::BackendTimingSummary::likelihoodHostSeconds)
  .def_readonly("histogramReadbackBytes", &Backends::BackendTimingSummary::histogramReadbackBytes)
  .def_readonly("devicePropagationSeconds", &Backends::BackendTimingSummary::devicePropagationSeconds)
  .def_readonly("propagationWallSeconds", &Backends::BackendTimingSummary::propagationWallSeconds)
  .def_readonly("gradientCacheHit", &Backends::BackendTimingSummary::gradientCacheHit)
  .def_readonly("gradientWallSeconds", &Backends::BackendTimingSummary::gradientWallSeconds)
  .def_readonly("gradientModelPreparationSeconds", &Backends::BackendTimingSummary::gradientModelPreparationSeconds)
  .def_readonly("gradientDeviceSeconds", &Backends::BackendTimingSummary::gradientDeviceSeconds)
  .def_readonly("gradientProducerUploadSeconds", &Backends::BackendTimingSummary::gradientProducerUploadSeconds)
  .def_readonly("gradientDialStageSeconds", &Backends::BackendTimingSummary::gradientDialStageSeconds)
  .def_readonly("gradientBinStageSeconds", &Backends::BackendTimingSummary::gradientBinStageSeconds)
  .def_readonly("gradientEventStageSeconds", &Backends::BackendTimingSummary::gradientEventStageSeconds)
  .def_readonly("gradientReductionStageSeconds", &Backends::BackendTimingSummary::gradientReductionStageSeconds)
  .def_readonly("gradientReadbackSeconds", &Backends::BackendTimingSummary::gradientReadbackSeconds)
  .def_readonly("eventStateReadbackBytes", &Backends::BackendTimingSummary::eventStateReadbackBytes)
  .def_readonly("eventWeightReadbackBytes", &Backends::BackendTimingSummary::eventWeightReadbackBytes)
  .def_readonly("contributionBufferBytes", &Backends::BackendTimingSummary::contributionBufferBytes)
  .def_readonly("variableStageSeconds", &Backends::BackendTimingSummary::variableStageSeconds)
  .def_readonly("binningStageSeconds", &Backends::BackendTimingSummary::binningStageSeconds)
  .def_readonly("rebinnedEventCount", &Backends::BackendTimingSummary::rebinnedEventCount)
  .def_readonly("binCandidateCount", &Backends::BackendTimingSummary::binCandidateCount)
  .def_readonly("binContributionCount", &Backends::BackendTimingSummary::binContributionCount)
  .def_readonly("eventWeightCandidateCount", &Backends::BackendTimingSummary::eventWeightCandidateCount)
  .def_readonly("eventWeightGroupCount", &Backends::BackendTimingSummary::eventWeightGroupCount)
  .def_readonly("eventWeightsRecomputedCount", &Backends::BackendTimingSummary::eventWeightsRecomputedCount)
  .def_readonly("eventSelectionCacheHit", &Backends::BackendTimingSummary::eventSelectionCacheHit)
  .def_readonly("eventWeightCoverageKnown", &Backends::BackendTimingSummary::eventWeightCoverageKnown)
  .def_readonly("sparseEventWeightsUsed", &Backends::BackendTimingSummary::sparseEventWeightsUsed)
  .def_readonly("eventSelectionSeconds", &Backends::BackendTimingSummary::eventSelectionSeconds)
  .def_readonly("eventWeightsStageSeconds", &Backends::BackendTimingSummary::eventWeightsStageSeconds)
  .def_readonly("cachedDialStageSeconds", &Backends::BackendTimingSummary::cachedDialStageSeconds)
  .def_readonly("cachePreparationSeconds", &Backends::BackendTimingSummary::cachePreparationSeconds)
  .def_readonly("cacheExecutionSeconds", &Backends::BackendTimingSummary::cacheExecutionSeconds)
  .def_readonly("cacheCandidateCount", &Backends::BackendTimingSummary::cacheCandidateCount)
  .def_readonly("cacheInputTransformCount", &Backends::BackendTimingSummary::cacheInputTransformCount)
  .def_readonly("sharedCacheInputs", &Backends::BackendTimingSummary::sharedCacheInputs)
  .def_readonly("linearCacheTraversal", &Backends::BackendTimingSummary::linearCacheTraversal)
  .def_readonly("likelihoodHostSeconds", &Backends::BackendTimingSummary::likelihoodHostSeconds)
  .def_readonly("histogramStageSeconds", &Backends::BackendTimingSummary::histogramStageSeconds)
  .def_readonly("externalWeightUploadSeconds", &Backends::BackendTimingSummary::externalWeightUploadSeconds)
  .def_readonly("externalWeightUploadBytes", &Backends::BackendTimingSummary::externalWeightUploadBytes)
  .def_readonly("externalWeightUploadBlocks", &Backends::BackendTimingSummary::externalWeightUploadBlocks)
  ;
  pybind11::class_<Backends::BackendManager>(module, "BackendManager")
  .def("hasBackend", &Backends::BackendManager::hasBackend)
  .def("updateDataHistograms", &Backends::BackendManager::updateDataHistograms,
       "Upload current host data bins; preserves the model and invalidates previous results.",
       pybind11::call_guard<pybind11::gil_scoped_release>())
  .def("getType", &Backends::BackendManager::getType)
  .def("getLastPreparationSeconds", &Backends::BackendManager::getLastPreparationSeconds)
  .def("getLastSnapshotSeconds", &Backends::BackendManager::getLastSnapshotSeconds)
  .def("getLastHostVariableReadSeconds", &Backends::BackendManager::getLastHostVariableReadSeconds)
  .def("getLastHostVariableReadCount", &Backends::BackendManager::getLastHostVariableReadCount)
  .def("setEnableAutoMaterialize", &Backends::BackendManager::setEnableAutoMaterialize)
#ifdef GUNDAM_USING_CUDA
  .def("getDiagnosticCuda", [](const Backends::BackendManager& manager_){
    auto* cuda = dynamic_cast<const Backends::CudaBackend*>(manager_.getBackend());
    LogThrowIf(cuda == nullptr, "CUDA diagnostics require a CUDA backend.");
    return cuda->getDiagnostics();
  })
#endif
  .def("getActiveBackendName", &Backends::BackendManager::getActiveBackendName)
  .def("getAvailableBackendNames", &Backends::BackendManager::getAvailableBackendNames)
  .def("deactivateBackend", &Backends::BackendManager::deactivateBackend)
  .def("activate", [](Backends::BackendManager& manager_, const std::string& name_, const pybind11::object& config_){
    if( config_.is_none() ){ manager_.activate(name_); }
    else { manager_.activate(name_, ConfigReader(config_.cast<JsonType>())); }
  }, pybind11::arg("name"), pybind11::arg("config") = pybind11::none())
  .def("replaceBackend", [](Backends::BackendManager& manager_, const std::string& type_, const JsonType& config_){
    manager_.replaceBackend(type_, ConfigReader(config_));
  }, pybind11::arg("type"), pybind11::arg("backendConfig") = JsonType::object())
  .def("materialize", [](Backends::BackendManager& manager_, const std::string& output_){
    manager_.materialize(Backends::OutputRequest::toEnum(output_));
  })
  .def("getMonitorLine", [](const Backends::BackendManager& manager_){
    return manager_.hasBackend() ? manager_.getBackend()->getMonitorLine() : std::string{};
  })
  .def("getLastTimingSummary", [](const Backends::BackendManager& manager_){
    LogThrowIf(not manager_.hasBackend(), "No backend initialized.");
    return manager_.getBackend()->getLastTimingSummary();
  })
#ifdef __APPLE__
  .def("setDiagnosticMpsStageProfiling", [](Backends::BackendManager& manager_, bool enabled_){
    auto* mps = dynamic_cast<Backends::MpsBackend*>(manager_.getBackend());
    LogThrowIf(mps == nullptr, "MPS stage diagnostics require an MPS backend.");
    mps->setDiagnosticStageProfiling(enabled_);
  })
  .def("getDiagnosticMpsEventPropagationState", [](const Backends::BackendManager& manager_){
    auto* mps = dynamic_cast<const Backends::MpsBackend*>(manager_.getBackend());
    LogThrowIf(mps == nullptr, "Event propagation diagnostics require an MPS backend.");
    return mps->getDiagnosticEventPropagationState();
  })
  .def("getDiagnosticMpsStageGpuSeconds", [](const Backends::BackendManager& manager_){
    const auto* mps = dynamic_cast<const Backends::MpsBackend*>(manager_.getBackend());
    LogThrowIf(mps == nullptr, "MPS diagnostics require an MPS backend.");
    return mps->getDiagnosticStageGpuSeconds();
  })
  .def("getDiagnosticMps", [](const Backends::BackendManager& manager_){
    const auto* mps = dynamic_cast<const Backends::MpsBackend*>(manager_.getBackend());
    LogThrowIf(mps == nullptr, "MPS diagnostics require an MPS backend.");
    return mps->getDiagnostics();
  })
#endif
  .def("getDiagnosticCpuWeightLocality", [](const Backends::BackendManager& manager_){
    const auto* cpu = dynamic_cast<const Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Weight locality diagnostics require a CPU backend.");
    return cpu->getWeightLocalityDiagnostics().dump();
  })
  .def("setDiagnosticCpuWeightInterleaving", [](Backends::BackendManager& manager_, bool enabled_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Weight interleaving diagnostics require a CPU backend.");
    cpu->setDiagnosticWeightInterleaving(enabled_);
  })
  .def("getDiagnosticCpuWeightScheduling", [](const Backends::BackendManager& manager_){
    const auto* cpu = dynamic_cast<const Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Weight worker diagnostics require a CPU backend.");
    return cpu->getWeightSchedulingDiagnostics().dump();
  })
  .def("setDiagnosticCpuWeightCounters", [](Backends::BackendManager& manager_, bool enabled_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Weight hardware counters require a CPU backend.");
    cpu->setDiagnosticWeightCounters(enabled_);
  })
  .def("setDiagnosticCpuWeightWorkers", [](Backends::BackendManager& manager_, std::size_t workers_, bool timing_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Weight worker diagnostics require a CPU backend.");
    cpu->setDiagnosticWeightWorkers(workers_, timing_);
    return cpu->getWeightSchedulingDiagnostics().dump();
  })
  .def("setDiagnosticCpuWeightScheduling", [](Backends::BackendManager& manager_, const std::string& mode_, std::size_t factor_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "CPU weight scheduling diagnostics require an initialized CPU backend.");
    cpu->setDiagnosticWeightScheduling(Backends::CpuWeightScheduling::toEnum(mode_), factor_);
    return cpu->getWeightSchedulingDiagnostics().dump();
  })
  .def("setDiagnosticCpuCacheTraversal", [](Backends::BackendManager& manager_, const std::string& mode_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Cache traversal diagnostics require an initialized CPU backend.");
    cpu->setDiagnosticCacheTraversal(Backends::CpuCacheTraversal::toEnum(mode_));
    return cpu->getWeightSchedulingDiagnostics().dump();
  })
  .def("setDiagnosticCpuInputEvaluation", [](Backends::BackendManager& manager_, const std::string& mode_){
    auto* cpu = dynamic_cast<Backends::CpuBackend*>(manager_.getBackend());
    LogThrowIf(cpu == nullptr, "Input evaluation diagnostics require an initialized CPU backend.");
    cpu->setDiagnosticInputEvaluation(Backends::CpuInputEvaluation::toEnum(mode_));
    return cpu->getWeightSchedulingDiagnostics().dump();
  })
  ;
#endif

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
