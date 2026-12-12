//
// Created by Adrien Blanchet on 05/12/2023.
//

#include "PythonInterface.h"
#include "GundamGlobals.h"
#include "GundamUtils.h"

#ifdef GUNDAM_USING_CACHE_MANAGER
#include "CacheManager.h"
#endif

#include "GenericToolbox.Fs.h"
#include "GenericToolbox.Os.h"
#include "GenericToolbox.Utils.h"
#include "Logger.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <unistd.h>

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

  PythonInterface::bindUtils(module);
  PythonInterface::bindParametersManager(module);
  PythonInterface::bindSamplesManager(module);
  PythonInterface::bindDialDictionary(module);
  PythonInterface::bindPropagator(module);
  PythonInterface::bindDatasetManager(module);
  PythonInterface::bindStatisticalInference(module);
  PythonInterface::bindBackends(module);
  PythonInterface::bindFitter(module);
}
