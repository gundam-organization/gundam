#include "PythonInterface.h"

#ifdef GUNDAM_USING_BACKENDS
#include "BackendFactory.h"
#include "BackendManager.h"
#include "CpuBackend.h"
#ifdef GUNDAM_USING_CUDA
#include "CudaBackend.h"
#endif
#ifdef __APPLE__
#include "MpsBackend.h"
#endif
#include "ConfigUtils.h"
#include "Logger.h"
#endif

#include <pybind11/stl.h>

void PythonInterface::bindBackends(pybind11::module_& module){
  module.def("isBackendAvailable", [](const std::string& backend_){
#ifdef GUNDAM_USING_BACKENDS
    return Backends::isBackendAvailable(backend_);
#else
    (void) backend_;
    return false;
#endif
  }, pybind11::arg("backend"), "Check backend build support and device visibility without initializing a fitter.");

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
}
