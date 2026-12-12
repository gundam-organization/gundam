#include "PythonInterface.h"
#include "OpaqueVectors.h"

#include <pybind11/stl.h>

void PythonInterface::bindDialDictionary(pybind11::module_& module){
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
}
