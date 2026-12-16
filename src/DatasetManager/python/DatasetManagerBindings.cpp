#include "PythonInterface.h"
#include "DatasetDefinition.h"
#include "DatasetManager.h"

#include <pybind11/stl.h>

void PythonInterface::bindDatasetManager(pybind11::module_& module){
  pybind11::class_<DatasetDefinition>(module, "DatasetDefinition")
  .def("initialize", pybind11::overload_cast<>(&DatasetDefinition::initialize), pybind11::return_value_policy::reference)
  ;
  pybind11::class_<DatasetManager>(module, "DatasetManager")
  .def(pybind11::init())
  .def("getDatasetList", pybind11::overload_cast<>(&DatasetManager::getDatasetList), pybind11::return_value_policy::reference_internal)
  .def("setDebugLoadDatasetFraction", &DatasetManager::setDebugLoadDatasetFraction, pybind11::arg("fraction"))
  ;
}
