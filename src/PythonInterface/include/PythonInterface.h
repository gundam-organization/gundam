#ifndef GUNDAM_PYTHON_INTERFACE_H
#define GUNDAM_PYTHON_INTERFACE_H

#include <pybind11/pybind11.h>

namespace PythonInterface {
void bindUtils(pybind11::module_& module);
void bindParametersManager(pybind11::module_& module);
void bindSamplesManager(pybind11::module_& module);
void bindDialDictionary(pybind11::module_& module);
void bindPropagator(pybind11::module_& module);
void bindDatasetManager(pybind11::module_& module);
void bindStatisticalInference(pybind11::module_& module);
void bindBackends(pybind11::module_& module);
void bindFitter(pybind11::module_& module);
}
#endif
