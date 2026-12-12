#ifndef GUNDAM_PYTHON_OPAQUE_VECTORS_H
#define GUNDAM_PYTHON_OPAQUE_VECTORS_H

#include "EventDialCache.h"
#include "Histogram.h"
#include "ParameterSet.h"
#include "Sample.h"

#include <pybind11/stl_bind.h>

// Keep the same casters wherever these vectors cross the Python boundary.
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

#endif
