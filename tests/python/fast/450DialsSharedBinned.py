#!/usr/bin/env python3
"""Binned curves can share data while keeping independent bin associations."""
import json
import math
import subprocess
import sys
from importlib import import_module
from pathlib import Path


def write_input(path):
    # ROOT object branches/containers are written by a separate C++ process.
    macro = Path.cwd() / "450DialsSharedBinned-input.C"
    macro.write_text(r'''#include <TFile.h>
#include <TTree.h>
#include <TGraph.h>
#include <TSystem.h>
#include <TObjArray.h>
#include <limits>
#include <vector>
{
 {
  TFile output(OUTPUT_PATH, "RECREATE");
  TTree tree("events", "events");
  double x = 0., y = 0.;
  tree.Branch("X", &x, "X/D");
  tree.Branch("Y", &y, "Y/D");
  // Include exact edges and a NaN to exercise the grid and its scan fallback.
  for (double row : {-2., 0.}) {
    y = row;
    for (double column : {.25, .75, 1., 1.25, 1.75, 2., 2.25, 2.75, 3., 3.25,
                          std::numeric_limits<double>::quiet_NaN()}) {
      x = column;
      tree.Fill();
    }
  }
  tree.Write();
  auto writeDials = [](const char* name, const std::vector<double>& scales) {
    TObjArray dials;
    dials.SetOwner(true);
    for (double scale : scales) {
      auto* graph = new TGraph(4);
      for (int knot = 0; knot < 4; ++knot) {
        double x = knot - 1.;
        graph->SetPoint(knot, x, 1. + scale*x*x);
      }
      dials.Add(graph);
    }
    dials.Write(name, TObject::kSingleKey);
  };
  writeDials("firstDials", {.125, 0., .125, .25, 0., .125, .25, .0625});
  writeDials("secondDials", {0., .0625, .125, .25, .25, 0., .0625, .125});
 }
 gSystem->Exit(0);
}
'''.replace("OUTPUT_PATH", json.dumps(str(path))))
    subprocess.run(["root", "-n", "-l", "-b", "-q", str(macro)], check=True)

def exercise(path, threads):
    import GUNDAM
    GUNDAM.setLightOutputMode(True)
    GUNDAM.setNumberOfThreads(threads)
    binning = {'binningDefinition': [{'name': 'Y', 'edges': [-2, 0, 3]},
                                      {'name': 'X', 'edges': [0, 1, 2, 3, 4]}]}
    config = {'enablePca': False, 'scaleParStepWithChi2Response': False,
              'generateSamplePlots': False, 'generateOneSigmaPlots': False,
              'likelihoodInterfaceConfig': {
        'jointProbabilityConfig': {'type': 'LeastSquares', 'lsqPoissonianApproximation': True},
        'dataSetList': [{'name': 'input', 'model': {
            'tree': 'events', 'filePathList': [str(path)], 'allowMultipleSamplesPerEntry': True}}],
        'propagatorConfig': {
            'sampleSetConfig': {'sampleList': [{'name': name, 'binning': binning}
                                             for name in ('first', 'overlap')]},
            'parametersManagerConfig': {'parameterSetList': [{
                'name': 'shape', 'isEnabled': True, 'nominalStepSize': .1,
                'parameterDefinitions': [{'parameterName': 'p', 'priorValue': .5, 'priorType': 'Flat'}],
                'dialSetDefinitions': [{'dialType': 'Spline', 'binning': binning,
                    'dialsFilePath': str(path), 'dialsList': name,
                    'dialInputList': [{'name': 'p'}]} for name in ('firstDials', 'secondDials')]}]}}}}
    engine = GUNDAM.FitterEngine()
    engine.configure(GUNDAM.ConfigUtils.ConfigReader(GUNDAM.JsonType(json.dumps(config))))
    engine.initialize()
    likelihood = engine.getLikelihoodInterface()
    propagator = likelihood.getModelPropagator()
    interfaces = [dial.getDialInterface() for entry in propagator.getEventDialCache().getCache()
                  for dial in entry.getDialResponseCacheList()]
    samples = propagator.getSampleSet().getSampleList()
    histograms = [sample.getHistogram() for sample in samples]
    assert histograms[0].getBinningId() == histograms[1].getBinningId()
    bins = [context.bin for context in histograms[0].getBinContextList()]
    # Each collection disables a different response while sharing the full geometry.
    assert len(interfaces) == 64, len(interfaces)
    assert len({id(interface) for interface in interfaces}) == 12
    for interface in interfaces:
        dial_bin = interface.getDialBinRef()
        assert dial_bin is bins[dial_bin.getIndex()]
    parameter = propagator.getParametersManager().getParameterSetsList()[0].getParameterList()[0]
    for value in (.5, 0., 1.5, .25, .5):
        parameter.setParameterValue(value)
        likelihood.propagateAndEvalLikelihood()
        expected = [count * (1 + first * value**2) * (1 + second * value**2)
                    for count, first, second in zip((3, 3, 3, 2) * 2,
                                                     (.125, 0., .125, .25, 0., .125, .25, .0625),
                                                     (0., .0625, .125, .25, .25, 0., .0625, .125))]
        for sample in samples:
            actual = [content.sumWeights for content in sample.getHistogram().getBinContentList()]
            assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                       for a, b in zip(actual, expected)), (actual, expected)


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    path = Path.cwd() / '450DialsSharedBinned.root'
    write_input(path)
    for threads in (1, 2):
        exercise(path, threads)
    print('SUCCESS: binned dial sharing preserves bin selection and event weights.')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--write-input':
        write_input(Path(sys.argv[2]))
    else:
        main()
