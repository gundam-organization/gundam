#!/usr/bin/env python3
"""Check sparse Additive RF migration after ordinary event reweighting."""
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "helpers"))
from CalcXsec import executable


RESPONSE_BINNING = {"binningDefinition": [
    {"name": "energy", "edges": [0., 1.]},
    {"name": "category", "values": [0, 1]},
]}


def make_input(directory):
    path = directory / "input.root"
    macro = directory / "makeInput.C"
    macro.write_text(r'''
#include <TFile.h>
#include <TGraph.h>
#include <TObjString.h>
#include <TTree.h>
#include <TSystem.h>
{
  TFile file(OUTPUT, "RECREATE");
  TTree events("events", "events");
  int category = 0;
  double energy = 0.5, reco = 0.5;
  events.Branch("category", &category, "category/I");
  events.Branch("energy", &energy, "energy/D");
  events.Branch("reco", &reco, "reco/D");
  events.Fill();
  events.Fill();
  category = 1;
  energy = 1.;
  events.Fill();
  energy = .5;
  reco = 1.5;
  events.Fill();
  events.Write();

  TTree sample("sample", "sample");
  int parameter = 0, responseBin = 0, origin = 0, destination = 0;
  double energyMin = 0., energyMax = 1.;
  double nominal = 2.;
  TGraph response;
  sample.Branch("parameter", &parameter, "parameter/I");
  sample.Branch("responseBin", &responseBin, "responseBin/I");
  sample.Branch("energyMin", &energyMin, "energyMin/D");
  sample.Branch("energyMax", &energyMax, "energyMax/D");
  sample.Branch("recoBinOrig", &origin, "recoBinOrig/I");
  sample.Branch("recoBinAfter", &destination, "recoBinAfter/I");
  sample.Branch("nomOrig", &nominal, "nomOrig/D");
  sample.Branch("graph", &response, 32000, 0);
  auto fill = [&](double nominalResponse, double shiftedResponse){
    response.SetPoint(0, 0., nominalResponse);
    response.SetPoint(1, .2, .8 * nominalResponse + .2 * shiftedResponse);
    response.SetPoint(2, .7, .3 * nominalResponse + .7 * shiftedResponse);
    response.SetPoint(3, 1., shiftedResponse);
    sample.Fill();
  };
  fill(1., .5);
  destination = 1;
  fill(0., .5);
  parameter = 1;
  destination = 0;
  fill(1., .5);
  destination = 1;
  fill(0., .25);
  auto* inclusive = sample.CloneTree();
  inclusive->SetName("inclusive");
  inclusive->Write();

  // The event with energy on the upper edge must not use this curve.
  responseBin = 1;
  parameter = 0;
  fill(0., .25);
  // The reader ignores absolute rows from nominally empty calibration bins.
  origin = 1;
  nominal = 0.;
  fill(0., 10.);
  sample.Write();
  sample.Write("treeResponses");
  nominal = 1.;
  fill(1., .5);
  sample.Write("parallelResponses");
  TObjString(BINNING_JSON).Write("sample_responseBinning");
  file.Close();
  gSystem->Exit(0);
}
'''.replace("OUTPUT", json.dumps(str(path))).replace("BINNING_JSON", json.dumps(json.dumps(RESPONSE_BINNING))))
    subprocess.run(["root", "-n", "-l", "-b", "-q", str(macro)], check=True)
    return path


def make_config(path, inclusive=False, tree_binning=False):
    axes = [{"name": "reco", "edges": [0., 1., 2.]}]
    sample = "inclusive" if inclusive else "sample"
    response_sample = {"name": sample, "axes": axes}
    if tree_binning:
        response_sample = {"name": sample, "binnedDialsPath": f"{path}:treeResponses:graph",
                           "dialsBinningDefinition": [
                               {"name": "energy", "minValueBranch": "energyMin", "maxBranchValue": "energyMax"},
                               {"name": "category", "valueBranch": "responseBin"},
                           ]}
    elif not inclusive:
        response_sample["binning"] = RESPONSE_BINNING
    parameters = [
        {"name": name, "priorValue": 0., "priorType": "Flat"} for name in ("p", "q")
    ]
    parameters.append({"name": "norm", "priorValue": 1., "priorType": "Flat",
                       "dialSetDefinitions": [{"dialType": "Normalization", "applyCondition": "category == 0"}]})
    config = {"likelihoodInterfaceConfig": {
        "datasetManagerConfig": {"datasetList": [{"name": "input", "model": {"tree": "events", "filePathList": [str(path)]}}]},
        "propagatorConfig": {
            "sampleSetConfig": {"sampleList": [{"name": sample, "binning": {"binningDefinition": axes}}]},
            "parametersManagerConfig": {"parameterSetList": [{"name": "test", "isEnabled": True, "nominalStepSize": .1,
                                                             "parameterDefinitions": parameters}]},
            "additiveResponseConfig": {
                "filePath": str(path),
                "parameters": [{"name": name, "parameterSet": "test"} for name in ("p", "q")],
                "samples": [response_sample],
            },
        }},
        "enablePca": False, "scaleParStepWithChi2Response": False,
        "generateSamplePlots": False, "generateOneSigmaPlots": False}
    if tree_binning:
        del config["likelihoodInterfaceConfig"]["propagatorConfig"]["additiveResponseConfig"]["filePath"]
    return config, parameters


def test_response(path, inclusive=False, tree_binning=False, split_path=False, backend=False):
    config, parameters = make_config(path, inclusive, tree_binning)
    if split_path:
        response = config["likelihoodInterfaceConfig"]["propagatorConfig"]["additiveResponseConfig"]
        response_sample = response["samples"][0]
        del response_sample["binnedDialsPath"]
        response_sample.update(dialsFilePath=str(path), dialsTreePath="treeResponses", dialsBranch="graph")
    sample = "inclusive" if inclusive else "sample"
    config_path = path.with_name("config.json")

    result_path = path.with_name("fit.root")
    points = [(1., 1.)] if inclusive or tree_binning else [(0., 0.), (1., 0.), (.5, .5), (1., 1.), (2., .5)]
    for p, q in points:
        parameters[0]["priorValue"] = p
        parameters[1]["priorValue"] = q
        parameters[2]["priorValue"] = 2.
        config_path.write_text(json.dumps({"fitterEngineConfig": config}))
        command = [executable("gundamFitter"), "-c", str(config_path),
                   "-o", str(result_path), "-a", "-d", "-t", "2"]
        if backend:
            command.extend(["--backend", "CPU"])
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0, result.stdout
        with uproot.open(result_path) as root_file:
            model = root_file[f"FitterEngine/preFit/model/{sample}/histogram"]
            data = root_file[f"FitterEngine/preFit/data/{sample}/histogram"]
            contents, errors = model.values(), model.errors()
            assert (contents == data.values()).all()
            tree = root_file[f"FitterEngine/preFit/model/{sample}/events_TTree"]
            if "Leaves" in tree:
                assert "energy" not in tree["Leaves"].array(library="np").dtype.names
        p = min(p, 1.)
        off = .5 * p / (1. - .5 * p + 1e-4) + .25 * q / (1. - .5 * q + 1e-4)
        fraction = (1. - .25 * q) / (1. + off)
        unaffected = [0., 1.] if inclusive else [1., 1.]
        source_yield, source_variance = (5., 9.) if inclusive else (4., 8.)
        for content, error, coefficient, background in zip(
                contents, errors, [fraction, fraction * off], unaffected, strict=True):
            assert math.isclose(content, background + source_yield * coefficient, abs_tol=1e-12)
            assert math.isclose(error, math.sqrt(background + source_variance * coefficient**2), abs_tol=1e-12)


def test_coefficient_cache(path):
    import GUNDAM

    GUNDAM.setLightOutputMode(True)
    GUNDAM.setNumberOfThreads(2)
    config, _ = make_config(path, tree_binning=True)
    response = config["likelihoodInterfaceConfig"]["propagatorConfig"]["additiveResponseConfig"]
    response["samples"][0]["binnedDialsPath"] = f"{path}:parallelResponses:graph"
    engine = GUNDAM.FitterEngine()
    engine.configure(GUNDAM.ConfigUtils.ConfigReader(GUNDAM.JsonType(json.dumps(config))))
    likelihood = engine.getLikelihoodInterface()
    likelihood.setDataType(GUNDAM.LikelihoodInterface.DataType.Asimov)
    engine.initialize()
    propagator = likelihood.getModelPropagator()
    p, q, norm = propagator.getParametersManager().getParameterSetsList()[0].getParameterList()
    histogram = propagator.getSampleSet().getSampleList()[0].getHistogram()
    for shift, normalization in [(1., 2.), (1., 3.), (.5, 3.), (1., 2.)]:
        p.setParameterValue(shift)
        q.setParameterValue(1.)
        norm.setParameterValue(normalization)
        propagator.propagateParameters()
        off = .5 * shift / (1. - .5 * shift + 1e-4) + .25 / (.5 + 1e-4)
        fraction = .75 / (1. + off)
        # A second source in bin 1 has a diagonal response to p only.
        for bin_content, coefficient, background in zip(
                histogram.getBinContentList(), [fraction, fraction * off], [1., 1. - .5 * shift], strict=True):
            assert math.isclose(bin_content.sumWeights, background + 2. * normalization * coefficient, abs_tol=1e-12)
            variance = background**2 + 2. * (normalization * coefficient)**2
            assert math.isclose(bin_content.sqrtSumSqWeights, math.sqrt(variance), abs_tol=1e-12)


def test_mismatched_metadata(path):
    config, _ = make_config(path)
    response = config["likelihoodInterfaceConfig"]["propagatorConfig"]["additiveResponseConfig"]
    response["samples"][0]["binning"] = {"binningDefinition": [
        {"name": "energy", "edges": [0., 1.]}, {"name": "category", "values": [1, 0]},
    ]}
    config_path = path.with_name("mismatch.json")
    config_path.write_text(json.dumps({"fitterEngineConfig": config}))
    result = subprocess.run([executable("gundamFitter"), "-c", str(config_path),
                             "-o", str(path.with_name("mismatch.root")), "-a", "-d"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode != 0 and "binning metadata mismatch" in result.stdout, result.stdout


def test_gradient(path, dial_type, tree_binning=False, backend=False, cap=None):
    import GUNDAM

    config, _ = make_config(path, tree_binning=tree_binning)
    options = config["likelihoodInterfaceConfig"]
    options["jointProbabilityConfig"] = {"type": "BarlowBeestonLiteGaussian"}
    propagator_config = options["propagatorConfig"]
    response = propagator_config["additiveResponseConfig"]
    if backend:
        options["backendManagerConfig"] = {"isEnabled": True, "type": "CPU"}
        config["minimizerConfig"] = {"useAnalyticGradient": True}
        response["allowDialExtrapolation"] = True
        options["externalConstraints"] = {"isEnabled": True, "constraintsList": [{
            "name": "migration calibration",
            "parameters": [{"name": "scale", "parameterSetName": "test", "parameterName": "p"}],
            "formula": "[scale]",
            "type": {"name": "gaussian", "mean": .2, "stdDev": .5},
        }]}
    if cap is not None:
        propagator_config["globalEventReweightCap"] = cap
    if tree_binning:
        response["samples"][0]["binnedDialsPath"] = f"{path}:parallelResponses:graph"
    if dial_type is not None:
        response["dialType"] = dial_type

    builder = GUNDAM.ConfigUtils.ConfigBuilder()
    builder.setConfigFromYamlString(json.dumps(config))
    engine = GUNDAM.FitterEngine()
    engine.setConfig(GUNDAM.ConfigUtils.ConfigReader(builder.getConfig()))
    engine.configure()
    likelihood = engine.getLikelihoodInterface()
    likelihood.setForceAsimovData(True)
    engine.initialize()
    parameters = likelihood.getModelPropagator().getParametersManager().getParameterSetsList()[0].getParameterList()

    points = [(.33, .57, 1.4), (1.2, .43, .8)]
    if backend:
        assert engine.getBackendsManager().getActiveBackendName() == "CPU"
        points += [(.41, 4.5, 1.4), (.41, .46, 1.4), (.41, .46, 1.4)]
    for values in points:
        for parameter, value in zip(parameters, values, strict=True):
            parameter.setParameterValue(value)
        gradient = GUNDAM.ParameterGradient()
        for parameter in parameters:
            gradient.resetValue(parameter)
        engine.evalGradient(gradient)
        for parameter, value in zip(parameters, values, strict=True):
            step = 1e-5
            parameter.setParameterValue(value + step)
            engine.evaluateLikelihood()
            high = likelihood.getLastLikelihood()
            parameter.setParameterValue(value - step)
            engine.evaluateLikelihood()
            low = likelihood.getLastLikelihood()
            parameter.setParameterValue(value)

            numeric = (high - low) / (2 * step)
            analytic = gradient.getValue(parameter)
            assert math.isclose(analytic, numeric, rel_tol=1e-5, abs_tol=1e-6), (dial_type, analytic, numeric)


def test_cpu_backend(path, dial_type, likelihood_type):
    import GUNDAM

    if not hasattr(GUNDAM, "BackendManager"):
        return
    config, _ = make_config(path, tree_binning=True)
    options = config["likelihoodInterfaceConfig"]
    options["jointProbabilityConfig"] = {"type": likelihood_type}
    response = options["propagatorConfig"]["additiveResponseConfig"]
    response.update(dialType=dial_type, allowDialExtrapolation=True)
    response["samples"][0]["binnedDialsPath"] = f"{path}:parallelResponses:graph"
    # Check global bin offsets with a regular sample before the migrating sample.
    samples = options["propagatorConfig"]["sampleSetConfig"]["sampleList"]
    samples.insert(0, {**samples[0], "name": "unaffected",
                       "binning": {"binningDefinition": [{"name": "reco", "edges": [0., 1., 2., 3.]}]}})
    options["datasetManagerConfig"]["datasetList"][0]["model"]["allowMultipleSamplesPerEntry"] = True

    engine = GUNDAM.FitterEngine()
    engine.configure(GUNDAM.ConfigUtils.ConfigReader(GUNDAM.JsonType(json.dumps(config))))
    likelihood = engine.getLikelihoodInterface()
    likelihood.setForceAsimovData(True)
    engine.initialize()
    propagator = likelihood.getModelPropagator()
    parameters = propagator.getParametersManager().getParameterSetsList()[0].getParameterList()
    samples = propagator.getSampleSet().getSampleList()

    def evaluate(point):
        for parameter, value in zip(parameters, point, strict=True):
            parameter.setParameterValue(value)
        engine.evaluateLikelihood()
        return [
            likelihood.getLastLikelihood(),
            *(value for sample in samples for bin_content in sample.getHistogram().getBinContentList()
              for value in (bin_content.sumWeights, bin_content.sqrtSumSqWeights)),
            *(event.getWeights().current for sample in samples for event in sample.getEventList()),
        ]

    # Include changes in reweight parameters only, migration parameters only,
    # and a point where the response removes the yield of a source.
    points = [(0., 0., 1.), (.7, .4, 2.), (.7, .4, 3.), (.2, .4, 3.), (.4, 4.5, 2.), (0., 0., 1.)]
    reference = [evaluate(point) for point in points]
    manager = engine.getBackendsManager()
    manager.activate("CPU")
    assert manager.hasBackend() and manager.getActiveBackendName() == "CPU"
    for point, expected in zip(points, reference, strict=True):
        for actual, wanted in zip(evaluate(point), expected, strict=True):
            assert math.isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-12), (dial_type, point, actual, wanted)

    for name in manager.getAvailableBackendNames():
        if name == "CPU":
            continue
        try:
            manager.activate(name)
        except RuntimeError as error:
            assert "Additive RF requires the CPU backend" in str(error), error
        else:
            raise AssertionError(f"Backend {name} accepted Additive RF")
        assert manager.getActiveBackendName() == "CPU"

    manager.deactivateBackend()
    assert not manager.hasBackend()
    assert evaluate(points[0]) == reference[0]


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        path = make_input(Path(work))
        test_response(path)
        test_response(path, inclusive=True)
        test_response(path, tree_binning=True)
        test_response(path, tree_binning=True, split_path=True)
        test_mismatched_metadata(path)
        test_coefficient_cache(path)
        test_gradient(path, None)
        test_gradient(path, "Graph")
        test_gradient(path, "Graph", tree_binning=True)
        import GUNDAM
        if hasattr(GUNDAM, "BackendManager"):
            test_response(path, tree_binning=True, backend=True)
        test_cpu_backend(path, "Graph", "BarlowBeestonLiteGaussian")
        test_cpu_backend(path, "Spline", "PoissonLLH")
        if hasattr(GUNDAM, "BackendManager"):
            test_gradient(path, "Graph", tree_binning=True, backend=True)
            test_gradient(path, "Spline", tree_binning=True, backend=True, cap=1.1)
    print("SUCCESS: Additive RF propagation, composition, MC variance and analytic gradients.")
