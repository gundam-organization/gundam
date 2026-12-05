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


def make_input(directory):
    path = directory / "input.root"
    macro = directory / "makeInput.C"
    macro.write_text(r'''
#include <TFile.h>
#include <TGraph.h>
#include <TTree.h>
#include <TSystem.h>
{
  TFile file(OUTPUT, "RECREATE");
  TTree events("events", "events");
  int channel = 1, category = 0;
  double energy = 0.5, reco = 0.5;
  events.Branch("channel", &channel, "channel/I");
  events.Branch("category", &category, "category/I");
  events.Branch("energy", &energy, "energy/D");
  events.Branch("reco", &reco, "reco/D");
  events.Fill();
  events.Fill();
  category = 1;
  events.Fill();
  reco = 1.5;
  events.Fill();
  events.Write();

  TTree sample("sample", "sample");
  int parameter = 0, trueBin = 0, origin = 0, destination = 0;
  double nominal = 2.;
  TGraph response;
  sample.Branch("parameter", &parameter, "parameter/I");
  sample.Branch("channel", &channel, "channel/I");
  sample.Branch("category", &category, "category/I");
  sample.Branch("trueBin", &trueBin, "trueBin/I");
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
  category = 0;
  fill(1., .5);
  destination = 1;
  fill(0., .5);
  parameter = 1;
  destination = 0;
  fill(1., .5);
  destination = 1;
  fill(0., .25);

  // The reader ignores absolute rows from nominally empty calibration bins.
  category = 1;
  nominal = 0.;
  fill(0., 10.);
  sample.Write();
  file.Close();
  gSystem->Exit(0);
}
'''.replace("OUTPUT", json.dumps(str(path))))
    subprocess.run(["root", "-n", "-l", "-b", "-q", str(macro)], check=True)
    return path


def make_config(path):
    axes = [{"name": "reco", "edges": [0., 1., 2.]}]
    parameters = [
        {"name": name, "priorValue": 0., "priorType": "Flat"} for name in ("p", "q")
    ]
    parameters.append({"name": "norm", "priorValue": 1., "priorType": "Flat",
                       "dialSetDefinitions": [{"dialType": "Normalization", "applyCondition": "category == 0"}]})
    config = {"likelihoodInterfaceConfig": {
        "datasetManagerConfig": {"datasetList": [{"name": "input", "model": {"tree": "events", "filePathList": [str(path)]}}]},
        "propagatorConfig": {
            "sampleSetConfig": {"sampleList": [{"name": "sample", "binning": {"binningDefinition": axes}}]},
            "parametersManagerConfig": {"parameterSetList": [{"name": "test", "isEnabled": True, "nominalStepSize": .1,
                                                             "parameterDefinitions": parameters}]},
            "additiveResponseConfig": {
                "filePath": str(path),
                "eventVariables": ["channel", "category", "energy"],
                "trueEnergyEdges": [0., 1.],
                "parameters": [{"name": name, "parameterSet": "test"} for name in ("p", "q")],
                "samples": [{"name": "sample", "axes": axes}],
            },
        }},
        "enablePca": False, "scaleParStepWithChi2Response": False,
        "generateSamplePlots": False, "generateOneSigmaPlots": False}
    return config, parameters


def test_response(path):
    config, parameters = make_config(path)
    config_path = path.with_name("config.json")

    result_path = path.with_name("fit.root")
    for p, q in [(0., 0.), (1., 0.), (.5, .5), (1., 1.), (2., .5)]:
        parameters[0]["priorValue"] = p
        parameters[1]["priorValue"] = q
        parameters[2]["priorValue"] = 2.
        config_path.write_text(json.dumps({"fitterEngineConfig": config}))
        result = subprocess.run([executable("gundamFitter"), "-c", str(config_path),
                                 "-o", str(result_path), "-a", "-d", "-t", "2"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0, result.stdout
        with uproot.open(result_path) as root_file:
            model = root_file["FitterEngine/preFit/model/sample/histogram"]
            data = root_file["FitterEngine/preFit/data/sample/histogram"]
            contents, errors = model.values(), model.errors()
            assert (contents == data.values()).all()
        p = min(p, 1.)
        off = .5 * p / (1. - .5 * p + 1e-4) + .25 * q / (1. - .5 * q + 1e-4)
        fraction = (1. - .25 * q) / (1. + off)
        for content, error, coefficient in zip(contents, errors, [fraction, fraction * off], strict=True):
            assert math.isclose(content, 1. + 4. * coefficient, abs_tol=1e-12)
            assert math.isclose(error, math.sqrt(1. + 8. * coefficient**2), abs_tol=1e-12)


def test_gradient(path, dial_type):
    import GUNDAM

    config, _ = make_config(path)
    options = config["likelihoodInterfaceConfig"]
    options["jointProbabilityConfig"] = {"type": "BarlowBeestonLiteGaussian"}
    if dial_type is not None:
        options["propagatorConfig"]["additiveResponseConfig"]["dialType"] = dial_type

    builder = GUNDAM.ConfigUtils.ConfigBuilder()
    builder.setConfigFromYamlString(json.dumps(config))
    engine = GUNDAM.FitterEngine()
    engine.setConfig(GUNDAM.ConfigUtils.ConfigReader(builder.getConfig()))
    engine.configure()
    likelihood = engine.getLikelihoodInterface()
    likelihood.setForceAsimovData(True)
    engine.initialize()
    parameters = likelihood.getModelPropagator().getParametersManager().getParameterSetsList()[0].getParameterList()

    for values in ((.33, .57, 1.4), (1.2, .43, .8)):
        for parameter, value in zip(parameters, values, strict=True):
            parameter.setParameterValue(value)
        gradient = GUNDAM.ParameterGradient()
        for parameter in parameters:
            gradient.resetValue(parameter)
        likelihood.evalGradient(gradient)
        for parameter, value in zip(parameters, values, strict=True):
            step = 1e-5
            parameter.setParameterValue(value + step)
            likelihood.propagateAndEvalLikelihood()
            high = likelihood.getLastLikelihood()
            parameter.setParameterValue(value - step)
            likelihood.propagateAndEvalLikelihood()
            low = likelihood.getLastLikelihood()
            parameter.setParameterValue(value)

            numeric = (high - low) / (2 * step)
            analytic = gradient.getValue(parameter)
            assert math.isclose(analytic, numeric, rel_tol=1e-5, abs_tol=1e-6), (dial_type, analytic, numeric)


def test_backend_rejected(path):
    import GUNDAM

    if not hasattr(GUNDAM, "BackendManager"):
        return
    config, _ = make_config(path)
    config_path = path.with_name("backend.json")
    config_path.write_text(json.dumps({"fitterEngineConfig": config}))
    result = subprocess.run([executable("gundamFitter"), "-c", str(config_path),
                             "-o", str(path.with_name("backend.root")), "-a", "-d", "--backend", "CPU"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode != 0 and "Additive RF is not implemented for backends" in result.stdout, result.stdout


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        path = make_input(Path(work))
        test_response(path)
        test_gradient(path, None)
        test_gradient(path, "Graph")
        test_backend_rejected(path)
    print("SUCCESS: Additive RF propagation, composition, MC variance and analytic gradients.")
