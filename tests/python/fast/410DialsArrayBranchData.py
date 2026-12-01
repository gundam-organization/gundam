#!/usr/bin/env python3
"""Compare TArrayF/TArrayD spline inputs with equivalent TGraph branches."""
import json
import math
import sys
import subprocess
from pathlib import Path
from importlib import import_module

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))


def write_input(path, offset, variant="regular"):
    # uproot cannot write these TArray/TGraph object branches.
    macro = Path.cwd() / f"410DialsArrayBranchData-{offset}-input.C"
    macro.write_text(r'''#include <TFile.h>
#include <TTree.h>
#include <TGraph.h>
#include <TArrayF.h>
#include <TArrayD.h>
#include <TSystem.h>
#include <string>
#include <vector>
{
 {
  TFile output(OUTPUT_PATH, "RECREATE");
  TTree tree("events", "events");
  double coordinate = .5;
  TArrayF xs(4);
  TArrayD ys(4);
  TArrayF* parameters = &xs;
  TArrayD* responses = &ys;
  TGraph graphObject(4);
  TGraph* graph = &graphObject;
  tree.Branch("X", &coordinate, "X/D");
  tree.Branch("parameters", "TArrayF", &parameters);
  tree.Branch("responses", "TArrayD", &responses);
  tree.Branch("graph", "TGraph", &graph, 32000, 0);
  const std::string variant = VARIANT;
  for (int event = OFFSET; event < OFFSET + 3; ++event) {
    std::vector<double> knots{-1., 0., 1., 2. + event};
    if (variant == "edge") knots.resize(event % 4);
    if (variant == "trimmed") knots.erase(knots.begin());
    xs.Set(knots.size()); ys.Set(knots.size()); graph->Set(knots.size());
    for (int point = 0; point < int(knots.size()); ++point) {
      double x = knots[point];
      double y = 1. + (event + 1)*.125*x*x;
      if (variant == "edge" && event == 1) y = 1.25;
      if (variant == "untrimmed" && x == -1.) y = 3.;
      xs[point] = x; ys[point] = y;
      graph->SetPoint(point, x, y);
    }
    if (variant == "mismatch") ys.Set(knots.size() + 1);
    tree.Fill();
  }
  tree.Write();
 }
 gSystem->Exit(0);
}
'''.replace("OUTPUT_PATH", json.dumps(str(path))).replace("VARIANT", json.dumps(variant))
        .replace("OFFSET", str(offset)))
    subprocess.run(["root", "-n", "-l", "-b", "-q", str(macro)], check=True)


def evaluate(paths, branch_data, backend, dial_type="Spline", options="", knot_limits=None,
             friend_paths=None, definition_range=None):
    import json
    import GUNDAM
    print("Testing module:", GUNDAM.__file__, flush=True)
    GUNDAM.setLightOutputMode(True)
    GUNDAM.setNumberOfThreads(2)
    input_files = [str(path) for path in paths]
    if friend_paths is not None:
        input_files = [dict(name=path.stem, path=str(path), friendList=[dict(name='dials', path=f'{friend}:events')])
                       for path, friend in zip(paths, friend_paths)]
    builder = GUNDAM.ConfigUtils.ConfigBuilder()
    builder.setConfigFromYamlString(f"""
likelihoodInterfaceConfig:
  jointProbabilityConfig:
    type: LeastSquares
    lsqPoissonianApproximation: true
  dataSetList:
    - name: arrays
      model:
        tree: events
        filePathList: {json.dumps(input_files)}
  backendManagerConfig:
    isEnabled: {str(backend).lower()}
    type: CPU
  propagatorConfig:
    sampleSetConfig:
      sampleList:
        - name: sample
          binning: {{binningDefinition: [{{name: X, edges: [0, 1]}}]}}
          dataSets: [arrays]
    parametersManagerConfig:
      parameterSetList:
        - name: spline
          isEnabled: true
          nominalStepSize: 0.1
          parameterDefinitions:
            - parameterName: p
              priorValue: 0.0
              priorType: Flat
          dialSetDefinitions:
            - dialType: {dial_type}
              options: {json.dumps(options)}
              {"knotResponseLimits: " + json.dumps(knot_limits) if knot_limits is not None else ""}
              {"definitionRange: " + json.dumps(definition_range) if definition_range is not None else ""}
              {branch_data}
              dialInputList: [{{name: p}}]
""")
    engine = GUNDAM.FitterEngine()
    engine.setConfig(GUNDAM.ConfigUtils.ConfigReader(builder.getConfig()))
    engine.configure()
    likelihood = engine.getLikelihoodInterface()
    engine.initialize()
    propagator = likelihood.getModelPropagator()
    parameter = propagator.getParametersManager().getParameterSetsList()[0].getParameterList()[0]
    results = []
    for value in [0.0, -0.5, 0.5, 1.0, 1.5]:
        parameter.setParameterValue(value)
        likelihood.propagateAndEvalLikelihood()
        content = propagator.getSampleSet().getSampleList()[0].getHistogram().getBinContentList()[0]
        results.append((content.sumWeights, content.sqrtSumSqWeights))
    return results


def expect_failure(paths, config, message, index):
    # Isolate invalid inputs, but require a caught exception rather than a native crash.
    payload = json.dumps({"paths": [str(path) for path in paths], "config": config, "message": message})
    log_path = Path(f"410DialsArrayBranchData-invalid-{index}.log")
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--check-invalid", payload],
                                capture_output=True, text=True, errors="replace", timeout=60)
    except subprocess.TimeoutExpired as error:
        # TimeoutExpired can contain bytes even with text=True. Preserve native
        # diagnostics so CI reports where the loader stopped.
        output = [part.decode(errors="replace") if isinstance(part, bytes) else part or ""
                  for part in (error.stdout, error.stderr)]
        log_path.write_text("".join(output))
        print("".join(output)[-4000:], file=sys.stderr, flush=True)
        raise
    log = result.stdout + result.stderr
    log_path.write_text(log)
    assert result.returncode == 0 and "SUCCESS: caught expected loader exception" in log, (config, result.returncode, log[-4000:])


def main(full=False):
    paths = [Path.cwd() / f"410DialsArrayBranchData-{i}.root" for i in range(2)]
    for i, path in enumerate(paths):
        write_input(path, i * 3)
    reference = evaluate(paths, "dialBranchData: graph", False)
    for backend in [False, True]:
        for config in ["dialBranchData: graph",
                       "dialBranchData: {parameterValuesTArray: parameters, weightValuesTArray: responses}"]:
            result = evaluate(paths, config, backend)
            for actual, expected in zip(result, reference):
                for a, b in zip(actual, expected):
                    if not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7):
                        raise RuntimeError(f"Mismatch ({config}, CPU={backend}): {result} != {reference}")
    if not math.isclose(reference[0][0], 6.0):
        raise RuntimeError(f"Unexpected prior sum: {reference}")
    if math.isclose(reference[2][0], reference[0][0]):
        raise RuntimeError("Spline response did not change")

    # The discarded knot lies off the parabola through the retained points.
    trimmed = Path.cwd() / "410DialsArrayBranchData-trimmed.root"
    untrimmed = Path.cwd() / "410DialsArrayBranchData-untrimmed.root"
    write_input(trimmed, 0, "trimmed")
    write_input(untrimmed, 0, "untrimmed")
    for backend in (False, True):
        expected = evaluate([trimmed], "dialBranchData: graph", backend, options="not-a-knot")
        actual = evaluate([untrimmed], "dialBranchData: graph", backend, options="not-a-knot",
                          definition_range=[0., 4.])
        assert all(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)
                   for result, expected_step in zip(actual, expected)
                   for a, b in zip(result, expected_step)), (backend, actual, expected)

    # Three files with two readers force a reader to cross a file boundary.
    # The arrays live in friends, so cached branch pointers must be refreshed.
    import uproot
    from array import array
    friend_paths = paths + [Path.cwd() / '410DialsArrayBranchData-2.root']
    write_input(friend_paths[-1], 6)
    main_paths = [Path.cwd() / f'410DialsArrayBranchData-main-{i}.root' for i in range(3)]
    for path in main_paths:
        with uproot.recreate(path) as output:
            tree = output.mktree('events', {'X': 'float64'})
            tree.extend({'X': array('d', [.5, .5, .5])})
    friend_reference = evaluate(friend_paths, 'dialBranchData: graph', False)
    for backend in (False, True):
        actual = evaluate(main_paths,
                          'dialBranchData: {parameterValuesTArray: dials.parameters, weightValuesTArray: dials.responses}',
                          backend, friend_paths=friend_paths)
        for result, expected in zip(actual, friend_reference):
            assert all(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)
                       for a, b in zip(result, expected)), (actual, friend_reference)
    if not full:
        print('SUCCESS: TArray spline inputs match TGraph with legacy and CPU propagation.')
        return 0
    for i, path in enumerate(paths):
        write_input(path, i * 3, "edge")
    reference = evaluate(paths, "dialBranchData: graph", False)
    for backend in [False, True]:
        actual = evaluate(paths, "dialBranchData: {parameterValuesTArray: parameters, weightValuesTArray: responses}", backend)
        for a, b in zip(actual, reference):
            if not all(math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7) for x, y in zip(a, b)):
                raise RuntimeError(f"Empty/constant/small arrays: {actual} != {reference}")
    for index, (config, message) in enumerate([
        ("dialBranchData: {parameterValuesTArray: X, weightValuesTArray: responses}", "must contain a TArray"),
        ("dialBranchData: {parameterValuesTArray: missing, weightValuesTArray: responses}", "Missing dialBranchData branch"),
        ("dialBranchData: {parameterValuesTArray: '', weightValuesTArray: responses}", "non-empty"),
    ]):
        expect_failure(paths, config, message, index)
    write_input(paths[0], 0, "mismatch")
    expect_failure(paths[:1], "dialBranchData: {parameterValuesTArray: parameters, weightValuesTArray: responses}",
                   "array size mismatch", 3)
    print("SUCCESS: TArray spline inputs match TGraph, including edge cases and CPU propagation.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--write-input":
        write_input(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "regular")
    elif len(sys.argv) > 1 and sys.argv[1] == "--check-invalid":
        payload = json.loads(sys.argv[2])
        # Repeat initialization failures to exercise reader/filler scheduling.
        for attempt in range(5):
            try:
                evaluate([Path(path) for path in payload["paths"]], payload["config"], False)
            except RuntimeError as error:
                assert payload["message"] in str(error), str(error)
                print("SUCCESS: caught expected loader exception:", error, flush=True)
            else:
                raise AssertionError("Invalid dial input was accepted")
    else:
        sys.exit(main())
