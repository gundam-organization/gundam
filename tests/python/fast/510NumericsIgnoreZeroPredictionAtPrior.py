#!/usr/bin/env python3
#
# Needs: uproot, and the GUNDAM python interface on $PYTHONPATH.
#

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from importlib import import_module



def flush_python_outputs() -> None:
    sys.stdout.flush()
    sys.stderr.flush()

def write_input_root_file(root_path: Path) -> None:
    import uproot
    from array import array

    with uproot.recreate(root_path) as root_file:
        tree = root_file.mktree("tree_mc", {"X": "float64"})
        tree.extend({"X": array("d", [-0.5] * 10)})
        observed = root_file.mktree("tree_data", {"X": "float64"})
        observed.extend({"X": array("d", [-0.5] * 10 + [0.5])})


def build_config_text(root_path: Path, ignore_zero_bins: bool, observed: bool = False) -> str:
    bool_str = "true" if ignore_zero_bins else "false"
    data_config = f"""
        selectedDataEntry: observed
        data:
          - name: observed
            tree: tree_data
            filePathList:
              - "{root_path}"
""" if observed else ""
    return f"""
fitterEngineConfig:

  likelihoodInterfaceConfig:
    jointProbabilityConfig:
      type: PoissonLLH
      ignoreBinsWithZeroPredictionAtPrior: {bool_str}

    dataSetList:
      - name: "TestSample"
        isEnabled: true
        model:
          tree: tree_mc
          filePathList:
            - "{root_path}"
{data_config}
    propagatorConfig:
      sampleSetConfig:
        sampleList:
          - name: X
            isEnabled: true
            binning: {{ binningDefinition: [{{ name: "X", edges: [-1, 0, 1] }}]  }}
            dataSets: [ "TestSample" ]
"""

def evaluate_config(config_text: str, work_dir: Path, label: str, observed: bool = False) -> float:
    import GUNDAM

    flush_python_outputs()

    GUNDAM.setRuntimeWorkingDirectory(str(work_dir))
    GUNDAM.setLightOutputMode(True)
    GUNDAM.setNumberOfThreads(1)

    config_builder = GUNDAM.ConfigUtils.ConfigBuilder()
    config_builder.setConfigFromYamlString(config_text)
    config_reader = GUNDAM.ConfigUtils.ConfigReader(config_builder.getConfig())
    config_reader.defineField(GUNDAM.ConfigUtils.ConfigReader.FieldDefinition("fitterEngineConfig"))
    fitter_engine_config = config_reader.fetchValueConfigReader("fitterEngineConfig")

    engine = GUNDAM.FitterEngine()
    engine.setConfig(fitter_engine_config)
    engine.configure()
    likelihood_interface = engine.getLikelihoodInterface()
    if observed:
        likelihood_interface.setDataType(GUNDAM.LikelihoodInterface.DataType.RealData)
    likelihood_interface.initialize()
    GUNDAM.flushOutput()

    likelihood_interface.propagateAndEvalLikelihood()

    likelihood = likelihood_interface.getLastLikelihood()

    sample = likelihood_interface.getModelPropagator().getSampleSet().getSampleList()[0]
    bin_content_list = sample.getHistogram().getBinContentList()
    bin_context_list = sample.getHistogram().getBinContextList()


    if len(bin_content_list) != 2:
        raise RuntimeError(f"Expected 2 bins, got {len(bin_content_list)}")
    if len(bin_context_list) != 2:
        raise RuntimeError(f"Expected 2 bin contexts, got {len(bin_context_list)}")
    if bin_content_list[0].sumWeights <= 0.0:
        raise RuntimeError("First bin should be populated.")
    if bin_content_list[1].sumWeights != 0.0:
        raise RuntimeError(f"Second bin should be empty, got {bin_content_list[1].sumWeights}")

    data = likelihood_interface.getDataPropagator().getSampleSet().getSampleList()[0]
    data_content = data.getHistogram().getBinContentList()
    expected = 1. if observed else 0.
    if data_content[1].sumWeights != expected:
        raise RuntimeError(f"Second data bin should contain {expected}, got {data_content[1].sumWeights}")

    print(f"Bin contents ({label}):")
    for bin_context, bin_content in zip(bin_context_list, bin_content_list):
        print(f"  {bin_context.bin.getSummary(False)} -> sumWeights={bin_content.sumWeights}")

    return likelihood


def main() -> int:
    script_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent

    work_dir = Path.cwd()
    root_path = work_dir / "510NumericsIgnoreZeroPredictionAtPrior.root"

    write_input_root_file(root_path)
    llh_asimov = evaluate_config(build_config_text(root_path, False), work_dir, "Asimov")
    if llh_asimov != 0.:
        raise RuntimeError(f"Expected zero Poisson LLH for the Asimov sample, got {llh_asimov}")

    config_false_text = build_config_text(root_path, False, observed=True)
    config_true_text = build_config_text(root_path, True, observed=True)
    llh_without_ignore = evaluate_config(config_false_text, work_dir, "ignore=false", observed=True)
    llh_with_ignore = evaluate_config(config_true_text, work_dir, "ignore=true", observed=True)

    if not math.isinf(llh_without_ignore):
        print(f"FAIL: expected infinite LLH without ignore flag, got {llh_without_ignore}")
        return 1

    if llh_with_ignore != 0.:
        print(f"FAIL: expected zero LLH with ignore flag, got {llh_with_ignore}")
        return 1

    print(f"LLH without ignore flag: {llh_without_ignore}")
    print(f"LLH with ignore flag: {llh_with_ignore}")
    print("SUCCESS: ignoreBinsWithZeroPredictionAtPrior keeps the Poisson LLH finite.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
