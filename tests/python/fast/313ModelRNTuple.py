#!/usr/bin/env python3
"""Check that the same YAML gives identical weighted bins for both formats."""

from importlib import import_module
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True


def main():
    import GUNDAM
    import awkward as ak
    import numpy as np
    import uproot

    if shutil.which("root-config"):
        version = subprocess.check_output(["root-config", "--version"], text=True)
        if tuple(map(int, re.findall(r"\d+", version)[:2])) < (6, 36):
            print("Skipping RNTuple input on ROOT < 6.36")
            return
    if not hasattr(uproot.WritableDirectory, "mkrntuple"):
        print("Skipping RNTuple input because uproot lacks mkrntuple")
        return

    GUNDAM.setRuntimeWorkingDirectory(str(Path.cwd()))
    GUNDAM.setLightOutputMode(True)
    GUNDAM.setNumberOfThreads(2)
    check_histogram = import_module("310ModelFriendTrees").check_histogram
    config = """
fitterEngineConfig:
  likelihoodInterfaceConfig:
    jointProbabilityConfig:
      type: PoissonLLH
    dataSetList:
      - name: input
        model:
          tree: events
          filePathList:
            - "313-first.root"
            - "313-second.root:other"
          selectionCutFormula: "keep == 1"
          nominalWeightFormula: "weight * 2"
          variableDict:
            - name: X
              expr: "energy * 0.5"
  propagatorConfig:
    sampleSetConfig:
      sampleList:
        - name: X
          binning: { binningDefinition: [{ name: X, edges: [0, 1, 2] }] }
          dataSets: [input]
"""
    for formats in [("tree", "tree"), ("ntuple", "ntuple"), ("tree", "ntuple")]:
        for index, (suffix, name) in enumerate([("first", "events"), ("second", "other")]):
            data = {
                "keep": np.array([1, 0, 1], dtype=np.int32),
                "energy": np.array([0.5, 1.5, 2.5], dtype=np.float32),
                "weight": np.array([1.0 + index, 100.0, 3.0 + index]),
            }
            with uproot.recreate(f"313-{suffix}.root") as output:
                if formats[index] == "tree":
                    types = {key: value.dtype for key, value in data.items()}
                    output.mktree(name, types).extend(data)
                else:
                    data["offset"] = ak.Array([[1.0], [0.0], [-1.0]])
                    output.mkrntuple(name, data)
        check_histogram(config, [6.0, 14.0])


if __name__ == "__main__":
    main()
