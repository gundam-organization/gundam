#!/usr/bin/env python3
"""Check warnings and the HESSE guard at parameter limits."""
import json
from pathlib import Path
import subprocess
import sys


def fit(path, enable_hesse):
    import GUNDAM

    GUNDAM.setNumberOfThreads(1)
    GUNDAM.setLightOutputMode(True)
    config = {
        'likelihoodInterfaceConfig': {
            'jointProbabilityConfig': {'type': 'PoissonLLH'},
            'datasetList': [{'name': 'input',
                'model': {'tree': 'model', 'filePathList': [str(path)]},
                'selectedDataEntry': 'observed',
                'data': [{'name': 'observed', 'tree': 'data', 'filePathList': [str(path)]}]}],
            'propagatorConfig': {
                'sampleSetConfig': {'sampleList': [{'name': 'sample', 'binning': {
                    'binningDefinition': [{'name': 'X', 'edges': [0, 1]}]}}]},
                'parametersManagerConfig': {'parameterSetList': [{
                    'name': 'normalization', 'isEnabled': True, 'nominalStepSize': .1,
                    'parameterDefinitions': [{
                        'name': 'scale', 'priorValue': 2., 'priorType': 'Flat',
                        'parameterLimits': [1., 2.],
                        'dialSetDefinitions': [{'dialType': 'Normalization'}]}]}]}}},
        'minimizerConfig': {'enablePostFitErrorFit': enable_hesse, 'errors': 'Hesse', 'print_level': 0},
        'enablePca': False, 'scaleParStepWithChi2Response': False,
        'generateSamplePlots': False, 'generateOneSigmaPlots': False,
    }
    engine = GUNDAM.FitterEngine()
    engine.configure(GUNDAM.ConfigUtils.ConfigReader(GUNDAM.JsonType(json.dumps(config))))
    engine.getLikelihoodInterface().setDataType(GUNDAM.LikelihoodInterface.DataType.RealData)
    engine.initialize()
    engine.fit()


def main():
    import numpy as np
    import uproot

    path = Path.cwd() / '555NumericsParameterLimits.root'
    with uproot.recreate(path) as output:
        for name, count in (('model', 100), ('data', 50)):
            output.mktree(name, {'X': 'float64'}).extend({'X': np.full(count, .5)})

    for mode in ('minimize', 'hesse'):
        run = subprocess.run([sys.executable, __file__, mode, str(path)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding='utf-8', errors='replace')
        assert 'Pre-fit parameter ' in run.stdout, run.stdout
        assert 'Post-fit parameters at their limits:' in run.stdout, run.stdout
        if mode == 'minimize':
            assert run.returncode == 0, run.stdout
        else:
            assert run.returncode != 0, run.stdout
            assert 'Cannot run HESSE with post-fit parameters at their limits:' in run.stdout, run.stdout
            assert 'Hesse ended after' not in run.stdout, run.stdout


if __name__ == '__main__':
    if len(sys.argv) > 1:
        fit(Path(sys.argv[2]), sys.argv[1] == 'hesse')
    else:
        main()
