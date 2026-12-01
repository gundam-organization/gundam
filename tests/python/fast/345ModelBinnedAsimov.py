#!/usr/bin/env python3
"""Compare event-backed and binned Asimov data during model propagation."""
import json
from pathlib import Path


def build(path, binned):
    import GUNDAM

    sample = {
        'name': 'sample', 'useDynamicBinning': True,
        'binning': {'binningDefinition': [{'name': 'X', 'edges': [0, 1, 2]}]},
        'binningResponse': {'isEnabled': True, 'variables': [{'name': 'X', 'width': .4}]},
    }
    config = {
        'generateSamplePlots': False, 'generateOneSigmaPlots': False,
        'likelihoodInterfaceConfig': {
            'useBinnedAsimov': binned,
            'jointProbabilityConfig': {'type': 'PoissonLLH'},
            'datasetList': [{'name': 'input', 'model': {
                'tree': 'events', 'filePathList': [str(path)],
                'nominalWeightFormula': 'weight'}}],
            'propagatorConfig': {
                'sampleSetConfig': {'sampleList': [sample]},
                'parametersManagerConfig': {'parameterSetList': [{
                    'name': 'normalization', 'isEnabled': True, 'nominalStepSize': .1,
                    'parameterDefinitions': [{'name': 'scale', 'priorValue': 1., 'priorType': 'Flat',
                                              'dialSetDefinitions': [{'dialType': 'Normalization'}]}]}]}}}}
    engine = GUNDAM.FitterEngine()
    engine.configure(GUNDAM.ConfigUtils.ConfigReader(GUNDAM.JsonType(json.dumps(config))))
    engine.initialize()
    return engine


def histogram(sample):
    hist = sample.getHistogram()
    bins = list(hist.getBinContentList()) + [hist.getOutsideBinContent()]
    return [(b.sumWeights, b.sqrtSumSqWeights) for b in bins]


def main():
    import GUNDAM
    import numpy as np
    import uproot

    GUNDAM.setNumberOfThreads(2)
    GUNDAM.setLightOutputMode(True)
    path = Path.cwd() / '345ModelBinnedAsimov.root'
    with uproot.recreate(path) as output:
        tree = output.mktree('events', {'X': 'float64', 'weight': 'float64'})
        tree.extend({'X': np.array([-.1, .2, .95, 1.7, 2.15]),
                     'weight': np.array([1., 2., 3., 4., 5.])})

    event_engine, binned_engine = [build(path, binned) for binned in (False, True)]
    likelihoods = [engine.getLikelihoodInterface() for engine in (event_engine, binned_engine)]
    samples = [llh.getDataPropagator().getSampleSet().getSampleList()[0] for llh in likelihoods]
    event_data, binned_data = samples
    nominal = histogram(event_data)
    assert nominal[-1][0] > 0
    assert len(event_data.getEventList()) == 5
    assert len(binned_data.getEventList()) == 0
    assert binned_data.getNbBinnedEvents() == event_data.getNbBinnedEvents()
    assert binned_data.getSumWeights() == event_data.getSumWeights()

    for scale in (.65, 1.45, 1.):
        for likelihood in likelihoods:
            model = likelihood.getModelPropagator()
            parameter = model.getParametersManager().getParameterSetsList()[0].getParameterList()[0]
            parameter.setParameterValue(scale)
            likelihood.propagateAndEvalLikelihood()
        binned_data.getHistogram().refillHistogram()
        assert histogram(binned_data) == histogram(event_data) == nominal
        assert likelihoods[0].getLastStatLikelihood() == likelihoods[1].getLastStatLikelihood()


if __name__ == '__main__':
    main()
