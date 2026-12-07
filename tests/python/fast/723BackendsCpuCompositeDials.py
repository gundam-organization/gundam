#!/usr/bin/env python3
"""CPU composite programs preserve the standard engine's event weights exactly."""
import copy
import json
import math
import os
import struct
import sys
from importlib import import_module
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'helpers'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from StrictZip import strict_zip

helpers = import_module('470DialsComposite')


def compare(path, dial, exact=True, backendType='CPU', backendConfig=None):
    engines = []
    for backend in (False, True):
        config = helpers.make_config(path, copy.deepcopy(dial))
        config['likelihoodInterfaceConfig']['backendManagerConfig'] = {'isEnabled': backend, 'useBackend': backendType,
            'options': [{'name': backendType, **(backendConfig or {})}]}
        engine = helpers.build(config)
        if backend and backendType == 'MPS':
            assert json.loads(engine.getBackendsManager().getDiagnosticMps())['path'] == 'eventPropagation'
        engines.append(engine)
    for p, q in [(.5, .25), (.5, .25), (-.5, .25), (-.5, .75), (1.2, -.25), (4., 2.), (.5, .25)]:
        states = []
        for engine in engines:
            likelihood = engine.getLikelihoodInterface()
            model = likelihood.getModelPropagator()
            parameters = model.getParametersManager().getParameterSetsList()[0].getParameterList()
            parameters[0].setParameterValue(p)
            parameters[1].setParameterValue(q)
            engine.evaluateLikelihood()
            sample = model.getSampleSet().getSampleList()[0]
            states.append([(event.getEventWeight(), event.getIndices().bin,
                            event.getVariables().fetchVariable('X').getVarAsDouble() if 'applyToVariable' in dial else 0.)
                           for event in sample.getEventList()])
        for reference, actual in zip(*states):
            if exact:
                assert all(struct.pack('d', a) == struct.pack('d', b) for a, b in zip(reference, actual)), (p, q, reference, actual)
            else:
                assert reference[1] == actual[1], (reference, actual)
                assert all(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12)
                           for a, b in zip(reference, actual)), (p, q, reference, actual)


def compare_gradient(path, dial, backend_type=None):
    if backend_type is None:
        compare_gradient(path, dial, "CPU")
        if os.environ.get("GUNDAM_TEST_MPS") == "1":
            compare_gradient(path, dial, "MPS")
        if os.environ.get("GUNDAM_TEST_CUDA") == "1":
            compare_gradient(path, dial, "CUDA")
        return
    config = helpers.make_config(path, dial)
    config['minimizerConfig'] = {'useNormalizedFitSpace': False, 'useAnalyticGradient': True}
    config['likelihoodInterfaceConfig']['jointProbabilityConfig'] = {'type': 'BarlowBeestonLiteGaussian'}
    config['likelihoodInterfaceConfig']['backendManagerConfig'] = {'isEnabled': True, 'useBackend': backend_type}
    engine = helpers.build(config)
    minimizer = engine.getMinimizer()
    parameters = list(minimizer.getMinimizerFitParameterList())
    for point in ([.37, .21], [.37, .21], [-.43, .61], [4.13, -.27]):
        point = point + [p.getParameterValue() for p in parameters[len(point):]]
        analytic = minimizer.evalFitGradientAt(point)
        for i, actual in enumerate(analytic):
            up, down = list(point), list(point)
            up[i] += 1e-5; down[i] -= 1e-5
            numeric = (minimizer.evalFit(up)-minimizer.evalFit(down))/2e-5
            assert math.isclose(actual, numeric, rel_tol=3e-5, abs_tol=3e-6), (point, actual, numeric)


def compare_multiple_outputs(path, traversal=None, backendType='CPU', backendConfig=None):
    p, q = {'parameterName': 'p'}, {'parameterName': 'q'}
    x = {'eventVariable': 'X'}
    momentum = {'dialResponse': 'momentum'}
    dial = dict(name='migration', dialType='Composite', options=dict(
        outputs=[
            dict(node='momentum', applyToVariable='X', variableResponseMode='Override'),
            dict(node='energy', applyToVariable='q3', variableResponseMode='Override'),
            dict(node='weight'),
        ],
        nodes=[
            helpers.formula('momentum', '[arg0]+[arg1]', p, x),
            helpers.formula('energy', '[arg0]+2.*[arg1]', momentum, x),
            helpers.formula('weight', '1.+[arg0]*[arg1]', momentum, q),
        ],
    ))
    engines = []
    for backend in (False, True):
        config = helpers.make_config(path, copy.deepcopy(dial))
        likelihood = config['likelihoodInterfaceConfig']
        likelihood['backendManagerConfig'] = {
            'isEnabled': backend, 'useBackend': backendType,
            'options': [{'name': backendType, **(backendConfig or {})}],
        }
        sample = likelihood['propagatorConfig']['sampleSetConfig']['sampleList'][0]
        sample['binningResponse'] = {'isEnabled': True, 'variables': [{'name': 'X', 'width': .4}]}
        config['minimizerConfig'] = {'useNormalizedFitSpace': False}
        engine = helpers.build(config)
        if backend and traversal is not None:
            engine.getBackendsManager().setDiagnosticCpuCacheTraversal(traversal)
        engines.append(engine)

    def event_state(engine):
        model = engine.getLikelihoodInterface().getModelPropagator()
        sample = model.getSampleSet().getSampleList()[0]
        return [(event.getEventWeight(), event.getIndices().bin,
                 event.getVariables().fetchVariable('X').getVarAsDouble(),
                 event.getVariables().fetchVariable('q3').getVarAsDouble())
                for event in sample.getEventList()]

    for point in ([.37, .21], [.37, .21], [-.43, .21], [-.43, .61], [.5, .25]):
        minimizers = [engine.getMinimizer() for engine in engines]
        for minimizer in minimizers:
            minimizer.evalFit(point)
        for engine in engines:
            engine.evaluateLikelihood()
        for reference, actual in strict_zip(*(event_state(engine) for engine in engines)):
            for expected, value in zip(reference, actual):
                helpers.close(value, expected)

    # This also exercises building the gradient model with gradient descriptors.
    minimizer = engines[1].getMinimizer()
    point = [.37, .21]
    for index, analytic in enumerate(minimizer.evalFitGradientAt(point)):
        up, down = list(point), list(point)
        up[index] += 1e-5
        down[index] -= 1e-5
        numeric = (minimizer.evalFit(up) - minimizer.evalFit(down)) / 2e-5
        assert math.isclose(analytic, numeric, rel_tol=3e-5, abs_tol=3e-6), (analytic, numeric)


def main():
    import GUNDAM
    if not hasattr(GUNDAM.FitterEngine, 'getBackendsManager'):
        print('SKIP: backend support was not compiled.')
        return
    GUNDAM.setLightOutputMode(True)
    path = Path.cwd() / '723BackendsCpuCompositeDials.root'
    helpers.write_input(path)
    p, q = {'parameterName': 'p'}, {'parameterName': 'q'}
    upstream = {'dialResponse': 'source'}
    binning = {'binningDefinition': [{'name': 'X', 'edges': [0, 1, 2, 3]}]}
    for threads in (1, 3):
        GUNDAM.setNumberOfThreads(threads)
        for traversal in ('Auto', 'Indexed'):
            compare_multiple_outputs(path, traversal)
        source = dict(name='source', dialType='Norm', dialInputList=[p],
                      useMirrorDial=True, mirrorLowEdge=-1., mirrorHighEdge=2.,
                      dialResponseLimits={'min': -.2, 'max': 1.8},
                      enableResponseSmoothing=True, dialResponseSmoothingWidth=.1)
        leaves = [dict(name='curve', dialType='Norm', dialInputList=[upstream])]
        for kind, branch in [('Graph', 'graph'), ('Spline', 'graph'), ('Spline', 'flat')]:
            leaves.append(dict(name='curve', dialType=kind, dialBranchData=branch, dialInputList=[upstream]))
        for mode in ('Bilinear', 'Bicubic'):
            leaves.append(dict(name='curve', dialType='Surface', options=mode, binning=binning,
                               dialsFilePath=str(path), dialsList='surfaces', dialInputList=[upstream, q]))
        for leaf in leaves:
            nested = helpers.composite([source, leaf], 'curve', dialResponseLimits=[0., 1.6])
            nested['name'] = 'nested'
            graph = helpers.composite([nested], 'nested', dialResponseLimits=[0., 1.4])
            compare(path, graph)
            graph.update(applyToVariable='X', variableResponseMode='Override')
            compare(path, graph)

        event = {'eventVariable': 'q3'}
        # Event-only composites have no root parameters, including when nested.
        event_only = helpers.composite([helpers.formula('event', '1+.001*[arg0]', event)], 'event')
        compare(path, event_only, exact=False)
        event_only['name'] = 'nested'
        compare(path, helpers.composite([event_only], 'nested'), exact=False)

        # Reproduce the parameter/event abscissa feeding a binned spline.
        effective = dict(name='effectiveEb', dialType='Formula', dialInputList=[
            {'name': 'q3', 'eventVariable': 'q3'},
            {'name': 'delta', 'parameterName': 'p'},
            {'name': 'alpha', 'parameterName': 'q'}],
            options={'formulaStr': '[delta]+[alpha]*(.056*[q3]-41.6)'},
            minDialResponse=-40., maxDialResponse=40.)
        curve = dict(name='curve', dialType='Spline', binning=binning,
                     dialsFilePath=str(path), dialsList='wideCurves',
                     dialInputList=[{'dialResponse': 'effectiveEb'}])
        compare(path, helpers.composite([effective, curve], 'curve'), exact=False)

        # Event values and upstream responses retain separate input order and mirrors.
        mixed = helpers.formula('sum', '2+sin([arg0])+.001*[arg1]+[arg2]^2',
                                {'dialResponse': 'source'}, event, q,
                                useMirrorDial=True, mirrorLowEdge=-1., mirrorHighEdge=2.,
                                dialResponseLimits=[1., 4.], enableResponseSmoothing=True,
                                dialResponseSmoothingWidth=.1)
        nested = helpers.composite([mixed, source], 'sum', dialResponseLimits=[0., 3.5])
        nested['name'] = 'nested'
        compare(path, helpers.composite([nested], 'nested'), exact=False)
        # Snapshot loaded X once even when the result overrides that observable.
        loaded = helpers.formula('loaded', '[arg0]+[arg1]', {'eventVariable': 'X'}, p)
        compare(path, helpers.composite([loaded], 'loaded', applyToVariable='X',
                                       variableResponseMode='Override'), exact=False)
        # Binning constants and formulas with parameter inputs only.
        binned = helpers.formula('binned', '[X]+sin([arg0])', p, binning=binning)
        compare(path, helpers.composite([binned], 'binned'), exact=False)
        for mode in ('Bilinear', 'Bicubic'):
            source = dict(name='source', dialType='Norm', dialInputList=[p],
                          useMirrorDial=True, mirrorLowEdge=-1., mirrorHighEdge=2.)
            surface = dict(name='surface', dialType='Surface', options=mode, binning=binning,
                           dialsFilePath=str(path), dialsList='surfaces', dialInputList=[upstream, q])
            formula = helpers.formula('output', '[arg0]^2+.1*[arg1]+.001*[arg2]',
                                      {'dialResponse': 'surface'}, upstream, event,
                                      dialResponseLimits=[0., 8.])
            nested = helpers.composite([source, surface, formula], 'output')
            nested['name'] = 'nested'
            compare_gradient(path, helpers.composite([nested], 'nested'))
        smooth_source = dict(name='source', dialType='Norm', dialInputList=[p],
                             dialResponseLimits=[.3, .7], enableResponseSmoothing=True,
                             dialResponseSmoothingWidth=.1)
        smooth_output = helpers.formula('output', '[arg0]^2+.01*[arg1]', upstream, q,
                                        dialResponseLimits=[.1, .5], enableResponseSmoothing=True,
                                        dialResponseSmoothingWidth=.05)
        smooth_nested = helpers.composite([smooth_source, smooth_output], 'output',
                                           dialResponseLimits=[.1, .4], enableResponseSmoothing=True,
                                           dialResponseSmoothingWidth=.05)
        smooth_nested['name'] = 'nested'
        compare_gradient(path, helpers.composite([smooth_nested], 'nested',
            dialResponseLimits=[.1, .4], enableResponseSmoothing=True, dialResponseSmoothingWidth=.03))
        standalone = helpers.formula('standalone',
            '1+.1*sin([arg0])+.02*[arg1]^2+.001*[arg2]+.01*floor([arg0])',
            q, p, event, useMirrorDial=True, mirrorLowEdge=-1., mirrorHighEdge=2.,
            dialResponseLimits=[.5, 3.])
        compare_gradient(path, standalone)
        compare_gradient(path, helpers.formula('binnedFormula', '1+.1*[X]+.02*[arg0]+.03*[arg1]', p, q, binning=binning))
    print('SUCCESS: CPU composite weights and observables match, including event formulas.')


if __name__ == '__main__':
    main()
