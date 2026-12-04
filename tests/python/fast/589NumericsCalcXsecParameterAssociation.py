#!/usr/bin/env python3
"""CalcXsec matches post-fit covariance axes to original parameters by full title."""
from importlib import import_module
from pathlib import Path
import shutil
import sys

import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'helpers'))
from CalcXsec import calculate, check_moments, executable, read_output, run, write_config, write_covariance, write_events

configurations = import_module('585NumericsCalcXsec').configurations
covariance_dir = 'FitterEngine/postFit/Hesse/hessian'
covariance_name = 'postfitCovarianceOriginal_TH2D'


def reverse_covariance_columns(source):
    path = Path('fitReversedColumns.root').resolve()
    shutil.copyfile(source, path)
    macro = Path('reverseCovarianceColumns.C').resolve()
    macro.write_text(f'''#include <TFile.h>
#include <TH2D.h>
void reverseCovarianceColumns() {{
  TFile file("{path}", "UPDATE");
  auto* directory = file.GetDirectory("{covariance_dir}");
  auto* original = directory->Get<TH2D>("{covariance_name}");
  TH2D reordered(*original);
  reordered.SetDirectory(nullptr);
  const int count = original->GetNbinsY();
  for (int column = 1; column <= count; ++column) {{
    const int sourceColumn = count + 1 - column;
    reordered.GetYaxis()->SetBinLabel(column, original->GetYaxis()->GetBinLabel(sourceColumn));
    for (int row = 1; row <= original->GetNbinsX(); ++row) {{
      reordered.SetBinContent(row, column, original->GetBinContent(row, sourceColumn));
    }}
  }}
  directory->WriteObject(&reordered, "{covariance_name}", "Overwrite");
}}
''')
    run(['root', '-l', '-b', '-q', str(macro)], 'reverseCovarianceColumns')
    return path


def main():
    fitter, xsec = configurations(write_events(), write_covariance())
    fitter.update(fit=True, scanParameters=False, generateOneSigmaPlots=False)
    engine = fitter['fitterEngineConfig']
    engine['generateSamplePlots'] = False
    engine['minimizerConfig'] = {'minimizer': 'Minuit2', 'algorithm': 'Migrad', 'errors': 'Hesse'}
    likelihood = engine['likelihoodInterfaceConfig']
    prop = likelihood['propagatorConfig']
    prop['sampleSetConfig']['sampleList'][0]['binning'] = {
        'binningDefinition': [{'name': 'x', 'edges': [0, 2, 6]}],
    }
    parameter_sets = prop['parametersManagerConfig']['parameterSetList']
    eigen = parameter_sets[0]
    eigen.update(name='eigen', enableEigenDecomp=True)
    del eigen['parameterDefinitions'][0]['name']
    parameter_sets.insert(0, {'name': 'plain', 'isEnabled': True, 'nominalStepSize': 0.01,
        'parameterDefinitions': [
            {'parameterIndex': 0, 'stdDev': 0.08, 'priorValue': 1.,
             'dialSetDefinitions': [{'dialType': 'Normalization', 'applyCondition': 'x < 2'}]},
            {'name': 'fixed', 'parameterIndex': 1, 'isFixed': True, 'stdDev': 0.05, 'priorValue': 1.25,
             'dialSetDefinitions': [{'dialType': 'Normalization', 'applyCondition': 'x >= 2'}]},
            {'name': 'disabled', 'parameterIndex': 2, 'isEnabled': False, 'stdDev': 0.2, 'priorValue': 1.5},
        ],
    })

    fitter_config = write_config('fitter', fitter)
    fit_output = Path('fit.root').resolve()
    run([executable('gundamFitter'), '-c', str(fitter_config), '-o', str(fit_output),
         '-a', '-s', '12345', '-t', '1', '--light-mode'], 'fit')

    with uproot.open(fit_output) as output:
        histogram = output[f'{covariance_dir}/{covariance_name}']
        labels = ['plain/#0', 'eigen/#0', 'eigen/#1_high']
        assert histogram.axis(0).labels() == labels
        assert histogram.axis(1).labels() == labels
        posterior = histogram.values()
        assert posterior[1, 2] != 0, 'Expected covariance between original eigen-set parameters'

    n_toys = 512
    toys, nominal, _ = read_output(calculate('postfit', fit_output, xsec, n=n_toys), n_toys)
    assert toys.shape[1] == 10  # Six sample bins and four enabled original parameters.
    plain, fixed, eigen_low, eigen_high = toys[:, 6:].T
    np.testing.assert_array_equal(fixed, np.full(n_toys, 1.25))
    np.testing.assert_allclose(toys[:, 0], 2 * plain * eigen_low)
    np.testing.assert_allclose(toys[:, 1], 2 * fixed * eigen_high)
    columns = [6, 8, 9]
    check_moments(toys[:, columns], nominal[columns], posterior, 'original parameter basis')

    reversed_fit = reverse_covariance_columns(fit_output)
    reordered, _, _ = read_output(calculate('reversedColumns', reversed_fit, xsec, n=n_toys), n_toys)
    np.testing.assert_array_equal(reordered, toys)
    print('PASS CalcXsec matches unnamed, fixed, disabled and eigen-decomposed parameters')


if __name__ == '__main__':
    main()
