"""Run second-order refinement studies for smooth or non-smooth Part 3 TS1 cases."""
import argparse
import csv
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'post_processing_utilities'))
from convergence import NORMS, convergence_study

TESTS = ROOT / 'tests' / 'Part_3' / 'TS1'
CASES = {'T1': ('1', 'minmod'), 'T3': ('3', 'minmod'),
         'T4': ('4', 'minmod'), 'T16': ('16', 'unlim_MUSCL'),
         'T2': ('2', 'minmod'), 'T8': ('8', 'minmod'),
         'T10': ('10', 'minmod'), 'T14': ('14', 'minmod')}
SUITES = {'smooth': ['T1', 'T3', 'T4', 'T16'],
          'nonsmooth': ['T2', 'T8', 'T10', 'T14'], 'all': list(CASES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='Optional case names; otherwise run the selected suite')
    parser.add_argument('--slope-method', choices=['simulation', 'minmod', 'superbee', 'unlim_MUSCL', 'both', 'all'],
                        default='simulation', help='simulation: case defaults; both: minmod/unlimited; all: minmod/Superbee/unlimited')
    parser.add_argument('--suite', choices=SUITES, default='smooth',
                        help='Default: smooth; explicit case names override this selection')
    parser.add_argument('--levels', type=int, nargs='+', help='Override refinement levels for every selected case')
    parser.add_argument('--no-plots', action='store_true', help='Write tables only')
    args = parser.parse_args()
    if set(args.cases) - CASES.keys():
        parser.error('TS1 cases are ' + ', '.join(CASES))
    if args.levels is not None and (len(args.levels) < 4 or min(args.levels) < 2
                                   or sorted(set(args.levels)) != args.levels):
        parser.error('--levels requires at least four strictly increasing integers >= 2')

    summary = []
    selected = list(dict.fromkeys(args.cases or SUITES[args.suite]))
    for case in selected:
        number, default_slope = CASES[case]
        folder = TESTS / f'P3.{number}'
        spec = importlib.util.spec_from_file_location(f'accuracy_{case}', folder / f'P3.{number}Converg.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if args.slope_method == 'all':
            slopes = ['minmod', 'superbee', 'unlim_MUSCL']
        elif args.slope_method == 'both':
            slopes = ['minmod', 'unlim_MUSCL']
        else:
            slopes = [default_slope if args.slope_method == 'simulation' else args.slope_method]
        # Fixed dt / min(dx) on all levels (project Remark 13).
        rate = {'T1': 0.4, 'T3': 0.4 / 1.5, 'T4': 0.4 / (2**0.5),
                'T16': getattr(mod, 'DT_OVER_H', None), 'T2': 0.4, 'T8': 0.4,
                'T10': 0.4 / getattr(mod, 'MAX_SPEED', 1.0),
                'T14': 0.4 / getattr(mod, 'MAX_SPEED', 1.0)}[case]
        for slope in slopes:
            if case not in ('T4', 'T16'):
                build = mod.make_build(2, slope_method=slope)
            else:
                def build(n, slope=slope):
                    return mod.build(n, slope_method=slope)
            name = f'{case}_{slope}'
            print(f'\n{name}: p=2, RK4, dt/min(dx)={rate:.8g}', flush=True)
            res = convergence_study(build, mod.exact, mod.END_TIME, args.levels or mod.LEVELS,
                                    name=name, out_dir=folder / 'convergence', dt_over_h=rate,
                                    expected_order=2 if case in SUITES['smooth'] else None,
                                    plot=not args.no_plots)
            for i, var in enumerate(res['var_names']):
                summary.append([case, slope, var, res['n'][-1], res['ncells'][-1],
                                *[res['order'][norm][-1, i] for norm in NORMS],
                                *[res['fit'][norm][i] for norm in NORMS],
                                'failed' if res['failed_levels'] else 'ok'])
        if args.slope_method == 'all' and not args.no_plots:
            from plot_accuracy import plot_case
            plot_case(case)
    out = Path(__file__).resolve().parent / 'tables'
    out.mkdir(exist_ok=True)
    # Keep existing smooth-summary filenames and preserve them for other suites.
    suite = ('smooth' if set(selected) <= set(SUITES['smooth']) else
             'nonsmooth' if set(selected) <= set(SUITES['nonsmooth']) else 'combined')
    prefix = '' if suite == 'smooth' else f'{suite}_'
    path = out / f'accuracy_{prefix}{args.slope_method}_summary.csv'
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'slope', 'variable', 'finest_n', 'finest_ncells',
                         'L1_finest_order', 'L2_finest_order', 'Linf_finest_order',
                         'L1_fit', 'L2_fit', 'Linf_fit', 'status'])
        writer.writerows(summary)
    print(f'\nSummary: {path}')


if __name__ == '__main__':
    main()
