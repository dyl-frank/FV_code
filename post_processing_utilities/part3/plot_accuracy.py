"""Plot per-test L2 error comparisons from saved TS1 convergence tables."""
import argparse
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from accuracy import CASES, SUITES, TESTS

METHODS = [('unlim_MUSCL', 'Unlimited MUSCL', '#0072B2', 'o'),
           ('minmod', 'Minmod', '#D55E00', 's'),
           ('superbee', 'Superbee', '#009E73', '^')]
VARIABLES = {'q': '$q$', 'rho': r'$\rho$', 'rho_v1': r'$\rho v_1$',
             'rho_v2': r'$\rho v_2$', 'rhoE': r'$\rho E$'}


def read_table(path):
    """Read h and L2 errors at the precision stored in format_table's TXT file."""
    text = path.read_text()
    match = re.search(r'\(t = ([^)]+)\)', text.splitlines()[0])
    if match is None:
        raise ValueError(f'Missing final time in {path}')
    data = {}
    variable = None
    for line in text.splitlines():
        if line.startswith('variable '):
            variable = line.split(maxsplit=1)[1]
            data[variable] = []
        elif re.match(r'^\s*\d+\s+\d+\s+', line):
            fields = line.split()
            if variable is None or len(fields) not in (6, 9):
                raise ValueError(f'Unexpected table row in {path}: {line}')
            l2_index = 4 if len(fields) == 6 else 5
            data[variable].append((float(fields[2]), float(fields[l2_index])))
    if not data or any(len(rows) < 2 for rows in data.values()):
        raise ValueError(f'Incomplete convergence table: {path}')
    return float(match[1]), {var: np.asarray(rows) for var, rows in data.items()}


def plot_case(case, *, figure=None, axis=None):
    folder = TESTS / f'P3.{CASES[case][0]}' / 'convergence'
    studies = {method: read_table(folder / f'{case}_{method}_convergence.txt')
               for method, *_ in METHODS}
    time, first = next(iter(studies.values()))
    variables = list(first)
    for method, (other_time, data) in studies.items():
        if other_time != time or list(data) != variables:
            raise ValueError(f'{case}: inconsistent times or variables for {method}')
    if case in ('T10', 'T14', 'T16'):
        variables = ['rho']
    columns = min(2, len(variables))
    rows = (len(variables) + columns - 1) // columns
    fig = (plt.figure(figsize=(6.2 * columns, 6.2 * rows), layout='constrained')
           if figure is None else figure)
    axes = fig.subplots(rows, columns, squeeze=False) if axis is None else np.array([[axis]])
    for ax, variable in zip(axes.flat, variables):
        anchor = None
        failed_methods = []
        for method, label, color, marker in METHODS:
            h, error = studies[method][1][variable].T
            valid = np.isfinite(h) & (h > 0) & np.isfinite(error) & (error > 0)
            # Preserve missing levels as gaps, rather than connecting across failures.
            ax.loglog(h, np.where(valid, error, np.nan), color=color, marker=marker,
                      linewidth=2.0 if figure is None else 1.1,
                      markersize=4.5 if figure is None else 2.8,
                      label=label)
            if not valid.any():
                failed_methods.append(label)
            if anchor is None and valid.any():
                coarse = np.argmax(h[valid])
                anchor = h[valid][coarse], error[valid][coarse]
        if anchor is not None:
            all_h = np.concatenate([data[variable][:, 0] for _, data in studies.values()])
            h_ref = np.array([all_h.min(), all_h.max()])
            ax.loglog(h_ref, 0.5 * anchor[1] * (h_ref / anchor[0])**2, 'k--',
                      linewidth=1.8 if figure is None else 0.85, label='Ideal 2nd order')
        label = VARIABLES.get(variable, variable)
        ax.set(xlabel='Mesh spacing $h$', ylabel=r'$L_2$ error',
               title=f'{case}: {label}, $t={time:g}$' if figure is None else None)
        ax.grid(True, which='both', alpha=0.25)
        ax.set_box_aspect(1)
        if failed_methods and figure is None:
            ax.text(0.03, 0.97, ', '.join(failed_methods) + ' failed',
                    transform=ax.transAxes, va='top', fontsize=8,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.8})
    for ax in list(axes.flat)[len(variables):]:
        ax.set_visible(False)
    if figure is not None:
        return
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False)
    stem = folder / f'{case}_l2_comparison'
    for extension in ('pdf', 'png'):
        fig.savefig(stem.with_suffix(f'.{extension}'), dpi=300)
    plt.close(fig)
    print(f'L2 comparison: {stem}.pdf')



def plot_overview(linewidth_inches=6.5):
    """Compact publication layout at 0.9 LaTeX linewidth."""
    ordered = sorted(CASES, key=lambda case: int(case[1:]))
    style = {'font.size': 8.5, 'axes.titlesize': 9.5,
             'axes.labelsize': 8.5, 'xtick.labelsize': 7,
             'ytick.labelsize': 7, 'legend.fontsize': 8,
             'axes.linewidth': 0.65, 'grid.linewidth': 0.4,
             'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
             'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
             'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 4, figsize=(0.9 * linewidth_inches, 3.15),
                                 layout='constrained')
        fig.get_layout_engine().set(w_pad=0.025, h_pad=0.025, wspace=0.04, hspace=0.04)
        for case, ax in zip(ordered, axes.flat):
            plot_case(case, figure=fig, axis=ax)
            ax.set(title=case, xlabel='$h$', ylabel=r'$L_2$ error')
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 3), numticks=6))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(False, which='both')
            ax.grid(True, which='major', color='0.82', linewidth=0.4)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        failed_unlimited = TESTS / 'P3.14/convergence/T14_unlim_MUSCL_convergence.txt'
        if 'FAILED:' in failed_unlimited.read_text():
            labels[0] = 'Unlimited MUSCL (T14 failed)'
        fig.legend(handles, labels, loc='outside lower center', ncol=4,
                   fontsize=8, frameon=False, columnspacing=0.9,
                   handlelength=1.8, handletextpad=0.4)
        stem = TESTS / 'TS1_l2_convergence'
        for extension in ('pdf', 'png'):
            fig.savefig(stem.with_suffix(f'.{extension}'), dpi=600)
        plt.close(fig)
    print(f'TS1 overview: {stem}.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='Optional TS1 case names')
    parser.add_argument('--suite', choices=SUITES, default='all')
    parser.add_argument('--overview', action='store_true',
                        help='Combine all eight tests in a 4-column by 2-row figure')
    parser.add_argument('--linewidth-inches', type=float, default=6.5,
                        help='LaTeX linewidth in inches for the overview (default: 6.5)')
    args = parser.parse_args()
    if args.linewidth_inches <= 0:
        parser.error('--linewidth-inches must be positive')
    if args.overview:
        if args.cases or args.suite != 'all':
            parser.error('--overview includes all eight TS1 tests; omit cases and --suite')
        plot_overview(args.linewidth_inches)
        return
    if set(args.cases) - CASES.keys():
        parser.error('TS1 cases are ' + ', '.join(CASES))
    for case in dict.fromkeys(args.cases or SUITES[args.suite]):
        plot_case(case)


if __name__ == '__main__':
    main()
