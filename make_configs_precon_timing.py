# Makes the config files for the preconditioner timing test run by run_10x-precon.sh.
# Written by Claude 10-12-2026.
#
# For each of the 20 AdHImEx timing configs of run_20x-fourthversion.sh (swift nondivergent flow,
# sine_swift tracer, 153x153 lowerleftGP grid, periodic BCs), config/config_swiftnondiv_sine-timing-llnt<nt>dt<dt>.yml,
# it writes five copies, one per preconditioner setup:
#     config/config_swiftnondiv_sine-timing-llnt<nt>dt<dt>-precon_<tag>.yml
# with <tag> = none, jacobi, upwindlu, upwindsgs or upwindsgsnumpy (upwindsgsnumpy: the same symmetric Gauss-Seidel as upwindsgs, 
# with NumPy instead of numba). Only the solver, the solver settings below and the outputdir
# (which gets the same '-precon_<tag>' ending, so that get_values_timing.py --precon can tell the runs apart) differ
# from the base config. The base configs themselves are not changed.
#
# Run from the repository folder:  py make_configs_precon_timing.py
# Running it again overwrites the generated files (e.g. after changing a setting below).

import os
from src.config import Config

CONFIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config')
BASENAME = 'config_swiftnondiv_sine-timing-llnt{}'

# nt and dt as in the names of the configs of run_20x-fourthversion.sh
CASES = ['50dt2_0', '80dt1_25', '100dt1_0', '125dt0_8', '160dt0_625', '200dt0_5', '250dt0_4', '320dt0_3125',
         '400dt0_25', '500dt0_2', '625dt0_16', '800dt0_125', '1000dt0_1', '1250dt0_08', '1600dt0_0625',
         '2000dt0_05', '2500dt0_04', '3200dt0_03125', '4000dt0_025', '5000dt0_02']

# tag in the file and output directory names: (config.preconditioner, config.solver)
# 'none' uses gmresm, as the earlier timing runs did; the others need a solver that takes a preconditioner:
# gmresm_precon (right preconditioning).
SETUPS = {
    'none':      ('none',       'gmresm'),
    'jacobi':    ('jacobi',     'gmresm_precon'),
    'upwindlu':  ('upwind_lu',  'gmresm_precon'),
    'upwindsgs': ('upwind_sgs', 'gmresm_precon'),
    'upwindsgsnumpy': ('upwind_sgs_numpy', 'gmresm_precon'),
}
TOLERANCE = '1.0e-6' # tolerance_solver_scheme: the default in src/config.py, which the base configs use, written out so that the config saved with each run shows it (1.0e-6, not 1e-6: YAML reads 1e-6 as a string)
SGS_ITERATIONS = 1   # sgs_iterations for upwind_sgs and upwind_sgs_numpy (the default in src/config.py)


def make_config(case, tag):
    """Write the config for one nt/dt case and one setup, and return its name (without .yml)."""
    precon, solver = SETUPS[tag]
    basename = BASENAME.format(case)
    with open(os.path.join(CONFIGDIR, basename + '.yml')) as f:
        lines = f.read().splitlines()

    # The keys that are set here must appear exactly once (solver, outputdir) or not at all in the base config,
    # so that a later change of the base configs cannot silently give configs that do not test what they say.
    def count(key):
        return sum(1 for line in lines if line.split('#')[0].strip().startswith(key + ':'))
    assert count('solver') == 1 and count('outputdir') == 1, f'{basename}: expected one solver and one outputdir line'
    for key in ['preconditioner', 'sgs_iterations', 'tolerance_solver_scheme']:
        assert count(key) == 0, f'{basename}: {key} is already set in the base config'

    newlines = [f'# Made by make_configs_precon_timing.py from {basename}.yml (Claude 10-12-2026): only the solver settings and outputdir differ', '']
    for line in lines:
        key = line.split('#')[0].strip().split(':')[0]
        if key == 'solver':
            newlines.append(f'solver: {solver}')
            newlines.append(f'tolerance_solver_scheme: {TOLERANCE}')
            newlines.append(f"preconditioner: '{precon}'")
            if precon in ['upwind_sgs', 'upwind_sgs_numpy']:
                newlines.append(f'sgs_iterations: {SGS_ITERATIONS}')
        elif key == 'outputdir':
            outputdir = line.split(':', 1)[1].split('#')[0].strip()
            newlines.append(f'outputdir: {outputdir}-precon_{tag}')
        else:
            newlines.append(line)

    name = f'{basename}-precon_{tag}'
    with open(os.path.join(CONFIGDIR, name + '.yml'), 'w') as f:
        f.write('\n'.join(newlines) + '\n')
    return name


def check_config(name, case, tag):
    """Read the written config back as the model does and check the settings."""
    precon, solver = SETUPS[tag]
    base = Config.from_file(os.path.join(CONFIGDIR, BASENAME.format(case) + '.yml'))
    config = Config.from_file(os.path.join(CONFIGDIR, name + '.yml'))
    assert config.preconditioner == precon and config.solver == solver, name
    assert config.tolerance_solver_scheme == float(TOLERANCE), name
    assert config.sgs_iterations == SGS_ITERATIONS, name
    assert config.outputdir == base.outputdir + f'-precon_{tag}', name
    # everything else as in the base config
    for field in ['scheme', 'nx', 'ny', 'xmin', 'xmax', 'ymin', 'ymax', 'grid_x', 'grid_y', 'BC_x', 'BC_y', 'dt', 'nt',
                  'starttime', 'velocity_setting', 'initial_tracer', 'T', 'u0', 'nondivergent', 'FCT', 'FCT_2pass',
                  'thirdordermatrix', 'firstordermatrix', 'theta_anisotropic', 'adjust_theta', 'timing', 'print_error']:
        assert getattr(config, field) == getattr(base, field), f'{name}: {field} differs from the base config'


if __name__ == '__main__':
    for case in CASES:
        for tag in SETUPS:
            name = make_config(case, tag)
            check_config(name, case, tag)
    print(f'Wrote and checked {len(CASES)*len(SETUPS)} configs in {CONFIGDIR}')
