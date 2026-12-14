
from typing import Any
import numpy as np
import yaml
from pydantic.dataclasses import dataclass

@dataclass
class Config():

    scheme: str
    
    nx: int
    ny: int

    xmin: float
    xmax: float
    ymin: float
    ymax: float

    grid_x: str # e.g., 'uniform' or 'cosine' or 'lowerleft' (and other options)
    grid_y: str # e.g., 'uniform' or 'cosine' or 'lowerleft' (and other options)

    BC_x: str # e.g., 'periodic' or 'noflux'
    BC_y: str # e.g., 'periodic' or 'noflux'

    velocity_setting: str

    dt: float
    nt: int
    starttime: float

    initial_tracer: str
    thirdordermatrix: bool = False # also used for AdHImEx
    adhimex_cubicIm: bool = False # full implicit (CN) scheme with cubic in space
    firstordermatrix: bool = False # also used for AdHImEx
    adhimex_upwindIm: bool = False # full implicit (CN) scheme with upwind in space
    FCT_2pass: bool = False
    FCT: bool = False
    tracermin: float = None
    tracermax: float = None

    timing: bool = False
    print_error: bool = False
    verbose: bool = False
    outputdir: str = 'test'
    store_all_timesteps: bool = False

    solver: str = 'gmresm' #gcrk or gmresm --- both matrixfree (gmresm kinda)
    tolerance_solver_scheme: float = 1e-6
    preconditioner: str = 'none' # preconditioner for the implicit solve in adhimex(), passed to the solver as precon: 'none' (solver called without precon, e.g. gmresm), 'jacobi', 'upwind_lu' (exact sparse LU of the first-order upwind matrix),  'upwind_sgs' (symmetric Gauss-Seidel on that matrix) or 'upwind_sgs_numpy' (the same symmetric Gauss-Seidel as 'upwind_sgs' (same z to rounding error), but with NumPy only instead of numba). Other than 'none' it needs a solver that takes precon: gmresm_precon (right preconditioning) or gmresm_scipy_precon (SciPy, using left preconditioning, but convergence checked in the same way).
    sgs_iterations: int = 1 # symmetric Gauss-Seidel iterations (each a forward and a backward sweep) per application of the 'upwind_sgs' or 'upwind_sgs_numpy' preconditioner
    constant_tracer: float = 1.
    constant_u: float = 1.
    constant_v: float = 1.
    nondivergent: bool = None
    theta_anisotropic: bool = False
    adjust_theta: bool = False

    # SWIFT defaults (u0 and T also used for other testcases, with potentially different values)
    mref: float = 0.5 # kg kg-1
    mmag: float = 0.5 # kg kg-1
    u0: float = 10. # m s-1    
    T: float = 100. # s

    adlimhex_RK: str = 'RK4' # RK4 or RK3

    # Jet testcase defaults
    ujet_max: float = 1. # maximum jet velocity magnitude


    def __post_init__(self):

        # Jet testcase defaults
        self.ujet_a: float = self.ymax/3.
        self.ujet_b: float = 2.*self.ymax/3.
        
        self.endtime = self.starttime + self.nt * self.dt

        if self.nondivergent is False:
            self.factordiv = 0.5
        elif self.nondivergent is True:
            self.factordiv = 1.
        elif self.nondivergent is None:
            print('Abort: nondivergent is not set - please specify whether the winds are nondivergent (True) or not (False).')

        if self.adhimex_cubicIm:
            if self.thirdordermatrix != True: 
                print('Abort: adhimex_cubicIm is set to True, but thirdordermatrix is not set to True. Please set thirdordermatrix to True for adhimex_cubicIm.')
                exit()        
        
        if self.adhimex_upwindIm:
            if self.firstordermatrix != True: 
                print('Abort: adhimex_upwindIm is set to True, but firstordermatrix is not set to True. Please set firstordermatrix to True for adhimex_upwindIm.')
                exit()

        if self.adhimex_cubicIm and self.adhimex_upwindIm:
            print('Abort: adhimex_cubicIm and adhimex_upwindIm are both set to True. Please set only one of them to True.')
            exit()

        if self.preconditioner not in ['none', 'jacobi', 'upwind_lu', 'upwind_sgs', 'upwind_sgs_numpy']: # catches typos, which would otherwise silently give the Jacobi preconditioner in adhimex()
            print(f"Abort: preconditioner is set to '{self.preconditioner}'. Please choose 'none', 'jacobi', 'upwind_lu', 'upwind_sgs' or 'upwind_sgs_numpy'.")
            exit()

        if self.preconditioner != 'none' and (self.thirdordermatrix == True or self.firstordermatrix == True):
            print(f"Abort: preconditioner set up to work with fifth-order in space for the matrix, but thirdordermatrix or firstordermatrix is set to True. Please set both thirdordermatrix and firstordermatrix to False.")
            exit()

        if self.preconditioner in ['upwind_sgs', 'upwind_sgs_numpy'] and self.sgs_iterations < 1: # zero iterations for SGS would give a zero preconditioner
            print('Abort: sgs_iterations must be at least 1.')
            exit()

    @classmethod
    def from_file(cls, file):
        """
        Initialize config from `file`
        """
        with open(file) as f:
            config = yaml.safe_load(f)
            return cls(**config)
