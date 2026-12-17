# This sets up an Arakawa C grid for 2D advection tests. Quadrilateral grid cells with doubly periodic boundary conditions. 

from numba import njit, prange
from src.jit import jitflags
import numpy as np


def grid_coordinates(config, fields): 

    globals()[f"set_grid_x_{config.grid_x}"](config, fields)
    globals()[f"set_grid_y_{config.grid_y}"](config, fields)

    xcc, ycc = (fields.xcc, fields.ycc)
    xcf, ycf = (fields.xcf, fields.ycf)
    xfc, yfc = (fields.xfc, fields.yfc)
    xffb, yffb = (fields.xffb, fields.yffb)

    dxcc, dycc = (fields.dxcc, fields.dycc)

    xf, yf = (fields.xf, fields.yf)
    xc, yc = (fields.xc, fields.yc)
    nx, ny = (config.nx, config.ny)
    dxc, dyc = (fields.dxc, fields.dyc)

    _grid_coordinates(xcc, ycc, xcf, ycf, xfc, yfc, xffb, yffb, dxcc, dycc, xf, yf, xc, yc, nx, ny, dxc, dyc, config.xmax, config.ymax)


@njit(**jitflags)
def _grid_coordinates(xcc, ycc, xcf, ycf, xfc, yfc, xffb, yffb, dxcc, dycc, xf, yf, xc, yc, nx, ny, dxc, dyc, xmax, ymax): 
    for jx in prange(0, nx):
        for jy in prange(0, ny):
                xcc[jx,jy] = xc[jx]
                xcf[jx,jy] = xc[jx]
                xfc[jx,jy] = xf[jx]
                xffb[jx,jy] = xf[jx]
                dxcc[jx, jy] = dxc[jx] 
                dycc[jx, jy] = dyc[jy]
                ycc[jx,jy] = yc[jy]
                ycf[jx,jy] = yf[jy]
                yfc[jx,jy] = yc[jy]
                yffb[jx,jy] = yf[jy]
    # Right and top boundaries for corner coordinates
    xffb[:-1,-1] = xfc[:,-1]
    yffb[-1,:-1] = ycf[-1,:]
    xffb[-1,:] = xmax # xffb[-2,:] + dxc[-1] -> would be essentially xmax, but has OOM 1e-13 difference
    yffb[:,-1] = ymax # yffb[:,-2] + dyc[-1] -> would be essentially ymax, but has OOM 1e-13 difference


def set_grid_x_uniform(config, fields):
    """Create uniform grid spacing arrays for given config"""
    fields.xf, dxc_val = np.linspace(config.xmin, config.xmax, config.nx, endpoint=False, retstep=True)
    fields.dxc = np.full(config.nx, dxc_val)
    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_uniform(config, fields):
    """Create uniform grid spacing arrays for given config"""
    fields.yf, dyc_val = np.linspace(config.ymin, config.ymax, config.ny, endpoint=False, retstep=True)
    fields.dyc = np.full(config.ny, dyc_val)
    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_cosine(config, fields):
    """Create cosine stretched grid in x direction"""

    Lx = config.xmax - config.xmin

    fields.dxc = np.cos(2.*np.pi*np.arange(config.nx)/config.nx) + 1.5
    fields.dxc = fields.dxc / np.sum(fields.dxc) * Lx

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_cosine(config, fields):
    """Create cosine stretched grid in y direction"""

    Ly = config.ymax - config.ymin

    fields.dyc = np.cos(2.*np.pi*np.arange(config.ny)/config.ny) + 1.5
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_cosine_topleft(config, fields):
    """Create cosine stretched grid in x direction"""

    Lx = config.xmax - config.xmin

    fields.dxc = np.cos(2.*np.pi*(np.arange(config.nx)/config.nx + 0.2)) + 1.5
    fields.dxc = fields.dxc / np.sum(fields.dxc) * Lx

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_cosine_topleft(config, fields):
    """Create cosine stretched grid in y direction"""

    Ly = config.ymax - config.ymin

    fields.dyc = np.cos(2.*np.pi*(np.arange(config.ny)/config.ny - 0.2)) + 1.5
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_cosine4_topleft(config, fields):
    """Create cosine squared stretched grid in x direction"""

    Lx = config.xmax - config.xmin

    fields.dxc = 1.2 - np.cos(np.pi*(np.arange(config.nx)/config.nx - 0.3))**4
    fields.dxc = fields.dxc / np.sum(fields.dxc) * Lx

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_cosine4_topleft(config, fields):
    """Create cosine squared stretched grid in y direction"""

    Ly = config.ymax - config.ymin

    fields.dyc = 1.2 - np.cos(np.pi*(np.arange(config.ny)/config.ny + 0.3))**4
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_cosine4(config, fields):
    """Create cosine squared stretched grid in x direction in the middle of the domain"""

    Lx = config.xmax - config.xmin

    fields.dxc = 1.2 - np.cos(np.pi*(np.arange(config.nx)/config.nx + 0.5))**4
    fields.dxc = fields.dxc / np.sum(fields.dxc) * Lx

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_cosine4(config, fields):
    """Create cosine squared stretched grid in y direction in the middle of the domain"""

    Ly = config.ymax - config.ymin

    fields.dyc = 1.2 - np.cos(np.pi*(np.arange(config.ny)/config.ny + 0.5))**4
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_y_linear(config,fields):
    Ly = config.ymax - config.ymin

    fields.dyc = np.linspace(0.1, 1., config.ny) #1.2 - np.cos(np.pi*(np.arange(config.ny)/config.ny + 0.3))**4
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_lowerleft(config, fields):
    """Create grid with higher resolution in the lower left corner by reducing a handful of grid spacings there."""

    fields.dxc = np.ones(config.nx)
    smll = int(0.15*config.nx)
    fields.dxc[smll-4:(smll+6)%config.nx] = 0.5*fields.dxc[smll-4:(smll+6)%config.nx]
    fields.dxc[smll-3:(smll+5)%config.nx] = 0.5*fields.dxc[smll-3:(smll+5)%config.nx]
    fields.dxc[smll-2:(smll+4)%config.nx] = 0.5*fields.dxc[smll-2:(smll+4)%config.nx]
    fields.dxc[smll-1:(smll+3)%config.nx] = 0.5*fields.dxc[smll-1:(smll+3)%config.nx]

    Lx = config.xmax - config.xmin
    fields.dxc = fields.dxc / np.sum(fields.dxc) * Lx
    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_lowerleft(config, fields):
    """Create grid with higher resolution in the lower left corner by reducing a handful of grid spacings there."""

    fields.dyc = np.ones(config.ny)
    smll = int(0.32*config.ny)
    fields.dyc[smll-4:(smll+6)%config.ny] = 0.5*fields.dyc[smll-4:(smll+6)%config.ny]
    fields.dyc[smll-3:(smll+5)%config.ny] = 0.5*fields.dyc[smll-3:(smll+5)%config.ny]
    fields.dyc[smll-2:(smll+4)%config.ny] = 0.5*fields.dyc[smll-2:(smll+4)%config.ny]
    fields.dyc[smll-1:(smll+3)%config.ny] = 0.5*fields.dyc[smll-1:(smll+3)%config.ny]

    Ly = config.ymax - config.ymin
    fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly
    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def set_grid_x_lowerleftGP(config, fields):
    """Create grid with geometric progression of grid spacings in x direction, with higher resolution in the lower left corner.
    Grid convergence at 0.9^-1 ratio. """

    fields.dxc = np.array([
    # Constant Boundary (56 cells)
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,

    # Transition Down (20 steps)
    0.0070360, 0.0063367, 0.0057068, 0.0051396, 0.0046288, 0.0041687, 0.0037543, 0.0033812, 
    0.0030451, 0.0027424, 0.0024698, 0.0022243, 0.0020032, 0.0018041, 0.0016248, 0.0014633, 
    0.0013178, 0.0011868, 0.0010689, 0.0009626,

    # Single Center Cell
    0.0008696, #0.0008670,

    # Transition Up (20 steps)
    0.0009626, 0.0010689, 0.0011868, 0.0013178, 0.0014633, 0.0016248, 0.0018041, 0.0020032, 
    0.0022243, 0.0024698, 0.0027424, 0.0030451, 0.0033812, 0.0037543, 0.0041687, 0.0046288, 
    0.0051396, 0.0057068, 0.0063367, 0.0070360,

    # Constant Boundary (56 cells)
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125
    ])

    fields.dxc = fields.dxc*(config.xmax - config.xmin)
    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_lowerleftGP(config, fields):
    """Create grid with geometric progression of grid spacings in y direction, with higher resolution in the lower left corner.
    Grid convergence at 0.9^-1 ratio. """

    fields.dyc = np.array([
    # Constant Boundary (56 cells)
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,

    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,

    # Transition Down (20 steps)
    0.0070360, 0.0063367, 0.0057068, 0.0051396, 0.0046288, 0.0041687, 0.0037543, 0.0033812, 
    0.0030451, 0.0027424, 0.0024698, 0.0022243, 0.0020032, 0.0018041, 0.0016248, 0.0014633, 
    0.0013178, 0.0011868, 0.0010689, 0.0009626,

    # Single Center Cell
    0.0008696, #0.0008670,

    # Transition Up (20 steps)
    0.0009626, 0.0010689, 0.0011868, 0.0013178, 0.0014633, 0.0016248, 0.0018041, 0.0020032, 
    0.0022243, 0.0024698, 0.0027424, 0.0030451, 0.0033812, 0.0037543, 0.0041687, 0.0046288, 
    0.0051396, 0.0057068, 0.0063367, 0.0070360,

    # Constant Boundary (56 cells)
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,  0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
    0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125,
        0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125, 0.0078125
    ])

    fields.dyc = fields.dyc*(config.ymax - config.ymin)
    #Ly = config.ymax - config.ymin
    #fields.dyc = fields.dyc / np.sum(fields.dyc) * Ly
    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


def _lowerleftHalving_spacing(n_center, n_halvings=8, n_bg=128):
    """Normalised cell widths (sum = 1) for one direction of the halving plus grid.

    Uniform background spacing 1/n_bg, except that the two background cells either side of background-cell
    edge n_center (the center of the plus, as in lowerleftGP) are each refined towards that edge by repeated
    halving: 1/2, 1/4, ..., 1/2**n_halvings of a background cell. The smallest width appears twice on each
    side, because 1/2 + 1/4 + ... + 1/2**n = 1 - 1/2**n, so that each side fills exactly one background cell.
    """
    side = 0.5**np.arange(1, n_halvings + 1)
    side = np.append(side, side[-1])  # decreasing towards the center, sums to exactly 1
    return np.concatenate((np.ones(n_center - 1), side, side[::-1], np.ones(n_bg - n_center - 1)))/n_bg


def set_grid_x_lowerleftHalving(config, fields):
    """Plus grid centered at the same point as lowerleftGP (xmin + 13/128*Lx) with background spacing Lx/128, refined
    by 7 halvings to Lx/16384 (6.1 cm for Lx = 1000 m): C_max ~ 90 instead of ~6.3 (swift_nondiv, dt = 0.2 s)."""

    fields.dxc = _lowerleftHalving_spacing(n_center=13)*(config.xmax - config.xmin)
    if len(fields.dxc) != config.nx:
        raise ValueError(f'grid_x lowerleftHalving has {len(fields.dxc)} cells, but nx = {config.nx}.')

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_lowerleftHalving(config, fields):
    """As set_grid_x_lowerleftHalving, with the plus centered at ymin + 38/128*Ly (as in lowerleftGP)."""

    fields.dyc = _lowerleftHalving_spacing(n_center=38)*(config.ymax - config.ymin)
    if len(fields.dyc) != config.ny:
        raise ValueError(f'grid_y lowerleftHalving has {len(fields.dyc)} cells, but ny = {config.ny}.')

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc


# Claude addition 15-12-2026: llsgp grid, i.e. lowerleftGP refined further (34 instead of 20 shrinking cells per side),
# so that C_max ~ 25 instead of ~6.3 (swift_nondiv, dt = 0.2 s). The lowerleftGP functions above are unchanged.
def _llsgp_spacing(n_center):
    """Normalised cell widths (sum = 1) for one direction of the llsgp grid.

    Uniform background spacing 1/128, except for a refined block of 69 cells that replaces the 18 background cells
    around background-cell edge n_center (the centre of the plus, as in lowerleftGP): 34 cells that each multiply the
    width by r, a single smallest centre cell, and 34 cells that each divide the width by r. This gives
    128 - 18 + 69 = 179 cells. r = 0.90264 solves 2*(r + r**2 + ... + r**34) + r**35 = 18, so that the centre cell is
    r times its neighbours (lowerleftGP follows the same rule with 20 cells per side replacing 16, giving r = 0.90061).
    The centre cell is computed as what is left of the 18 background cells, so that the widths sum to exactly 1.
    """
    r = 0.9026381886024301
    side = r**np.arange(1, 35)/128.  # 7.0519 m down to 0.2400 m for L = 1000 m
    centre = 18./128. - 2.*np.sum(side)  # = r**35/128 up to rounding: 0.2167 m for L = 1000 m
    return np.concatenate((np.full(n_center - 9, 1./128.), side, [centre], side[::-1], np.full(128 - 9 - n_center, 1./128.)))


def set_grid_x_lowerleftstrongGP(config, fields):
    """Plus grid as lowerleftGP, centered at the same point (xmin + 13/128*Lx), but with 34 instead of 20 shrinking cells
    on each side (see _llsgp_spacing): 4 cells of Lx/128, 34 shrinking cells, the centre cell, 34 growing cells and
    106 cells of Lx/128, so nx = 179. Smallest spacing 0.2167 m for Lx = 1000 m (lowerleftGP: 0.8696 m):
    C_max ~ 25.4 instead of ~6.3 (swift_nondiv, dt = 0.2 s)."""

    fields.dxc = _llsgp_spacing(n_center=13)*(config.xmax - config.xmin)
    if len(fields.dxc) != config.nx:
        raise ValueError(f'grid_x llsgp has {len(fields.dxc)} cells, but nx = {config.nx}.')

    fields.xf[0] = config.xmin
    for i in range(config.nx-1):
        fields.xf[i+1] = fields.xf[i] + fields.dxc[i]

    fields.xc = fields.xf + 0.5*fields.dxc


def set_grid_y_lowerleftstrongGP(config, fields):
    """As set_grid_x_llsgp, with the plus centered at ymin + 38/128*Ly (as in lowerleftGP): 29 cells of Ly/128 before
    the refined block and 81 after it, so ny = 179."""

    fields.dyc = _llsgp_spacing(n_center=38)*(config.ymax - config.ymin)
    if len(fields.dyc) != config.ny:
        raise ValueError(f'grid_y llsgp has {len(fields.dyc)} cells, but ny = {config.ny}.')

    fields.yf[0] = config.ymin
    for i in range(config.ny-1):
        fields.yf[i+1] = fields.yf[i] + fields.dyc[i]

    fields.yc = fields.yf + 0.5*fields.dyc
