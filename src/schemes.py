import numpy as np
#from matplotlib.colors import LogNorm
from functools import partial
import src.solvers as sv
import src.limiter as lim
import matplotlib.pyplot as plt
import scipy.sparse as sps # sparse first-order (upwind) matrix for the 'upwind_lu' preconditioner in adhimex()
import scipy.sparse.linalg as spla # sparse LU (splu) for the 'upwind_lu' preconditioner in adhimex()

################# UPWIND SCHEME #################

def fluxdiv_first(config, fields, it, phi, factor_fc, factor_cf):
    """Calculating the first-order flux divergence for a certain phi, can be applied for bot the explicit and implicit parts (using different factors)"""

    phi_BS_fc = np.roll(phi,1,0) # backward in space (upwind if u>0) flux at face in x direction
    phi_FS_fc = phi # forward in space (upwind if u<0) flux at face in x direction
    phi_BS_cf = np.roll(phi,1,1) # backward in space (upwind if v>0) flux at face in y direction
    phi_FS_cf = phi # forward in space (upwind if v<0) flux at face in y direction
    flxx = factor_fc*(np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc) # at [i-1/2,j]
    flxy = factor_cf*(np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf) # at [i,j-1/2]

    return (flxx - np.roll(flxx,-1,0))/fields.dxcc + (flxy - np.roll(flxy,-1,1))/fields.dycc # at [i,j]


def upwind(config, fields, it, **kwargs):
    """Implement the upwind scheme for the given time step"""

    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    fields.tracer[config.store_all_timesteps*it+1] = field_prev + config.dt*fluxdiv_first(config, fields, it, field_prev, 1., 1.) # at [i,j]


################# ADIMEX UPWIND SCHEME #################

def implicitness_adimex_upwind(config, fields, it, **kwargs):
    """Calculate Courant numbers at cell centers and implicitness at cell centers and faces for AdImEx upwind scheme"""
    # Assumes nondivergent winds
    
    # assumes dy is constant in the x direction (should be defined at each face to multiply with the velocity to get the flux, but this is the same value as dycc at the cell center, so using that for simplicity) -- the same thing applies for dx in the y direction.
    sum_abs_velarea = (abs(fields.u[config.store_all_timesteps*it]) + abs(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*fields.dycc + (abs(fields.v[config.store_all_timesteps*it]) + abs(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*fields.dxcc # at [i,j]
    fields.Ccc[config.store_all_timesteps*it] = 0.5*config.dt*sum_abs_velarea/(fields.dxcc*fields.dycc) # at [i,j] (always nonnegative) # see Weller et al 2023 for definition

    if config.theta_anisotropic: # anisotropic implicitness (independent in x and y directions)
        if config.nondivergent == False: # divergent winds
            print('ERROR: anisotropic implicitness for AdImEx Upwind has not been checked to work correctly for divergent winds.')
            exit()

        # Calculate the number of outward facing faces of a certain cell
        n_out_c = np.sum(np.array([fields.u[config.store_all_timesteps*it] < -1e-16, np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 1e-16, fields.v[config.store_all_timesteps*it] < -1e-16, np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 1e-16]), axis=0) # at [i,j]

        Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]
        # Calculating Courant number times number of outward facing cells for the upwind cell of a certain fc or cf face
        noutc_Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*np.roll(n_out_c,1,0)*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*n_out_c*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        noutc_Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*np.roll(n_out_c,1,1)*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*n_out_c*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]

        #plot=False #True
        #if plot:
        #    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        #    contour = axes[0].contourf(fields.xcc, fields.ycc, fields.Ccc[config.store_all_timesteps*it])
        #    axes[0].set_title('Ccc')
        #    fig.colorbar(contour, ax=axes[0])
        #    contour = axes[1].contourf(fields.xfc, fields.yfc, Cfc)
        #    axes[1].set_title('Cfc')
        #    fig.colorbar(contour, ax=axes[1])
        #    contour = axes[2].contourf(fields.xcf, fields.ycf, Ccf)
        #    axes[2].set_title('Ccf')
        #    fig.colorbar(contour, ax=axes[2])
        #    plt.show()
        fields.thetafc[config.store_all_timesteps*it] = np.maximum(0., 1. - config.factordiv/(noutc_Cfc + 1e-16)) # at [i-1/2,j] 
        fields.thetacf[config.store_all_timesteps*it] = np.maximum(0., 1. - config.factordiv/(noutc_Ccf + 1e-16)) # at [i,j-1/2]
        fields.thetacc[config.store_all_timesteps*it] = np.maximum(0., 1. - config.factordiv/(fields.Ccc[config.store_all_timesteps*it] + 1e-16)) # at [i,j] # Needed to activate the matrix solve

        # For comparison: previous settings:
        #if plot:
        #    thetacc2 = np.maximum(0., 1. - config.factordiv/(fields.Ccc[config.store_all_timesteps*it] + 1e-16))
        #    thetafc2 = np.maximum(thetacc2, np.roll(thetacc2,1,0)) # at [i-1/2,j]
        #    thetacf2 = np.maximum(thetacc2, np.roll(thetacc2,1,1)) # at [i,j-1/2]
#
        #    print('mean difference thetafc: ', np.mean(fields.thetafc[config.store_all_timesteps*it] - thetafc2))
        #    print('mean difference thetacf: ', np.mean(fields.thetacf[config.store_all_timesteps*it] - thetacf2))
#
        #    fig, axes = plt.subplots(1, 6, figsize=(25, 5), constrained_layout=True)
        #    contour = axes[0].contourf(fields.xfc, fields.yfc, fields.thetafc[config.store_all_timesteps*it])
        #    axes[0].set_title('thetafc1')
        #    fig.colorbar(contour, ax=axes[0])
        #    contour = axes[1].contourf(fields.xfc, fields.yfc, thetafc2)
        #    axes[1].set_title('thetafc2')
        #    fig.colorbar(contour, ax=axes[1])
        #    contour = axes[2].contourf(fields.xfc, fields.yfc, fields.thetafc[config.store_all_timesteps*it] - thetafc2)
        #    axes[2].set_title('thetafc1 - thetafc2')
        #    fig.colorbar(contour, ax=axes[2])
        #    contour = axes[3].contourf(fields.xcf, fields.ycf, fields.thetacf[config.store_all_timesteps*it])
        #    axes[3].set_title('thetacf1')
        #    fig.colorbar(contour, ax=axes[3])
        #    contour = axes[4].contourf(fields.xcf, fields.ycf, thetacf2)
        #    axes[4].set_title('thetacf2')
        #    fig.colorbar(contour, ax=axes[4])        
        #    contour = axes[5].contourf(fields.xcf, fields.ycf, fields.thetacf[config.store_all_timesteps*it] - thetacf2)
        #    axes[5].set_title('thetacf1 - thetacf2')
        #    fig.colorbar(contour, ax=axes[5])
        #    plt.show()

        # Potentially reducing thetafc and thetacf while still retaining positivity.
        if config.adjust_theta: # does this need be be adapted for divergent velocities?
            for it_adjust in range(3): # four faces so three iterations should be enough to converge (nothing should happen if all faces explicit nor if all faces implicit)
                # Calculate the room to remove implicitness
                a_c = 1. + np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*(1. - fields.thetafc[config.store_all_timesteps*it])*Cfc - np.maximum(0., np.sign(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*(1. - np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0))*np.roll(Cfc,-1,0) + np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*(1. - fields.thetacf[config.store_all_timesteps*it])*Ccf - np.maximum(0., np.sign(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*(1. - np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1))*np.roll(Ccf,-1,1) # at [i,j]

                # Calculate number of outward facing implicit cells
                n_im_out_c = np.sum(np.array([ (fields.u[config.store_all_timesteps*it] < -1e-16)*(fields.thetafc[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 1e-16)*(np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) > 1e-14), (fields.v[config.store_all_timesteps*it] < -1e-16)*(fields.thetacf[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 1e-16)*(np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) > 1e-14) ]), axis=0) # at [i,j] # I can maybe adjust the 1e-14 to 0.?

                # Adjusting thetafc and thetacf
                fields.thetafc[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetafc[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Cfc > 0., n_im_out_c*Cfc, np.inf) + np.maximum(0., np.sign(fields.u[config.store_all_timesteps*it]))*np.roll(a_c,1,0)/np.where(np.roll(n_im_out_c,1,0)*Cfc > 0., np.roll(n_im_out_c,1,0)*Cfc, np.inf), 1.)
                fields.thetacf[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetacf[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Ccf > 0., n_im_out_c*Ccf, np.inf) + np.maximum(0., np.sign(fields.v[config.store_all_timesteps*it]))*np.roll(a_c,1,1)/np.where(np.roll(n_im_out_c,1,1)*Ccf > 0., np.roll(n_im_out_c,1,1)*Ccf, np.inf), 1.)
    
    else:
        # Calculate implicitness at cell centers and faces
        fields.thetacc[config.store_all_timesteps*it] = np.maximum(0., 1. - config.factordiv/(fields.Ccc[config.store_all_timesteps*it] + 1e-16)) # at [i,j] # for nondivergent winds: factordiv = 1.; for divergent winds: factordiv = 0.5; preserves positivity in all cases for c_in and c_out
        fields.thetafc[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,0)) # at [i-1/2,j]
        fields.thetacf[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,1)) # at [i,j-1/2]


def adimex_upwind_matrix_func(phi, config, fields, it, thetafc, thetacf, cEx=1.):
    """Matrix function for the implicit part of the AdImEx upwind scheme"""

    return phi - config.dt*cEx*fluxdiv_first(config, fields, it, phi, thetafc, thetacf) # at [i,j]


def adimex_upwind(config, fields, it, tolerance=1e-6, kiter=200, jiter=4, **kwargs):
    """Implement the AdImEx upwind scheme for the given time step"""

    # Calculate the implicitness (1-1/(2C)) at each cell face
    implicitness_adimex_upwind(config, fields, it, **kwargs)

    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    # Calculate RHS (explicit) at cell faces
    rhs = field_prev + config.dt*fluxdiv_first(config, fields, it, field_prev, 1.-fields.thetafc[config.store_all_timesteps*it], 1.-fields.thetacf[config.store_all_timesteps*it]) # at [i,j] 
    
    # Calculate LHS (implicit) upwind fluxes at cell faces    
    solver = config.solver # numpy, gcrk_matrix, gcrk_matrixfree # not sure if numpy is possible with a 4D matrix. # 17-11-2025: only gcrk_matrixfree implemented

    if np.any(fields.thetacc[config.store_all_timesteps*it]): # avoids gmresm breaking down, only running the solver when there is a nonunit matrix
        matrix = partial(adimex_upwind_matrix_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it]) # at [i,j]
        solver = getattr(sv, config.solver)
        fields.tracer[config.store_all_timesteps*it+1] = solver(matrix, rhs, field_prev, no_restarts=kiter, m=jiter, tolerance=tolerance) # kiter, jiter, and tolerance can be set differently, e.g. for limiting
    else:
        fields.tracer[config.store_all_timesteps*it+1] = rhs.copy()


################# ADHIMEX SCHEME #################

def implicitness_adhimex(config, fields, it, **kwargs):
    """Calculate Courant numbers at cell centers and implicitness at cell centers and faces for AdHImEx scheme. Assumes nondivergent winds, and that dy is constant in x and dx is constant in y"""

    # assumes dy is constant in the x direction (should be defined at each face to multiply with the velocity to get the flux, but this is the same value as dycc at the cell center, so using that for simplicity) -- the same thing applies for dx in the y direction.
    # sum_abs_velarea like this is still fine in the nonperiodic BCs as the u and v at the boundaries are assumed zero (e.g. for Hadley circulation)
    sum_abs_velarea = (abs(fields.u[config.store_all_timesteps*it]) + abs(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*fields.dycc + (abs(fields.v[config.store_all_timesteps*it]) + abs(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*fields.dxcc # at [i,j]
    fields.Ccc[config.store_all_timesteps*it] = 0.5*config.dt*sum_abs_velarea/(fields.dxcc*fields.dycc) # at [i,j] (always nonnegative) # see Weller et al 2023 for definition
    #print('Ccc:', fields.Ccc[config.store_all_timesteps*it,0,0])
    
    if config.theta_anisotropic: # anisotropic implicitness (different in x and y directions)
        n_out_c = np.sum(np.array([fields.u[config.store_all_timesteps*it] < -1e-16, np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 1e-16, fields.v[config.store_all_timesteps*it] < -1e-16, np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 1e-16]), axis=0) # at [i,j]

        Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]
        # Calculating Courant number times number of outward facing cells for the upwind cell of a certain fc or cf face
        noutc_Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*np.roll(n_out_c,1,0)*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*n_out_c*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        noutc_Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*np.roll(n_out_c,1,1)*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*n_out_c*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]

        #plot=False #True
        #if plot:
        #    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        #    contour = axes[0].contourf(fields.xcc, fields.ycc, fields.Ccc[config.store_all_timesteps*it])
        #    axes[0].set_title('Ccc')
        #    fig.colorbar(contour, ax=axes[0])
        #    contour = axes[1].contourf(fields.xfc, fields.yfc, Cfc)
        #    axes[1].set_title('Cfc')
        #    fig.colorbar(contour, ax=axes[1])
        #    contour = axes[2].contourf(fields.xcf, fields.ycf, Ccf)
        #    axes[2].set_title('Ccf')
        #    fig.colorbar(contour, ax=axes[2])
        #    plt.show()
        fields.thetafc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Cfc - 1.4)) # at [i-1/2,j] 
        fields.thetacf[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Ccf - 1.4)) # at [i,j-1/2]
        #fields.thetacc[config.store_all_timesteps*it] = np.maximum.reduce([fields.thetafc[config.store_all_timesteps*it], np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0), fields.thetacf[config.store_all_timesteps*it], np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1)]) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        fields.thetacc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., fields.Ccc[config.store_all_timesteps*it] - 1.4)) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        #print('Cfc:', Cfc[0,0])
        #print('Ccf:', Ccf[0,0])

        # Potentially reducing thetafc and thetacf while still retaining positivity.
        if config.adjust_theta: # does this need be be adapted for divergent velocities?
            for it_adjust in range(3): # four faces so three iterations should be enough to converge (nothing should happen if all faces explicit nor if all faces implicit)
                # Calculate the room to remove implicitness
                a_c = 1./0.7 + np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*(1. - fields.thetafc[config.store_all_timesteps*it])*Cfc - np.maximum(0., np.sign(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*(1. - np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0))*np.roll(Cfc,-1,0) + np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*(1. - fields.thetacf[config.store_all_timesteps*it])*Ccf - np.maximum(0., np.sign(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*(1. - np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1))*np.roll(Ccf,-1,1) # at [i,j]

                # Calculate number of outward facing implicit cells
                n_im_out_c = np.sum(np.array([ (fields.u[config.store_all_timesteps*it] < 0.)*(fields.thetafc[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 0.)*(np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) > 1e-14), (fields.v[config.store_all_timesteps*it] < 0.)*(fields.thetacf[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 0.)*(np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) > 1e-14) ]), axis=0) # at [i,j] # I can maybe adjust the 1e-14 to 0.?

                # Adjusting thetafc and thetacf
                fields.thetafc[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetafc[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Cfc > 0., n_im_out_c*Cfc, np.inf) + np.maximum(0., np.sign(fields.u[config.store_all_timesteps*it]))*np.roll(a_c,1,0)/np.where(np.roll(n_im_out_c,1,0)*Cfc > 0., np.roll(n_im_out_c,1,0)*Cfc, np.inf), 1.)
                fields.thetacf[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetacf[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Ccf > 0., n_im_out_c*Ccf, np.inf) + np.maximum(0., np.sign(fields.v[config.store_all_timesteps*it]))*np.roll(a_c,1,1)/np.where(np.roll(n_im_out_c,1,1)*Ccf > 0., np.roll(n_im_out_c,1,1)*Ccf, np.inf), 1.)
                
        # For comparison: previous settings:
        #if plot:
        #    thetacc2 = 1. - 1./(1. + 0.7*np.maximum(0., fields.Ccc[config.store_all_timesteps*it] - 1.4)) # at [i,j]
        #    thetafc2 = np.maximum(thetacc2, np.roll(thetacc2,1,0)) # at [i-1/2,j]
        #    thetacf2 = np.maximum(thetacc2, np.roll(thetacc2,1,1)) # at [i,j-1/2]
#
        #    print('mean difference thetafc: ', np.mean(fields.thetafc[config.store_all_timesteps*it] - thetafc2))
        #    print('mean difference thetacf: ', np.mean(fields.thetacf[config.store_all_timesteps*it] - thetacf2))
#
        #    #fig, axes = plt.subplots(1, 6, figsize=(25, 5), constrained_layout=True)
        #    #contour = axes[0].contourf(fields.xfc, fields.yfc, fields.thetafc[config.store_all_timesteps*it])
        #    #axes[0].set_title('thetafc1')
        #    #fig.colorbar(contour, ax=axes[0])
        #    #contour = axes[1].contourf(fields.xfc, fields.yfc, thetafc2)
        #    #axes[1].set_title('thetafc2')
        #    #fig.colorbar(contour, ax=axes[1])
        #    #contour = axes[2].contourf(fields.xfc, fields.yfc, fields.thetafc[config.store_all_timesteps*it] - thetafc2)
        #    #axes[2].set_title('thetafc1 - thetafc2')
        #    #fig.colorbar(contour, ax=axes[2])
        #    #contour = axes[3].contourf(fields.xcf, fields.ycf, fields.thetacf[config.store_all_timesteps*it])
        #    #axes[3].set_title('thetacf1')
        #    #fig.colorbar(contour, ax=axes[3])
        #    #contour = axes[4].contourf(fields.xcf, fields.ycf, thetacf2)
        #    #axes[4].set_title('thetacf2')
        #    #fig.colorbar(contour, ax=axes[4])        
        #    #contour = axes[5].contourf(fields.xcf, fields.ycf, fields.thetacf[config.store_all_timesteps*it] - thetacf2)
        #    #axes[5].set_title('thetacf1 - thetacf2')
        #    #fig.colorbar(contour, ax=axes[5])
        #    #plt.show()
        #    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        #    contour = axes[0].contourf(fields.xfc, fields.yfc, fields.thetafc[config.store_all_timesteps*it] - thetafc2)
        #    axes[0].set_title('thetafc1 - thetafc2')
        #    fig.colorbar(contour, ax=axes[0])
        #    contour = axes[1].contourf(fields.xcf, fields.ycf, fields.thetacf[config.store_all_timesteps*it] - thetacf2)
        #    axes[1].set_title('thetacf1 - thetacf2')
        #    fig.colorbar(contour, ax=axes[1])
        #    plt.show()

    else:
        fields.thetacc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., fields.Ccc[config.store_all_timesteps*it] - 1.4)) # at [i,j]
        fields.thetafc[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,0)) # at [i-1/2,j]
        fields.thetacf[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,1)) # at [i,j-1/2]
    
    #print('thetafc:', fields.thetafc[config.store_all_timesteps*it,0,0])
    #print('thetacf:', fields.thetacf[config.store_all_timesteps*it,0,0])
    #print('thetacc:', fields.thetacc[config.store_all_timesteps*it,0,0])
    if config.BC_x == 'periodic':
        fields.dthetafc[config.store_all_timesteps*it] = np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) - fields.thetafc[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetafc[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetafc[config.store_all_timesteps*it]), -1.)
    if config.BC_y == 'periodic':
        fields.dthetacf[config.store_all_timesteps*it] = np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) - fields.thetacf[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetacf[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetacf[config.store_all_timesteps*it]), -1.)


def adhimex_butcher():
    """Sets up AdHImEx Butcher tableau"""

    # Butcher tableau for explicit part (left tableau from Ullrich and Jablonowski 2012. See the Weller Lock and Wood (2013) UJ3(1+e,3,2) scheme)   
    AEx = np.array([[0., 0., 0., 0., 0.],[0., 0., 0., 0., 0.],[0., 1., 0., 0., 0.],[0., 0.25, 0.25, 0., 0.],[0., 1/6, 1/6, 2/3, 0.]])

    # Butcher tableau for implicit part (right tableau from Ullrich and Jablonowski 2012. See the Weller Lock and Wood (2013) UJ3(1+e,3,2) scheme)   
    AIm = np.array([[0., 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.5]])

    nstages = np.shape(AIm)[1]

    return AEx, AIm, nstages


def fifth_order(config, fields, it, phi):
    """Fifth-order spatial discretisation"""
    if config.BC_x == 'periodic' and config.BC_y == 'periodic':
        phi_BS_fc = -1./20*np.roll(phi,-1,0) + 9./20.*phi + 47./60.*np.roll(phi,1,0) - 13./60.*np.roll(phi,2,0) + 1./30.*np.roll(phi,3,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_FS_fc = -1./20*np.roll(phi,2,0) + 9./20.*np.roll(phi,1,0) + 47./60.*phi - 13./60.*np.roll(phi,-1,0) + 1./30.*np.roll(phi,-2,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_BS_cf = -1./20*np.roll(phi,-1,1) + 9./20.*phi + 47./60.*np.roll(phi,1,1) - 13./60.*np.roll(phi,2,1) + 1./30.*np.roll(phi,3,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_FS_cf = -1./20*np.roll(phi,2,1) + 9./20.*np.roll(phi,1,1) + 47./60.*phi - 13./60.*np.roll(phi,-1,1) + 1./30.*np.roll(phi,-2,1) # forward in space (upwind if v<0) flux at face in y direction
    elif config.BC_x == 'noflux' and config.BC_y == 'noflux':
        phi = phi
        phi_temp = np.append(phi, np.array([phi[-1,:],phi[-1,:],phi[0,:],phi[0,:]]), axis=0)
        phi_temp = np.append(phi_temp, np.array([phi_temp[:,-1],phi_temp[:,-1],phi_temp[:,0],phi_temp[:,0]]).T, axis=1)
        phi_temp_BS_fc = -1./20*np.roll(phi_temp,-1,0) + 9./20.*phi_temp + 47./60.*np.roll(phi_temp,1,0) - 13./60.*np.roll(phi_temp,2,0) + 1./30.*np.roll(phi_temp,3,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_temp_FS_fc = -1./20*np.roll(phi_temp,2,0) + 9./20.*np.roll(phi_temp,1,0) + 47./60.*phi_temp - 13./60.*np.roll(phi_temp,-1,0) + 1./30.*np.roll(phi_temp,-2,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_temp_BS_cf = -1./20*np.roll(phi_temp,-1,1) + 9./20.*phi_temp + 47./60.*np.roll(phi_temp,1,1) - 13./60.*np.roll(phi_temp,2,1) + 1./30.*np.roll(phi_temp,3,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_temp_FS_cf = -1./20*np.roll(phi_temp,2,1) + 9./20.*np.roll(phi_temp,1,1) + 47./60.*phi_temp - 13./60.*np.roll(phi_temp,-1,1) + 1./30.*np.roll(phi_temp,-2,1) # forward in space (upwind if v<0) flux at face in y direction
        phi_BS_fc = phi_temp_BS_fc[:-4,:-4]
        phi_FS_fc = phi_temp_FS_fc[:-4,:-4]
        phi_BS_cf = phi_temp_BS_cf[:-4,:-4]
        phi_FS_cf = phi_temp_FS_cf[:-4,:-4]
    else:
        raise ValueError('Fifth-order SD is set to use either both BCs periodic or both nonperiodic (noflux).')

    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]
    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]

    return flxfc, flxcf


def fifth_order_corr(config, fields, it, phi):
    """Fifth-order **correction** (HC) spatial discretisation"""
    if config.BC_x == 'periodic' and config.BC_y == 'periodic':
        phi_BS_fc = -1./20*np.roll(phi,-1,0) + 9./20.*phi - 13./60.*np.roll(phi,1,0) - 13./60.*np.roll(phi,2,0) + 1./30.*np.roll(phi,3,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_FS_fc = -1./20*np.roll(phi,2,0) + 9./20.*np.roll(phi,1,0) - 13./60.*phi - 13./60.*np.roll(phi,-1,0) + 1./30.*np.roll(phi,-2,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_BS_cf = -1./20*np.roll(phi,-1,1) + 9./20.*phi - 13./60.*np.roll(phi,1,1) - 13./60.*np.roll(phi,2,1) + 1./30.*np.roll(phi,3,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_FS_cf = -1./20*np.roll(phi,2,1) + 9./20.*np.roll(phi,1,1) - 13./60.*phi - 13./60.*np.roll(phi,-1,1) + 1./30.*np.roll(phi,-2,1) # forward in space (upwind if v<0) flux at face in y direction
    elif config.BC_x == 'noflux' and config.BC_y == 'noflux':
        phi = phi
        phi_temp = np.append(phi, np.array([phi[-1,:],phi[-1,:],phi[0,:],phi[0,:]]), axis=0)
        phi_temp = np.append(phi_temp, np.array([phi_temp[:,-1],phi_temp[:,-1],phi_temp[:,0],phi_temp[:,0]]).T, axis=1)
        phi_temp_BS_fc = -1./20*np.roll(phi_temp,-1,0) + 9./20.*phi_temp - 13./60.*np.roll(phi_temp,1,0) - 13./60.*np.roll(phi_temp,2,0) + 1./30.*np.roll(phi_temp,3,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_temp_FS_fc = -1./20*np.roll(phi_temp,2,0) + 9./20.*np.roll(phi_temp,1,0) - 13./60.*phi_temp - 13./60.*np.roll(phi_temp,-1,0) + 1./30.*np.roll(phi_temp,-2,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_temp_BS_cf = -1./20*np.roll(phi_temp,-1,1) + 9./20.*phi_temp - 13./60.*np.roll(phi_temp,1,1) - 13./60.*np.roll(phi_temp,2,1) + 1./30.*np.roll(phi_temp,3,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_temp_FS_cf = -1./20*np.roll(phi_temp,2,1) + 9./20.*np.roll(phi_temp,1,1) - 13./60.*phi_temp - 13./60.*np.roll(phi_temp,-1,1) + 1./30.*np.roll(phi_temp,-2,1) # forward in space (upwind if v<0) flux at face in y direction
        phi_BS_fc = phi_temp_BS_fc[:-4,:-4]
        phi_FS_fc = phi_temp_FS_fc[:-4,:-4]
        phi_BS_cf = phi_temp_BS_cf[:-4,:-4]
        phi_FS_cf = phi_temp_FS_cf[:-4,:-4]
    else:
        raise ValueError('Fifth-order SD is set to use either both BCs periodic or both nonperiodic (noflux).')

    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]
    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]

    return flxfc, flxcf


def third_order(config, fields, it, phi):
    """Third-order spatial discretisation (potentially used for the matrix) and for some schemes."""
    if config.BC_x == 'periodic' and config.BC_y == 'periodic':
        phi_BS_fc = 1./3.*phi + 5./6.*np.roll(phi,1,0) - 1./6.*np.roll(phi,2,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_FS_fc = 1./3.*np.roll(phi,1,0) + 5./6.*phi - 1./6.*np.roll(phi,-1,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_BS_cf = 1./3.*phi + 5./6.*np.roll(phi,1,1) - 1./6.*np.roll(phi,2,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_FS_cf = 1./3.*np.roll(phi,1,1) + 5./6.*phi - 1./6.*np.roll(phi,-1,1) # forward in space (upwind if v<0) flux at face in y direction
    elif config.BC_x == 'noflux' and config.BC_y == 'noflux':
        phi = phi
        phi_temp = np.append(phi, np.array([phi[-1,:],phi[0,:]]), axis=0)
        phi_temp = np.append(phi_temp, np.array([phi_temp[:,-1],phi_temp[:,0]]).T, axis=1)      
        phi_temp_BS_fc = 1./3.*phi_temp + 5./6.*np.roll(phi_temp,1,0) - 1./6.*np.roll(phi_temp,2,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_temp_FS_fc = 1./3.*np.roll(phi_temp,1,0) + 5./6.*phi_temp - 1./6.*np.roll(phi_temp,-1,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_temp_BS_cf = 1./3.*phi_temp + 5./6.*np.roll(phi_temp,1,1) - 1./6.*np.roll(phi_temp,2,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_temp_FS_cf = 1./3.*np.roll(phi_temp,1,1) + 5./6.*phi_temp - 1./6.*np.roll(phi_temp,-1,1) # forward in space (upwind if v<0) flux at face in y direction      
        phi_BS_fc = phi_temp_BS_fc[:-2,:-2]
        phi_FS_fc = phi_temp_FS_fc[:-2,:-2]
        phi_BS_cf = phi_temp_BS_cf[:-2,:-2]
        phi_FS_cf = phi_temp_FS_cf[:-2,:-2]
    else:
        raise ValueError('Third-order SD is set to use either both BCs periodic or both nonperiodic (noflux).')

    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]
    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]

    return flxfc, flxcf


def third_order_corr(config, fields, it, phi):
    """Third-order **correction** (HC) spatial discretisation (potentially used for the matrix) and for some schemes."""
    if config.BC_x == 'periodic' and config.BC_y == 'periodic':
        phi_BS_fc = 1./3.*phi - 1./6.*np.roll(phi,1,0) - 1./6.*np.roll(phi,2,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_FS_fc = 1./3.*np.roll(phi,1,0) - 1./6.*phi - 1./6.*np.roll(phi,-1,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_BS_cf = 1./3.*phi - 1./6.*np.roll(phi,1,1) - 1./6.*np.roll(phi,2,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_FS_cf = 1./3.*np.roll(phi,1,1) - 1./6.*phi - 1./6.*np.roll(phi,-1,1) # forward in space (upwind if v<0) flux at face in y direction
    elif config.BC_x == 'noflux' and config.BC_y == 'noflux':
        phi = phi
        phi_temp = np.append(phi, np.array([phi[-1,:],phi[0,:]]), axis=0)
        phi_temp = np.append(phi_temp, np.array([phi_temp[:,-1],phi_temp[:,0]]).T, axis=1)      
        phi_temp_BS_fc = 1./3.*phi_temp - 1./6.*np.roll(phi_temp,1,0) - 1./6.*np.roll(phi_temp,2,0) # backward in space (upwind if u>0) flux at face in x direction
        phi_temp_FS_fc = 1./3.*np.roll(phi_temp,1,0) - 1./6.*phi_temp - 1./6.*np.roll(phi_temp,-1,0) # forward in space (upwind if u<0) flux at face in x direction
        phi_temp_BS_cf = 1./3.*phi_temp - 1./6.*np.roll(phi_temp,1,1) - 1./6.*np.roll(phi_temp,2,1) # backward in space (upwind if v>0) flux at face in y direction
        phi_temp_FS_cf = 1./3.*np.roll(phi_temp,1,1) - 1./6.*phi_temp - 1./6.*np.roll(phi_temp,-1,1) # forward in space (upwind if v<0) flux at face in y direction      
        phi_BS_fc = phi_temp_BS_fc[:-2,:-2]
        phi_FS_fc = phi_temp_FS_fc[:-2,:-2]
        phi_BS_cf = phi_temp_BS_cf[:-2,:-2]
        phi_FS_cf = phi_temp_FS_cf[:-2,:-2]
    else:
        raise ValueError('Third-order SD is set to use either both BCs periodic or both nonperiodic (noflux).')

    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]
    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]

    return flxfc, flxcf


def first_order(config, fields, it, phi):
    """First-order spatial discretisation (potentially used for the matrix) and for some schemes. Should work with both periodic and noflux BCs."""
    phi_BS_fc = np.roll(phi,1,0) # backward in space (upwind if u>0) flux at face in x direction
    phi_FS_fc = phi # forward in space (upwind if u<0) flux at face in x direction
    phi_BS_cf = np.roll(phi,1,1) # backward in space (upwind if v>0) flux at face in y direction
    phi_FS_cf = phi # forward in space (upwind if v<0) flux at face in y direction

    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]

    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]

    return flxfc, flxcf


def fluxdiv_fifth(config, fields, it,  phi, factor_fc, factor_cf): # old code for adhimex_12 etc. Should do the same as fluxdiv() with fifth_order() # assumes periodic BC
    """Calculating the fifth-order flux divergence for a certain phi, can be applied for bot the explicit and implicit parts (using different factors)"""

    phi_BS_fc = -1./20*np.roll(phi,-1,0) + 9./20.*phi + 47./60.*np.roll(phi,1,0) - 13./60.*np.roll(phi,2,0) + 1./30.*np.roll(phi,3,0) # backward in space (upwind if u>0) flux at face in x direction
    phi_FS_fc = -1./20*np.roll(phi,2,0) + 9./20.*np.roll(phi,1,0) + 47./60.*phi - 13./60.*np.roll(phi,-1,0) + 1./30.*np.roll(phi,-2,0) # forward in space (upwind if u<0) flux at face in x direction
    phi_BS_cf = -1./20*np.roll(phi,-1,1) + 9./20.*phi + 47./60.*np.roll(phi,1,1) - 13./60.*np.roll(phi,2,1) + 1./30.*np.roll(phi,3,1) # backward in space (upwind if v>0) flux at face in y direction
    phi_FS_cf = -1./20*np.roll(phi,2,1) + 9./20.*np.roll(phi,1,1) + 47./60.*phi - 13./60.*np.roll(phi,-1,1) + 1./30.*np.roll(phi,-2,1) # forward in space (upwind if v<0) flux at face in y direction
    flxx = factor_fc*(np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc) # at [i-1/2,j]
    flxy = factor_cf*(np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf) # at [i,j-1/2]

    return (flxx - np.roll(flxx,-1,0))/fields.dxcc + (flxy - np.roll(flxy,-1,1))/fields.dycc # at [i,j] # would need adapting for arbitrary grid (and dx varying in y and dy varying in x)


def fluxdiv(fields, flxfc, flxcf, factorfc, factorcf):
    """Calculating the flux divergence for a certain flx, can be applied for both the explicit and implicit parts (using different factors)"""

    flxfactorfc = factorfc*flxfc # at [i-1/2,j]
    flxfactorcf = factorcf*flxcf # at [i,j-1/2]

    #print('flxfactorfc:', flxfactorfc)
    #print('flxfactorcf:', flxfactorcf)

    return (flxfactorfc - np.roll(flxfactorfc,-1,0))/fields.dxcc + (flxfactorcf - np.roll(flxfactorcf,-1,1))/fields.dycc # at [i,j] # would need adapting for arbitrary grid (and dx varying in y and dy varying in x)


def adhimex_matrix_func(phi, config, fields, it, thetafc, thetacf, alpha):
    """Matrix function for the implicit part of the AdHImEx scheme"""

    if config.thirdordermatrix: # Matrix with third-order spatial discretisation (unclear whether stable as of 01-03-2026)
        return phi - config.dt*alpha*fluxdiv(fields, *third_order(config, fields, it, phi), thetafc, thetacf) # at [i,j]
    elif config.firstordermatrix: # Matrix with first-order spatial discretisation (unclear whether stable as of 01-03-2026)
        return phi - config.dt*alpha*fluxdiv(fields, *first_order(config, fields, it, phi), thetafc, thetacf) # at [i,j]
    else: # Default fifth-order spatial discretisation
        return phi - config.dt*alpha*fluxdiv(fields, *fifth_order(config, fields, it, phi), thetafc, thetacf) # at [i,j]


# Buggy and now commented out. It returned 1/(D*phi) (nonlinear in phi, and huge wherever phi is near zero) instead of D^-1*phi, and its D was not the diagonal of the matrix (see fifth_order_diag below) as was intended. Replaced by diag_adhimex_fifth() below and the Jacobi lambda in adhimex().
#def precon_diag_adhimex_func(phi, config, fields, it, thetafc, thetacf, alpha):
#    """Diagonal (Jacobi) preconditioner function for the implicit part of the AdHImEx scheme. Assumes fifth order spatial discretisation."""
#    return 1./(phi - config.dt*alpha*fluxdiv(fields, *fifth_order_diag(config, fields, it, phi), thetafc, thetacf) + 1e-12) # at [i,j]


# Buggy and now commented out. fluxdiv() takes the flux through the right face [i+1/2,j] from np.roll(flx,-1,0), which here is coef(u[i+1,j])*phi[i+1,j]: that picks up the neighbour phi[i+1,j] (and phi[i,j+1] in y) with that neighbour's weights (9/20 if u>0, 47/60 if u<0), instead of phi[i,j] with weights 47/60 if u>0 and 9/20 if u<0.
#def fifth_order_diag(config, fields, it, phi):
#    """Fifth-order spatial discretisation - picking out the diagonal elements for the preconditioner."""
    
    #phi_BS_fc = 9./20.*phi  # backward in space (upwind if u>0) flux at face in x direction
    #phi_FS_fc = 47./60.*phi # forward in space (upwind if u<0) flux at face in x direction
    #phi_BS_cf = 9./20.*phi  # backward in space (upwind if v>0) flux at face in y direction
    #phi_FS_cf = 47./60.*phi # forward in space (upwind if v<0) flux at face in y direction

    #flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * phi_BS_fc + np.minimum(0., fields.u[config.store_all_timesteps*it]) * phi_FS_fc # at [i-1/2,j]
    #flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * phi_BS_cf + np.minimum(0., fields.v[config.store_all_timesteps*it]) * phi_FS_cf # at [i,j-1/2]
    
#    flxfc = np.maximum(0., fields.u[config.store_all_timesteps*it]) * 9./20.*phi + np.minimum(0., fields.u[config.store_all_timesteps*it]) * 47./60.*phi # at [i-1/2,j]
#    flxcf = np.maximum(0., fields.v[config.store_all_timesteps*it]) * 9./20.*phi + np.minimum(0., fields.v[config.store_all_timesteps*it]) * 47./60.*phi # at [i,j-1/2]
#
#    return flxfc, flxcf


# Replaces precon_diag_adhimex_func and fifth_order_diag above. It returns the diagonal of the implicit matrix; the Jacobi preconditioner in adhimex() divides by it. Checked (Claude) against np.diag of the matrix assembled from adhimex_matrix_func (periodic and noflux BCs).
def diag_adhimex_fifth(config, fields, it, thetafc, thetacf, alpha):
    """Diagonal of the fifth-order AdHImEx implicit matrix phi - dt*alpha*fluxdiv(fifth_order(phi), thetafc, thetacf), for the Jacobi (diagonal) preconditioner.
    Assumes fifth-order spatial discretisation, so not valid with thirdordermatrix or firstordermatrix."""
    u = fields.u[config.store_all_timesteps*it] # at [i-1/2,j]
    v = fields.v[config.store_all_timesteps*it] # at [i,j-1/2]

    # Weight (times theta) of the cells either side of a face in the fifth-order face value: 9/20 if downwind, 47/60 if upwind (cell sits on LEFT vs RIGHT side of the face)
    wfc_right = thetafc*(9./20.*np.maximum(0., u) + 47./60.*np.minimum(0., u)) # weight of phi[i,j] at [i-1/2,j]
    wfc_left = thetafc*(47./60.*np.maximum(0., u) + 9./20.*np.minimum(0., u)) # weight of phi[i-1,j] at [i-1/2,j]
    wcf_top = thetacf*(9./20.*np.maximum(0., v) + 47./60.*np.minimum(0., v)) # weight of phi[i,j] at [i,j-1/2]
    wcf_bottom = thetacf*(47./60.*np.maximum(0., v) + 9./20.*np.minimum(0., v)) # weight of phi[i,j-1] at [i,j-1/2]

    ## noflux: the ghost cells in fifth_order() copy the wall cell, so the wall-adjacent cell's weight on its interior face is 3/5 (upwind) or 2/5 (downwind) # AW comment: actually I am not sure this is appropriate. According to Claude it reproduces the actual boundary diagonal elements correctly. However, it also doesn't impact the iterations, so it is arguably still prudent to keep out these if statements that would then probably mostly just slow down the code.
    
    #if config.BC_x == 'noflux':
    #    wfc_left[1,:] = thetafc[1,:]*(0.6*np.maximum(0., u[1,:]) + 0.4*np.minimum(0., u[1,:])) # phi[0,j] at [1/2,j]
    #    wfc_right[-1,:] = thetafc[-1,:]*(0.4*np.maximum(0., u[-1,:]) + 0.6*np.minimum(0., u[-1,:])) # phi[nx-1,j] at [nx-3/2,j]
    #if config.BC_y == 'noflux':
    #    wcf_bottom[:,1] = thetacf[:,1]*(0.6*np.maximum(0., v[:,1]) + 0.4*np.minimum(0., v[:,1])) # phi[i,0] at [i,1/2]
    #    wcf_top[:,-1] = thetacf[:,-1]*(0.4*np.maximum(0., v[:,-1]) + 0.6*np.minimum(0., v[:,-1])) # phi[i,ny-1] at [i,ny-3/2]

    # Cell [i,j]: its left/bottom face gives the 'right'/'top' weight; its right/top face (rolled) gives the 'left'/'bottom' weight
    return 1. - config.dt*alpha*((wfc_right - np.roll(wfc_left,-1,0))/fields.dxcc + (wcf_top - np.roll(wcf_bottom,-1,1))/fields.dycc) # at [i,j]


# Five-point coefficients of the first-order (upwind) version of the implicit AdHImEx matrix, for the 'upwind_lu' and 'upwind_sgs' preconditioners in adhimex(). Checked (Claude): the sparse matrix built from them gives the same P phi as adimex_upwind_matrix_func(cEx=alpha) and as adhimex_matrix_func with firstordermatrix, to rounding (periodic and noflux BCs).
def upwind_coeffs_adhimex(config, fields, it, thetafc, thetacf, alpha):
    """Coefficients of the first-order (upwind) matrix P phi = phi - dt*alpha*fluxdiv(first_order(phi), thetafc, thetacf): the implicit AdHImEx matrix with first-order instead of fifth-order fluxes, same theta and alpha.
    (P phi)[i,j] = cc*phi[i,j] + cw*phi[i-1,j] + ce*phi[i+1,j] + cs*phi[i,j-1] + cn*phi[i,j+1], with the neighbours wrapping around as np.roll does in first_order() (for noflux BCs u and v are zero on the walls, so the wrapped weights are zero).
    cc >= 1, the other weights are <= 0 and the volume-weighted column sums are 1 (conservative), so P is an M-matrix and always invertible."""
    u = fields.u[config.store_all_timesteps*it] # at [i-1/2,j]
    v = fields.v[config.store_all_timesteps*it] # at [i,j-1/2]
    tau = config.dt*alpha

    Fp, Fm = thetafc*np.maximum(0., u), thetafc*np.minimum(0., u) # at [i-1/2,j], theta times the positive and negative parts of u
    Gp, Gm = thetacf*np.maximum(0., v), thetacf*np.minimum(0., v) # at [i,j-1/2], theta times the positive and negative parts of v

    cc = 1. + tau*(np.roll(Fp,-1,0) - Fm)/fields.dxcc + tau*(np.roll(Gp,-1,1) - Gm)/fields.dycc # at [i,j], weight of phi[i,j]: outflow through each of its four faces
    cw = -tau*Fp/fields.dxcc # at [i,j], weight of phi[i-1,j]: inflow through [i-1/2,j] (u > 0)
    ce = tau*np.roll(Fm,-1,0)/fields.dxcc # at [i,j], weight of phi[i+1,j]: inflow through [i+1/2,j] (u < 0)
    cs = -tau*Gp/fields.dycc # at [i,j], weight of phi[i,j-1]: inflow through [i,j-1/2] (v > 0)
    cn = tau*np.roll(Gm,-1,1)/fields.dycc # at [i,j], weight of phi[i,j+1]: inflow through [i,j+1/2] (v < 0)

    return cc, cw, ce, cs, cn


# Sparse matrix from the five-point coefficients of upwind_coeffs_adhimex(), for the 'upwind_lu' preconditioner.
def upwind_matrix_sparse(cc, cw, ce, cs, cn):
    """Sparse (CSC) matrix of (P phi)[i,j] = cc*phi[i,j] + cw*phi[i-1,j] + ce*phi[i+1,j] + cs*phi[i,j-1] + cn*phi[i,j+1] (periodic wrap-around). Rows and columns are numbered as in phi.ravel()."""
    nx, ny = np.shape(cc)
    idx = np.arange(nx*ny).reshape(nx, ny) # number of cell [i,j] in phi.ravel(); rolling it as phi is rolled in first_order() gives the number of each neighbour, wrap-around included
    rows = np.tile(idx.ravel(), 5)
    cols = np.concatenate([idx.ravel(), np.roll(idx,1,0).ravel(), np.roll(idx,-1,0).ravel(), np.roll(idx,1,1).ravel(), np.roll(idx,-1,1).ravel()]) # [i,j], [i-1,j], [i+1,j], [i,j-1], [i,j+1]
    vals = np.concatenate([cc.ravel(), cw.ravel(), ce.ravel(), cs.ravel(), cn.ravel()])
    P = sps.csc_matrix((vals, (rows, cols)), shape=(nx*ny, nx*ny)) # repeated (row, column) pairs (only if nx or ny <= 2) are summed
    P.eliminate_zeros() # with upwinding, one of the two weights across each face is zero; if they stay stored, splu fills them in and factorises about 5 times slower
    return P


# Upwind (first-order) preconditioner for the implicit AdHImEx solve, used in adhimex() when config.preconditioner is 'upwind_lu' or 'upwind_sgs'.
def precon_upwind_adhimex(config, fields, it, thetafc, thetacf, alpha):
    """Returns a function r -> z with z = P^-1 r ('upwind_lu') or an approximation of it ('upwind_sgs'), where P is the first-order (upwind) matrix with the same theta and alpha as the implicit matrix (see upwind_coeffs_adhimex()).
    Called once per solve; the returned function is applied in every GMRES iteration.
    'upwind_lu': exact to rounding, by a sparse LU factorisation of P (scipy.sparse.linalg.splu), done here once per solve. P^-1 conserves mass as P does, so GMRES keeps the mass to rounding.
    'upwind_sgs': config.sgs_iterations iterations of symmetric Gauss-Seidel on P z = r, starting from z = 0 (sv.sgs_5point()). Approximate, so (as with 'jacobi') the mass is only kept to about the solver tolerance: changes of 6e-9 to 3e-7 relative in tests with tolerance 1e-6.
    'upwind_sgs_numpy': the same as 'upwind_sgs' without numba (sv.sgs_5point_numpy(), NumPy only, set up here once per solve); same z to rounding error, but slower."""
    coeffs = upwind_coeffs_adhimex(config, fields, it, thetafc, thetacf, alpha)
    if config.preconditioner == 'upwind_lu':
        lu = spla.splu(upwind_matrix_sparse(*coeffs))
        return lambda r: lu.solve(r.ravel()).reshape(r.shape) # at [i,j]
    elif config.preconditioner == 'upwind_sgs':
        return lambda r: sv.sgs_5point(r, *coeffs, config.sgs_iterations) # at [i,j]
    elif config.preconditioner == 'upwind_sgs_numpy': # SGS without numba
        return sv.sgs_5point_numpy(*coeffs, config.sgs_iterations) # function r -> z, at [i,j]
    else:
        raise ValueError(f"precon_upwind_adhimex() is for preconditioner 'upwind_lu', 'upwind_sgs' or 'upwind_sgs_numpy', not '{config.preconditioner}'.")


def adhimex_ncp(config, fields, it, **kwargs):
    """Implement the AdHImEx scheme for the given time step - non-constancy-preserving version"""

    # Set up Butcher tableau
    AEx, AIm, nstages = adhimex_butcher()

    # Calculate the implicitness at each cell face
    implicitness_adhimex(config, fields, it, **kwargs)

    # Time step
    fEx, fIm = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    
    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    field_k = field_prev.copy()
    flxfc_HO, flxcf_HO = np.zeros_like(field_k), np.zeros_like(field_k)

    for ik in range(nstages):
        # Calculate the field at stage k          
        rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx[:ik,:],0,3), AEx[ik,:ik]) + np.dot(np.rollaxis(fIm[:ik,:],0,3), AIm[ik,:ik])) # at [i,j]

        if ik == 4 and np.any(fields.thetacc[config.store_all_timesteps*it]): # 22-12-2025: I think this is necessary for GMRES not breaking down because of existing convergence (when the matrix is full of zeros)
            matrix = partial(adhimex_matrix_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it], alpha=AIm[ik,ik]) # at [i,j]
            solver = getattr(sv, config.solver)
            #field_k = solver(matrix, rhs_k, field_k, no_restarts=200, m=4, tolerance=1e-6)
            guess = field_prev.copy()
            field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-6, it=it)
        else:
            field_k = rhs_k.copy()

        # Calculate the velocity times the fifth-order field approximation at faces
        flxkfc, flxkcf = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]

        fEx[ik,:] = fluxdiv(fields, flxkfc, flxkcf, 1.-fields.thetafc[config.store_all_timesteps*it], 1.-fields.thetacf[config.store_all_timesteps*it])
        fIm[ik,:] = fluxdiv(fields, flxkfc, flxkcf, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it])

        # Accumulate the flux contributions from the stages (needed for FCT)
        flxfc_HO += AEx[-1,ik]*(1 - fields.thetafc[config.store_all_timesteps*it])*flxkfc + AIm[-1,ik]*fields.thetafc[config.store_all_timesteps*it]*flxkfc # at [i-1/2,j]
        flxcf_HO += AEx[-1,ik]*(1 - fields.thetacf[config.store_all_timesteps*it])*flxkcf + AIm[-1,ik]*fields.thetacf[config.store_all_timesteps*it]*flxkcf # at [i,j-1/2]

    # Implement FCT if required
    if config.FCT_2pass:
        fields.tracer[config.store_all_timesteps*it+1] = lim.FCT_2pass(config, fields, it, flxfc_HO, flxcf_HO)     
    elif config.FCT:
        fields.tracer[config.store_all_timesteps*it+1] = lim.FCT(config, fields, it, flxfc_HO, flxcf_HO)
    else:     
        fields.tracer[config.store_all_timesteps*it+1] = field_k.copy()


def adhimex(config, fields, it, iterations_convergence=np.zeros(10), **kwargs):
    """Implement the AdHImEx scheme for the given time step - constancy-preserving version"""

    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    # Set up Butcher tableau
    AEx, AIm, nstages = adhimex_butcher()

    # Calculate the implicitness at each cell face
    implicitness_adhimex(config, fields, it, **kwargs)
    
    # Time step
    fEx_c, fIm_c = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    fEx_f, fIm_f = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    field_k = field_prev.copy()
    flxfc_HO, flxcf_HO = np.zeros_like(field_k), np.zeros_like(field_k)

    for ik in range(nstages):
        # Calculate the field at stage k      
        if ik == 1 or ik == 2 : # use the constancy-preserving fluxes (necessary only for ik = 1 and 2, could also use it for the first four(/five but then would need to do a conservative step afterwards, and I would need to change the preconditioners as well as they are approximating a different matrix with different elements) stages)
            rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx_c[:ik,:],0,3), AEx[ik,:ik]) + np.dot(np.rollaxis(fIm_c[:ik,:],0,3), AIm[ik,:ik])) # at [i,j]
        else: 
            rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx_f[:ik,:],0,3), AEx[ik,:ik]) + np.dot(np.rollaxis(fIm_f[:ik,:],0,3), AIm[ik,:ik])) # at [i,j]

        if ik == 4 and np.any(fields.thetacc[config.store_all_timesteps*it]): # 22-12-2025: I think this is necessary for GMRES not breaking down because of existing convergence (when the matrix is full of zeros)
            matrix = partial(adhimex_matrix_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it], alpha=AIm[ik,ik]) # at [i,j]
            solver = getattr(sv, config.solver)
            guess = field_prev.copy() #field_k.copy()
            #guess = field_prev.copy() #rhs_k.copy() #field_k.copy() 
            #guess = rhs_k.copy() #field_k.copy()
            #print('guess norm: ', np.linalg.norm(guess))
            #guess = field_prev.copy()
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=10, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it) #(standard), default 1e-6
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=100, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it, precon_diag=precon_diag_adhimex) #(standard), default 1e-6
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it, precon_diag=precon_diag_adhimex) #(standard), default 1e-6 
            # Calling the preconditioner if required
            if config.preconditioner == 'none': # no preconditioner
                field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it)
            else:
                if config.preconditioner == 'jacobi': 
                    #precon_diag_adhimex = partial(precon_diag_adhimex_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it], alpha=AIm[ik,ik]) # at [i,j] # Commented out (precon_diag_adhimex_func is commented out above), replaced by the two lines below
                    diag_A = diag_adhimex_fifth(config, fields, it, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it], AIm[ik,ik]) # at [i,j] # diagonal of the implicit matrix, computed once per solve
                    precon_adhimex = lambda r: r/diag_A # at [i,j] # Jacobi preconditioner, returns diag(A)^-1 r
                elif config.preconditioner in ['upwind_lu', 'upwind_sgs', 'upwind_sgs_numpy']: # First-order (upwind) preconditioner
                    precon_adhimex = precon_upwind_adhimex(config, fields, it, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it], AIm[ik,ik]) # at [i,j]
                else: 
                    raise ValueError(f"adhimex(): config.preconditioner must be 'none', 'jacobi', 'upwind_lu', 'upwind_sgs' or 'upwind_sgs_numpy', not '{config.preconditioner}'.")
                field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it, precon=precon_adhimex) #(standard), default 1e-6
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it) #(standard), default 1e-6
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-5, iterations_convergence=iterations_convergence, it=it)
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-7, iterations_convergence=iterations_convergence, it=it)
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-15, iterations_convergence=iterations_convergence, it=it)
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=20, tolerance=1e-6, iterations_convergence=iterations_convergence, it=it)
            #field_k = solver(matrix, rhs_k, guess, no_restarts=1, m=1, tolerance=1e-6, iterations_convergence=iterations_convergence, it=it)
            #print('new field norm', np.linalg.norm(field_k))
            #print()
        else:
            field_k = rhs_k.copy()

        # Calculate the velocity times the fifth-order field approximation at faces
        if config.adhimex_cubicIm:
            flxkfc_Ex, flxkcf_Ex = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
            flxkfc_Im, flxkcf_Im = third_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        elif config.adhimex_upwindIm:
            flxkfc_Ex, flxkcf_Ex = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
            flxkfc_Im, flxkcf_Im = first_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        else:
            flxkfc_Ex, flxkcf_Ex = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
            flxkfc_Im, flxkcf_Im = flxkfc_Ex.copy(), flxkcf_Ex.copy() # at [i-1/2,j] and [i,j-1/2]

        fEx_c[ik,:] = (1.-fields.thetacc[config.store_all_timesteps*it])*fluxdiv(fields, flxkfc_Ex, flxkcf_Ex, 1., 1.)
        fIm_c[ik,:] = fields.thetacc[config.store_all_timesteps*it]*fluxdiv(fields, flxkfc_Im, flxkcf_Im, 1., 1.)
        fEx_f[ik,:] = fluxdiv(fields, flxkfc_Ex, flxkcf_Ex, 1.-fields.thetafc[config.store_all_timesteps*it], 1.-fields.thetacf[config.store_all_timesteps*it])
        fIm_f[ik,:] = fluxdiv(fields, flxkfc_Im, flxkcf_Im, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it])    
        
        # Accumulate the flux contributions from the stages (needed for FCT)
        flxfc_HO += AEx[-1,ik]*(1 - fields.thetafc[config.store_all_timesteps*it])*flxkfc_Ex + AIm[-1,ik]*fields.thetafc[config.store_all_timesteps*it]*flxkfc_Im # at [i-1/2,j]
        flxcf_HO += AEx[-1,ik]*(1 - fields.thetacf[config.store_all_timesteps*it])*flxkcf_Ex + AIm[-1,ik]*fields.thetacf[config.store_all_timesteps*it]*flxkcf_Im # at [i,j-1/2]

    # Implement FCT if required
    if config.BC_x == 'periodic' and config.BC_y == 'periodic': # to avoid having to implement boundaries for Hadley nonperiodic BC. Not planning to implement FCT results for this for now (22-03-2026)
        if config.FCT_2pass:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT_2pass(config, fields, it, flxfc_HO, flxcf_HO)     
        elif config.FCT:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT(config, fields, it, flxfc_HO, flxcf_HO)
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
    else:     
        if config.FCT_2pass or config.FCT:
            raise ValueError('FCT is not implemented for periodic BCs.')
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
    #print(fields.tracer[config.store_all_timesteps*it+1,:,10])
    #print(fields.tracer[config.store_all_timesteps*it+1,10,:])
    #print(fields.tracer[config.store_all_timesteps*it+1,10,:] - np.roll(fields.tracer[config.store_all_timesteps*it+1,10,:],-1,0))
    #plt.contourf(fields.xcc, fields.ycc, fields.tracer[config.store_all_timesteps*it+1])
    #plt.colorbar()
    #plt.show()


################# ADLIMHEX SCHEME #################


def calculate_alpha_beta_adlimhex(config, fields, it, **kwargs):
    """Calculate Courant numbers at cell centers and implicitness at cell centers and faces for AdHImEx scheme. Assumes nondivergent winds, and that dy is constant in x and dx is constant in y"""

    sum_abs_velarea = (abs(fields.u[config.store_all_timesteps*it]) + abs(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*fields.dycc + (abs(fields.v[config.store_all_timesteps*it]) + abs(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*fields.dxcc # at [i,j]
    fields.Ccc[config.store_all_timesteps*it] = 0.5*config.dt*sum_abs_velarea/(fields.dxcc*fields.dycc) # at [i,j] (always nonnegative) # see Weller et al 2023 for definition
    #print('Ccc:', fields.Ccc[config.store_all_timesteps*it,0,0])
    
    Cfc = np.maximum(fields.Ccc[config.store_all_timesteps*it], np.roll(fields.Ccc[config.store_all_timesteps*it],1,0)) # at [i-1/2, j], different definition than the one used for AdHImEx
    Ccf = np.maximum(fields.Ccc[config.store_all_timesteps*it], np.roll(fields.Ccc[config.store_all_timesteps*it],1,1)) # at [i, j-1/2], different definition than the one used for AdHImEx

    alphafc, alphacf = np.maximum(0.5, 1. - 1./Cfc), np.maximum(0.5, 1. - 1./Ccf) # at [i-1/2,j] and [i,j-1/2] # see Weller et al 2026 for definition

    if config.adlimhex_RK == 'RK3':
        betafc, betacf = 0.43*(1. - 1./(1. + np.maximum(Cfc - 1.6, 0.))), 0.43*(1. - 1./(1. + np.maximum(Ccf - 1.6, 0.))) # at [i-1/2,j] and [i,j-1/2] # see Weller et al 2026 for definition 
    elif config.adlimhex_RK == 'RK4':
        betafc, betacf = 0.45*(1. - 1./(1. + 13./15.*np.maximum(Cfc - 1.7, 0.))), 0.45*(1. - 1./(1. + 13./15.*np.maximum(Ccf - 1.7, 0.))) # at [i-1/2,j] and [i,j-1/2] # see Weller et al 2026 for definition 

    return alphafc, alphacf, betafc, betacf


def adlimhex_butcher(config):
    """Sets up AdLImHEx explicit Butcher tableau"""

    # Butcher tableau for explicit part 
    if config.adlimhex_RK == 'RK3':
        AEx = np.array([[0., 0., 0., 0.],[1., 0., 0., 0.],[0.25, 0.25, 0., 0.],[1/6, 1/6, 2/3, 0.]])
        cEx = np.array([0., 1., 0.5, 1.])
    elif config.adlimhex_RK == 'RK4':
        AEx = np.array([[0., 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0., 0.5, 0., 0., 0.],[0., 0., 1., 0., 0.],[1/6, 1/3, 1/3, 1/6, 0.]])
        cEx = np.array([0., 0.5, 0.5, 1., 1.])
    else: 
        raise ValueError('AdLImHEx: Invalid time integration scheme (Butcher tableau).')

    nstages = np.shape(AEx)[1]

    return AEx, cEx, nstages


def adlimhex(config, fields, it, iterations_convergence=np.zeros(10), **kwargs):
    """Implement the AdLImHex scheme for the given time step, by default with RK4 in time"""

    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    # Set up Butcher tableau
    AEx, cEx, nstages = adlimhex_butcher(config)

    # Calculate the alpha and beta at each cell face
    alphafc, alphacf, betafc, betacf = calculate_alpha_beta_adlimhex(config, fields, it, **kwargs)

    # Time step
    fEx_L, fEx_HC = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    field_k = field_prev.copy()
    flxfc_HO, flxcf_HO = np.zeros_like(field_k), np.zeros_like(field_k)

    #L_fieldnfc, L_fieldncf = first_order(config, fields, it, field_prev)
    L_1malpha_beta_fieldn = fluxdiv(fields, *first_order(config, fields, it, field_prev), (1.-alphafc)*betafc, (1.-alphacf)*betacf) # at [i,j]

    for ik in range(nstages):
        # Calculate the field at stage k      
        rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx_L[:ik,:],0,3) + np.rollaxis(fEx_HC[:ik,:],0,3), AEx[ik,:ik]) + cEx[ik]*L_1malpha_beta_fieldn) # at [i,j]

        if ik != 0 and (np.any(betafc) and np.any(betacf)): # necessary for GMRES not breaking down because of existing convergence (when the matrix is full of zeros)
            matrix = partial(adimex_upwind_matrix_func, config=config, fields=fields, it=it, thetafc=alphafc*betafc, thetacf=alphacf*betacf, cEx=cEx[ik]) # at [i,j]
            solver = getattr(sv, config.solver)
            guess = field_prev.copy() 
            field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=iterations_convergence, it=it)
        else:
            field_k = rhs_k.copy()

        # Calculate the velocity times the field approximation at faces
        if config.adlimhex_RK == 'RK3': # goes with cubic in space
            flxkfc_HC, flxkcf_HC = third_order_corr(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        elif config.adlimhex_RK == 'RK4': # goes with fifth-order in space
            flxkfc_HC, flxkcf_HC = fifth_order_corr(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        flxkfc_L, flxkcf_L = first_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]

        fEx_L[ik,:] = fluxdiv(fields, flxkfc_L, flxkcf_L, 1.-betafc, 1.-betacf)
        fEx_HC[ik,:] = fluxdiv(fields, flxkfc_HC, flxkcf_HC, 1., 1.)
        
        # Accumulate the flux contributions from the stages (needed for FCT) # currently commented out because it is AdHImEx version.
        #flxfc_HO += AEx[-1,ik]*(1 - fields.thetafc[config.store_all_timesteps*it])*flxkfc + AIm[-1,ik]*fields.thetafc[config.store_all_timesteps*it]*flxkfc # at [i-1/2,j]
        #flxcf_HO += AEx[-1,ik]*(1 - fields.thetacf[config.store_all_timesteps*it])*flxkcf + AIm[-1,ik]*fields.thetacf[config.store_all_timesteps*it]*flxkcf # at [i,j-1/2]

    # Implement FCT if required # not up-to-date for AdLImHEx (flxfc_HO and flxcf_HO are not calculated for AdLImHEx, but they are needed for FCT)
    if config.BC_x == 'periodic' and config.BC_y == 'periodic': # to avoid having to implement boundaries for Hadley nonperiodic BC. Not planning to implement FCT results for this for now (22-03-2026)
        if config.FCT_2pass:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT_2pass(config, fields, it, flxfc_HO, flxcf_HO)     
        elif config.FCT:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT(config, fields, it, flxfc_HO, flxcf_HO)
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
    else:     
        if config.FCT_2pass or config.FCT:
            raise ValueError('FCT is not implemented for periodic BCs.')
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 


################# RK4CN quinticEx-cubicIm SCHEME #################

def RK4CN_butcher():
    """Sets up RK4CN Butcher tableau"""

    # Butcher tableau for explicit part: RK4
    AEx = np.array([[0., 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0., 0.5, 0., 0., 0.],[0., 0., 1., 0., 0.],[1/6, 1/3, 1/3, 1/6, 0.]])

    # Butcher tableau for implicit part: CN 
    AIm = np.array([[0., 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0.5, 0., 0., 0., 0.],[0.5, 0., 0., 0.5, 0.],[0.5, 0., 0., 0.5, 0.]])

    nstages = np.shape(AIm)[1]

    return AEx, AIm, nstages


def implicitness_RK4CN_5Ex3Im(config, fields, it, **kwargs):
    """Calculate Courant numbers at cell centers and implicitness at cell centers and faces for AdHImEx scheme. Assumes nondivergent winds, and that dy is constant in x and dx is constant in y"""

    sum_abs_velarea = (abs(fields.u[config.store_all_timesteps*it]) + abs(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*fields.dycc + (abs(fields.v[config.store_all_timesteps*it]) + abs(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*fields.dxcc # at [i,j]
    fields.Ccc[config.store_all_timesteps*it] = 0.5*config.dt*sum_abs_velarea/(fields.dxcc*fields.dycc) # at [i,j] (always nonnegative) # see Weller et al 2023 for definition

    if config.theta_anisotropic: # anisotropic implicitness (different in x and y directions)
        n_out_c = np.sum(np.array([fields.u[config.store_all_timesteps*it] < -1e-16, np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 1e-16, fields.v[config.store_all_timesteps*it] < -1e-16, np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 1e-16]), axis=0) # at [i,j]

        Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]
        # Calculating Courant number times number of outward facing cells for the upwind cell of a certain fc or cf face
        noutc_Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*np.roll(n_out_c,1,0)*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*n_out_c*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        noutc_Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*np.roll(n_out_c,1,1)*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*n_out_c*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]

        #fields.thetafc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Cfc - 1.4)) # at [i-1/2,j] 
        fields.thetafc[config.store_all_timesteps*it] = np.where(noutc_Cfc < 1.2, 0., np.minimum(1., np.maximum(0., 1.27 - 1./(1. + 0.6*(noutc_Cfc - 1.62)))))  # at [i-1/2,j] 
        
        #fields.thetacf[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Ccf - 1.4)) # at [i,j-1/2]
        fields.thetacf[config.store_all_timesteps*it] = np.where(noutc_Ccf < 1.2, 0., np.minimum(1., np.maximum(0., 1.27 - 1./(1. + 0.6*(noutc_Ccf - 1.62))))) # at [i,j-1/2]

        #fields.thetacc[config.store_all_timesteps*it] = np.maximum.reduce([fields.thetafc[config.store_all_timesteps*it], np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0), fields.thetacf[config.store_all_timesteps*it], np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1)]) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        #fields.thetacc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., fields.Ccc[config.store_all_timesteps*it] - 1.4)) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        fields.thetacc[config.store_all_timesteps*it] = np.where(fields.Ccc[config.store_all_timesteps*it] < 1.2, 0., np.minimum(1., np.maximum(0., 1.27 - 1./(1. + 0.6*(fields.Ccc[config.store_all_timesteps*it] - 1.62))))) # at [i,j] # I could probably do a better job on this definition, it is currently just copying the amplification factor theta definition from AdHImEx paper code main branch 10-10-2026

        # Potentially reducing thetafc and thetacf while still retaining positivity.
        if config.adjust_theta: # does this need be be adapted for divergent velocities?
            for it_adjust in range(3): # four faces so three iterations should be enough to converge (nothing should happen if all faces explicit nor if all faces implicit)
                # Calculate the room to remove implicitness
                a_c = 1.27 + np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*(1. - fields.thetafc[config.store_all_timesteps*it])*Cfc - np.maximum(0., np.sign(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*(1. - np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0))*np.roll(Cfc,-1,0) + np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*(1. - fields.thetacf[config.store_all_timesteps*it])*Ccf - np.maximum(0., np.sign(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*(1. - np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1))*np.roll(Ccf,-1,1) # at [i,j]

                # Calculate number of outward facing implicit cells
                n_im_out_c = np.sum(np.array([ (fields.u[config.store_all_timesteps*it] < 0.)*(fields.thetafc[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 0.)*(np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) > 1e-14), (fields.v[config.store_all_timesteps*it] < 0.)*(fields.thetacf[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 0.)*(np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) > 1e-14) ]), axis=0) # at [i,j] # I can maybe adjust the 1e-14 to 0.?

                # Adjusting thetafc and thetacf
                fields.thetafc[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetafc[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Cfc > 0., n_im_out_c*Cfc, np.inf) + np.maximum(0., np.sign(fields.u[config.store_all_timesteps*it]))*np.roll(a_c,1,0)/np.where(np.roll(n_im_out_c,1,0)*Cfc > 0., np.roll(n_im_out_c,1,0)*Cfc, np.inf), 1.)
                fields.thetacf[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetacf[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Ccf > 0., n_im_out_c*Ccf, np.inf) + np.maximum(0., np.sign(fields.v[config.store_all_timesteps*it]))*np.roll(a_c,1,1)/np.where(np.roll(n_im_out_c,1,1)*Ccf > 0., np.roll(n_im_out_c,1,1)*Ccf, np.inf), 1.)
    else:
        fields.thetacc[config.store_all_timesteps*it] = np.where(fields.Ccc[config.store_all_timesteps*it] < 1.2, 0., np.minimum(1., np.maximum(0., 1.27 - 1./(1. + 0.6*(fields.Ccc[config.store_all_timesteps*it] - 1.62))))) # at [i,j] # I could probably do a better job on this definition, it is currently just copying the amplification factor theta definition from AdHImEx paper code main branch 10-10-2026
        fields.thetafc[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,0)) # at [i-1/2,j]
        fields.thetacf[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,1)) # at [i,j-1/2]

    if config.BC_x == 'periodic':
        fields.dthetafc[config.store_all_timesteps*it] = np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) - fields.thetafc[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetafc[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetafc[config.store_all_timesteps*it]), -1.)
    if config.BC_y == 'periodic':
        fields.dthetacf[config.store_all_timesteps*it] = np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) - fields.thetacf[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetacf[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetacf[config.store_all_timesteps*it]), -1.)


def RK4CN_5Ex3Im(config, fields, it, iterations_convergence=np.zeros(10), **kwargs):
    """Implement the AdImEx RK4CN quinticEx-cubicIm scheme for the given time step"""
    
    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    # Set up Butcher tableau
    AEx, AIm, nstages = RK4CN_butcher()

    # Calculate the implicitness at each cell face
    implicitness_RK4CN_5Ex3Im(config, fields, it, **kwargs)
    
    # Time step
    fEx_c, fIm_c = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    fEx_f, fIm_f = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    field_k = field_prev.copy()
    flxfc_HO, flxcf_HO = np.zeros_like(field_k), np.zeros_like(field_k)

    for ik in range(nstages):
        # Calculate the field at stage k      
        rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx_f[:ik,:],0,3), AEx[ik,:ik]) + np.dot(np.rollaxis(fIm_f[:ik,:],0,3), AIm[ik,:ik])) # at [i,j]

        if ik == 3 and np.any(fields.thetacc[config.store_all_timesteps*it]): # 22-12-2025: I think this is necessary for GMRES not breaking down because of existing convergence (when the matrix is full of zeros)
            matrix = partial(adhimex_matrix_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it], alpha=AIm[ik,ik]) # at [i,j]
            solver = getattr(sv, config.solver)
            guess = field_prev.copy() # might need to be a different guess for this scheme to ensure exact constancy
            field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it)
            #field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=1e-16, iterations_convergence=iterations_convergence, it=it)
        else:
            field_k = rhs_k.copy()

        # Calculate the velocity times the fifth-order field approximation at faces
        flxkfc_5Ex, flxkcf_5Ex = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        flxkfc_3Im, flxkcf_3Im = third_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]

        fEx_c[ik,:] = (1.-fields.thetacc[config.store_all_timesteps*it])*fluxdiv(fields, flxkfc_5Ex, flxkcf_5Ex, 1., 1.)
        fIm_c[ik,:] = fields.thetacc[config.store_all_timesteps*it]*fluxdiv(fields, flxkfc_3Im, flxkcf_3Im, 1., 1.)
        fEx_f[ik,:] = fluxdiv(fields, flxkfc_5Ex, flxkcf_5Ex, 1.-fields.thetafc[config.store_all_timesteps*it], 1.-fields.thetacf[config.store_all_timesteps*it])
        fIm_f[ik,:] = fluxdiv(fields, flxkfc_3Im, flxkcf_3Im, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it])    
        
        # Accumulate the flux contributions from the stages (needed for FCT)
        flxfc_HO += AEx[-1,ik]*(1 - fields.thetafc[config.store_all_timesteps*it])*flxkfc_5Ex + AIm[-1,ik]*fields.thetafc[config.store_all_timesteps*it]*flxkfc_3Im # at [i-1/2,j]
        flxcf_HO += AEx[-1,ik]*(1 - fields.thetacf[config.store_all_timesteps*it])*flxkcf_5Ex + AIm[-1,ik]*fields.thetacf[config.store_all_timesteps*it]*flxkcf_3Im # at [i,j-1/2]

    # Implement FCT if required
    if config.BC_x == 'periodic' and config.BC_y == 'periodic': # to avoid having to implement boundaries for Hadley nonperiodic BC. Not planning to implement FCT results for this for now (22-03-2026)
        if config.FCT_2pass:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT_2pass(config, fields, it, flxfc_HO, flxcf_HO)     
        elif config.FCT:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT(config, fields, it, flxfc_HO, flxcf_HO)
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
    else:     
        if config.FCT_2pass or config.FCT:
            raise ValueError('FCT is not implemented for periodic BCs.')
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 


################# RK438PR2 quinticEx-cubicIm SCHEME #################

def RK438PR2_butcher():
    """Sets up RK438PR2 Butcher tableau"""

    # Butcher tableau for explicit part: RK4
    AEx = np.array([[0., 0., 0., 0., 0.],[1/3, 0., 0., 0., 0.],[-1/3, 1., 0., 0., 0.],[1., -1., 1., 0., 0.],[1/8, 3/8, 3/8, 1/8, 0.]])

    # Butcher tableau for implicit part: CN 
    AIm = np.array([[0., 0., 0., 0., 0.],[0., 1/3, 0., 0., 0.],[0., 1/3, 1/3, 0., 0.],[0., 0.5, 0.5, 0., 0.],[0., 0.5, 0.5, 0., 0.]])

    nstages = np.shape(AIm)[1]

    return AEx, AIm, nstages


def implicitness_RK438PR2_5Ex3Im(config, fields, it, **kwargs):
    """Calculate Courant numbers at cell centers and implicitness at cell centers and faces for AdHImEx scheme. Assumes nondivergent winds, and that dy is constant in x and dx is constant in y"""

    sum_abs_velarea = (abs(fields.u[config.store_all_timesteps*it]) + abs(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*fields.dycc + (abs(fields.v[config.store_all_timesteps*it]) + abs(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*fields.dxcc # at [i,j]
    fields.Ccc[config.store_all_timesteps*it] = 0.5*config.dt*sum_abs_velarea/(fields.dxcc*fields.dycc) # at [i,j] (always nonnegative) # see Weller et al 2023 for definition

    if config.theta_anisotropic: # anisotropic implicitness (different in x and y directions)
        n_out_c = np.sum(np.array([fields.u[config.store_all_timesteps*it] < -1e-16, np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 1e-16, fields.v[config.store_all_timesteps*it] < -1e-16, np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 1e-16]), axis=0) # at [i,j]

        Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]
        # Calculating Courant number times number of outward facing cells for the upwind cell of a certain fc or cf face
        noutc_Cfc = config.dt*(0.5*(fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*np.roll(n_out_c,1,0)*fields.dycc/(np.roll(fields.dxcc,1,0)*fields.dycc) + 0.5*(-fields.u[config.store_all_timesteps*it] + abs(fields.u[config.store_all_timesteps*it]))*n_out_c*fields.dycc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i-1/2,j] 
        noutc_Ccf = config.dt*(0.5*(fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*np.roll(n_out_c,1,1)*fields.dxcc/(fields.dxcc*np.roll(fields.dycc,1,1)) + 0.5*(-fields.v[config.store_all_timesteps*it] + abs(fields.v[config.store_all_timesteps*it]))*n_out_c*fields.dxcc/(fields.dxcc*fields.dycc)) # assumes an orthogonal grid (dyfc = dycc etc). #  always positive # at [i,j-1/2]

        #fields.thetafc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Cfc - 1.4)) # at [i-1/2,j] 
        fields.thetafc[config.store_all_timesteps*it] = np.where(noutc_Cfc < 1.5, 0., np.minimum(1., np.maximum(0., 1.015 - 1./(1. + 1.2*(noutc_Cfc - 1.7)))))   # at [i-1/2,j] 

        #fields.thetacf[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., noutc_Ccf - 1.4)) # at [i,j-1/2]
        fields.thetacf[config.store_all_timesteps*it] = np.where(noutc_Ccf < 1.5, 0., np.minimum(1., np.maximum(0., 1.015 - 1./(1. + 1.2*(noutc_Ccf - 1.7)))))  # at [i,j-1/2]

        #fields.thetacc[config.store_all_timesteps*it] = np.maximum.reduce([fields.thetafc[config.store_all_timesteps*it], np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0), fields.thetacf[config.store_all_timesteps*it], np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1)]) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        #fields.thetacc[config.store_all_timesteps*it] = 1. - 1./(1. + 0.7*np.maximum(0., fields.Ccc[config.store_all_timesteps*it] - 1.4)) # at [i,j] # Needed to activate the matrix solve + for the fEx_c and fIm_c parts needed for constancy. This works, it seems to be stable for uniform uv and hadley and swift nondiv cases. 
        fields.thetacc[config.store_all_timesteps*it] = np.where(fields.Ccc[config.store_all_timesteps*it] < 1.5, 0., np.minimum(1., np.maximum(0., 1.015 - 1./(1. + 1.2*(fields.Ccc[config.store_all_timesteps*it] - 1.7))))) # at [i,j] # copying the amplification factor theta definition from AdHImEx paper code main branch 10-10-2026

        # Potentially reducing thetafc and thetacf while still retaining positivity.
        if config.adjust_theta: # does this need be be adapted for divergent velocities?
            for it_adjust in range(3): # four faces so three iterations should be enough to converge (nothing should happen if all faces explicit nor if all faces implicit)
                # Calculate the room to remove implicitness
                a_c = 1.015 + np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*(1. - fields.thetafc[config.store_all_timesteps*it])*Cfc - np.maximum(0., np.sign(np.roll(fields.u[config.store_all_timesteps*it],-1,0)))*(1. - np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0))*np.roll(Cfc,-1,0) + np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*(1. - fields.thetacf[config.store_all_timesteps*it])*Ccf - np.maximum(0., np.sign(np.roll(fields.v[config.store_all_timesteps*it],-1,1)))*(1. - np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1))*np.roll(Ccf,-1,1) # at [i,j]

                # Calculate number of outward facing implicit cells
                n_im_out_c = np.sum(np.array([ (fields.u[config.store_all_timesteps*it] < 0.)*(fields.thetafc[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.u[config.store_all_timesteps*it],-1,0) > 0.)*(np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) > 1e-14), (fields.v[config.store_all_timesteps*it] < 0.)*(fields.thetacf[config.store_all_timesteps*it] > 1e-14), (np.roll(fields.v[config.store_all_timesteps*it],-1,1) > 0.)*(np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) > 1e-14) ]), axis=0) # at [i,j] # I can maybe adjust the 1e-14 to 0.?

                # Adjusting thetafc and thetacf
                fields.thetafc[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetafc[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.u[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Cfc > 0., n_im_out_c*Cfc, np.inf) + np.maximum(0., np.sign(fields.u[config.store_all_timesteps*it]))*np.roll(a_c,1,0)/np.where(np.roll(n_im_out_c,1,0)*Cfc > 0., np.roll(n_im_out_c,1,0)*Cfc, np.inf), 1.)
                fields.thetacf[config.store_all_timesteps*it] = 1. - np.minimum(1. - fields.thetacf[config.store_all_timesteps*it] - np.minimum(0., np.sign(fields.v[config.store_all_timesteps*it]))*a_c/np.where(n_im_out_c*Ccf > 0., n_im_out_c*Ccf, np.inf) + np.maximum(0., np.sign(fields.v[config.store_all_timesteps*it]))*np.roll(a_c,1,1)/np.where(np.roll(n_im_out_c,1,1)*Ccf > 0., np.roll(n_im_out_c,1,1)*Ccf, np.inf), 1.)
    else:
        fields.thetacc[config.store_all_timesteps*it] = np.where(fields.Ccc[config.store_all_timesteps*it] < 1.5, 0., np.minimum(1., np.maximum(0., 1.015 - 1./(1. + 1.2*(fields.Ccc[config.store_all_timesteps*it] - 1.7))))) # at [i,j] # copying the amplification factor theta definition from AdHImEx paper code main branch 10-10-2026
        fields.thetafc[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,0)) # at [i-1/2,j]
        fields.thetacf[config.store_all_timesteps*it] = np.maximum(fields.thetacc[config.store_all_timesteps*it], np.roll(fields.thetacc[config.store_all_timesteps*it],1,1)) # at [i,j-1/2]
    
    if config.BC_x == 'periodic':
        fields.dthetafc[config.store_all_timesteps*it] = np.roll(fields.thetafc[config.store_all_timesteps*it],-1,0) - fields.thetafc[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetafc[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetafc[config.store_all_timesteps*it]), -1.)
    if config.BC_y == 'periodic':
        fields.dthetacf[config.store_all_timesteps*it] = np.roll(fields.thetacf[config.store_all_timesteps*it],-1,1) - fields.thetacf[config.store_all_timesteps*it] # at [i,j]
    else: # doesn't work properly for nonperiodic BC
        fields.dthetacf[config.store_all_timesteps*it] = np.full(np.shape(fields.dthetacf[config.store_all_timesteps*it]), -1.)


def RK438PR2_5Ex3Im(config, fields, it, iterations_convergence=np.zeros(10), **kwargs):
    """Implement the AdImEx RK438PR2 quinticEx-cubicIm scheme for the given time step"""

    it_prev = config.store_all_timesteps*it + 1 - config.store_all_timesteps
    field_prev = fields.tracer[it_prev].copy()

    # Set up Butcher tableau
    AEx, AIm, nstages = RK438PR2_butcher()

    # Calculate the implicitness at each cell face
    implicitness_RK438PR2_5Ex3Im(config, fields, it, **kwargs)
    
    # Time step
    fEx_c, fIm_c = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    fEx_f, fIm_f = np.zeros((nstages+1, *np.shape(fields.tracer)[1:])), np.zeros((nstages+1, *np.shape(fields.tracer)[1:]))
    field_k = field_prev.copy()
    flxfc_HO, flxcf_HO = np.zeros_like(field_k), np.zeros_like(field_k)

    for ik in range(nstages):
        # Calculate the field at stage k      
        rhs_k = field_prev + config.dt*(np.dot(np.rollaxis(fEx_f[:ik,:],0,3), AEx[ik,:ik]) + np.dot(np.rollaxis(fIm_f[:ik,:],0,3), AIm[ik,:ik])) # at [i,j]

        if (ik == 1 or ik == 2) and np.any(fields.thetacc[config.store_all_timesteps*it]): # 22-12-2025: I think this is necessary for GMRES not breaking down because of existing convergence (when the matrix is full of zeros)
            matrix = partial(adhimex_matrix_func, config=config, fields=fields, it=it, thetafc=fields.thetafc[config.store_all_timesteps*it], thetacf=fields.thetacf[config.store_all_timesteps*it], alpha=AIm[ik,ik]) # at [i,j]
            solver = getattr(sv, config.solver)
            guess = field_prev.copy() # might need to be a different guess for this scheme to ensure exact constancy
            field_k = solver(matrix, rhs_k, guess, no_restarts=200, m=4, tolerance=config.tolerance_solver_scheme, iterations_convergence=iterations_convergence, it=it)
        else:
            field_k = rhs_k.copy()

        # Calculate the velocity times the fifth-order field approximation at faces
        flxkfc_5Ex, flxkcf_5Ex = fifth_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]
        flxkfc_3Im, flxkcf_3Im = third_order(config, fields, it, field_k) # at [i-1/2,j] and [i,j-1/2]

        fEx_c[ik,:] = (1.-fields.thetacc[config.store_all_timesteps*it])*fluxdiv(fields, flxkfc_5Ex, flxkcf_5Ex, 1., 1.)
        fIm_c[ik,:] = fields.thetacc[config.store_all_timesteps*it]*fluxdiv(fields, flxkfc_3Im, flxkcf_3Im, 1., 1.)
        fEx_f[ik,:] = fluxdiv(fields, flxkfc_5Ex, flxkcf_5Ex, 1.-fields.thetafc[config.store_all_timesteps*it], 1.-fields.thetacf[config.store_all_timesteps*it])
        fIm_f[ik,:] = fluxdiv(fields, flxkfc_3Im, flxkcf_3Im, fields.thetafc[config.store_all_timesteps*it], fields.thetacf[config.store_all_timesteps*it])    
        
        # Accumulate the flux contributions from the stages (needed for FCT)
        flxfc_HO += AEx[-1,ik]*(1 - fields.thetafc[config.store_all_timesteps*it])*flxkfc_5Ex + AIm[-1,ik]*fields.thetafc[config.store_all_timesteps*it]*flxkfc_3Im # at [i-1/2,j]
        flxcf_HO += AEx[-1,ik]*(1 - fields.thetacf[config.store_all_timesteps*it])*flxkcf_5Ex + AIm[-1,ik]*fields.thetacf[config.store_all_timesteps*it]*flxkcf_3Im # at [i,j-1/2]

    # Implement FCT if required
    if config.BC_x == 'periodic' and config.BC_y == 'periodic': # to avoid having to implement boundaries for Hadley nonperiodic BC. Not planning to implement FCT results for this for now (22-03-2026)
        if config.FCT_2pass:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT_2pass(config, fields, it, flxfc_HO, flxcf_HO)     
        elif config.FCT:
            fields.tracer[config.store_all_timesteps*it+1] = lim.FCT(config, fields, it, flxfc_HO, flxcf_HO)
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
    else:     
        if config.FCT_2pass or config.FCT:
            raise ValueError('FCT is not implemented for periodic BCs.')
        else:
            fields.tracer[config.store_all_timesteps*it+1] = field_k.copy() 
