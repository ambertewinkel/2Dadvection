import numpy as np
import logging
import warnings
from scipy.sparse.linalg import gmres as spla_gmres
from scipy.sparse.linalg import LinearOperator
from numba import njit # compiled sweeps for the symmetric Gauss-Seidel preconditioner sgs_5point() below
from src.jit import jitflags # same numba settings as in src/grid.py


def gcrk(A, b, x, kiter=200, jiter=4, tolerance=1e-6):
    """
    Matrixfree solution of linear Ax=b system using GCR(k) method. (matrixfree through a function that computes Ax with def A(x)))
    --- IN --- 
    A: function to implement the A matrix
    b: N vector, rhs of equation
    x: N vector, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution
    """

    x = x.copy()
    r = b - A(x)

    for k in range(kiter):
        p = np.zeros((jiter+1, *np.shape(r)))
        p[0] = r.copy() 

        for j in range(jiter):
            Ap = A(p[j])
            Ap2_sum = np.maximum(np.sum(Ap*Ap), 1e-15) # to avoid division by zero
            alpha = np.sum(r*Ap)/Ap2_sum
            x += alpha*p[j]
            r -= alpha*Ap
            beta = np.zeros(j+1)

            for i in range(j+1):
                Api = A(p[i])
                Api2_sum = np.maximum(np.sum(Api*Api), 1e-15)
                beta[i] = - np.sum(A(r)*Api)/Api2_sum
                
            p[j+1] = r + np.dot(np.rollaxis(p[0:j+1],0,3), beta)
            rmx = np.sqrt(np.max(r[:]*r[:])) # square root of max square residual

            if rmx < tolerance: 
                logging.info(f"Converged at k,j: {k}, {j} with residual: {rmx}")

                return x

    logging.warning(f'GCR(k) did not converge within the given iterations (ktotal,jtotal={kiter},{jiter}). Final residual: {rmx}')
    warnings.warn(f'GCR(k) did not converge within the given iterations (ktotal,jtotal={kiter},{jiter}). Final residual: {rmx}')
    
    return x

#gmresm_AW
def gmresm(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0):
    """
    Matrixfree solution of linear Ax=b system using GMRES(m) method. (matrixfree through a function that computes Ax with def A(x))).
    Semi-optimised version (i.e., implemented QR factorisation/least squares minimisation in Saad and Schultz 1986 p.860-862, but not the last step part).
    However, GMRES(m) does need a small matrix H (R_k here) to be stored and solved. Apart from that, it currently stores a V matrix, arrays of size (m+1,N) where N is the size of the problem. This could be improved to reduce memory usage (memory usage is already improved with the restarting).
    --- IN --- 
    A: function to implement the A matrix
    b: N vector, rhs of equation
    x: N vector, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution
    """
    x = x.copy()

    r0 = b - A(x)

    reltol = tolerance * np.linalg.norm(b) # relative tolerance; see GMRES slides https://www.dmsa.unipd.it/~berga/Teaching/Phd/gmres_slides.pdf and Wikipedia https://en.wikipedia.org/wiki/Generalized_minimal_residual_method; I think MATLAB and Python compare the residual to the relative tolerance as well: https://www.mathworks.com/help/matlab/ref/gmres.html and https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html
    norm_oldres = np.linalg.norm(r0)
    #print('initial residual:', norm_oldres)

    if norm_oldres <= reltol:
        #print(f"Initial guess is already good enough with residual {norm_oldres} (relative tolerance {reltol}).")
        return x
    #else: 
        #print(f"Iterating (it={it}). Initial residual: {norm_oldres} (relative tolerance {reltol}).")
    converged = False

    no_iters = 0

    for irestart in range(no_restarts): # restart loop
        h = np.zeros((m+1, m), dtype=np.float64)
        v = np.zeros((m+1, *np.shape(r0)), dtype=np.float64)
        v_hat = np.zeros(np.shape(r0), dtype=np.float64)
        v[0] = r0/norm_oldres

        cos = np.zeros(m, dtype=np.float64)
        sin = np.zeros(m, dtype=np.float64)
        g = np.zeros(m+1, dtype=np.float64)
        g[0] = norm_oldres # residual norm at start of restart loop
        jend = m

        for j in range(m): # 0 to incl m-1 # if no early convergence: v and h max size is m
            Avj = A(v[j])
            v_hat = Avj.copy()
            for i in range(j+1): # 0 to incl j # Gram-Schmidt
                h[i, j] = np.dot(Avj.ravel(), v[i].ravel())
                v_hat -= h[i, j] * v[i]

            h[j+1,j] = np.linalg.norm(v_hat)
            
            no_iters += 1

            # Apply previous rotations (before the exact-solution check below, as y is also solved for with column j of h when exiting there)
            for i in range(j): # 0 to incl j-1 (skipped when j=0 as desired)
                temp = cos[i]*h[i, j] - sin[i]*h[i+1, j]
                h[i+1, j] = sin[i]*h[i, j] + cos[i]*h[i+1, j]
                h[i, j] = temp

            if h[j+1, j] < 1e-15: # we will have v filled until and incl v[j], not v[j+1]. so nonzero v length = j+1. we will have h filled until and incl h[j,j]. so length is (j+1)x(j+1).
                # exact Krylov solution found
                converged = True
                jend = j + 1 # new m if you will
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            
            v[j+1] = v_hat/h[j+1,j]

            # Compute new rotation
            denom = np.hypot(h[j+1, j], h[j, j]) # sqrt(h[j+1,j]*h[j+1,j] + h[j,j]*h[j,j])
            cos[j], sin[j] = h[j, j]/denom, - h[j+1, j]/denom

            # Rotating Hbar (builds R in Q Hbar = R factorisation)
            h[j, j], h[j+1, j] = cos[j]*h[j, j] - sin[j]*h[j+1, j], sin[j]*h[j, j] + cos[j]*h[j+1, j]

            # Apply rotation to g (effectively applying Q to g)
            temp = cos[j] * g[j] - sin[j] * g[j+1]
            g[j+1] = sin[j] * g[j] + cos[j] * g[j+1]
            g[j] = temp

            residual = abs(g[j+1])

            if residual < reltol: # and no_iters > 3:
                converged = True
                jend = j + 1
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            else:
                if residual > norm_oldres: # if residual increased after restart, print a warning (this can happen with GMRES(m) if m is too small or the problem is hard)
                    raise ValueError(f"Residual increased after restart {irestart} (residual: {residual}, old: {norm_oldres}). This may indicate a problem with the solver or the choice of parameters.")
                
            norm_oldres = residual

            #print('residual, reltol:', residual, reltol)

        y = np.zeros(jend)
        for ji in range(jend - 1, -1, -1): # check ending criteria and zeros.
            y[ji] = (g[ji] - np.dot(h[ji, ji + 1:jend], y[ji + 1:]))/h[ji, ji]

        for i in range(len(y)):
            x += y[i]*v[i]

        r0 = b - A(x)

        if converged:
            break

        r0 = b - A(x)
        
    residual = np.linalg.norm(r0)
    if residual >= reltol: 
        print(f'GMRES(m) did not converge within the given iterations (ktotal,jtotal={no_restarts},{m}). Final residual: {residual}, relative tolerance: {reltol}')

    #print('no_iters, residual, reltol:', no_iters, residual, reltol)
    return x



#################!!! dim1 = 0 
# and then later on:
#################!!! dim1 = (dim1 + 1) % 2 # switch dimension for next call





# do separately inside gmresm_precon_upwind
#################!!! dim2 = (dim1 + 1) % 2 # second dimension



#flag_array_x_out = ... # array of ones and zeros that flags whether a face is going out for a certain cell or not for x

#flag_array_y_out = ... # array of ones and zeros that flags whether a face is going out for a certain cell or not for y

#flag_array_outdim1 = ... # set to either x or y # array of ones and zeros that flags whether a face is going out for a certain cell or not for dim1

#flag_array_outdim2 = ... # set to either x or y # array of ones and zeros that flags whether a face is going out for a certain cell or not for dim2

# how does it work with copying anew or just pointing towards a new storage location? I.e. if I want to swap whether I am pointing to x or y for dim1, etc. (locals variable??) how to best send through the right dim1 and dim2s?

#nout_x = # 2D field with out facing cells in x direction for each cell

#nout_y =  # 2D field with out facing cells in y direction for each cell

#nout_dim1 =  # are these actually necessary?
#nout_dim2 =  # are these actually necessary?

# Should be able to reuse this, needs rewriting down the line
# Calculate out division factors in x and y directions separately (would be together if unsplit)

#################!!! 
#################!!! 
#################!!! divider_x_thetac = np.ones(np.shape(x)) # next: add the C thetac factors for each outward face of a cell in the x direction (for each of these four)
#################!!! divider_y_thetac = np.ones(np.shape(x)) #
#################!!! 
#################!!! divider_x_thetaf = np.ones(np.shape(x)) # !!! check if axis is correct way around (also for dim2). This should be an array of the length in the dim1 direction
#################!!! divider_y_thetaf = np.ones(np.shape(x)) #
#################!!! 
#################!!! 
#################!!! # and then dim1 should always be the thetac version, dim2 should always be the thetaf version. But x and y directions change each precon application
#################!!! divider_dim1 = ... # set to the right one
#################!!! divider_dim2 = ... # set to the right one 
#################!!! 
#################!!! 
#################!!! 
#################!!! 
#################!!! i_start_arr_dim1 = np.take(np.where(ninIm_dim1 == 0), 0, axis=dim1) # !!! check if I am using the right axis # !!! and np where returns the actual indices here no? # I can take this out of this function!
#################!!! 
#################!!! i_start_arr_dim2 = np.take(np.where(ninIm_dim2 == 0), 0, axis=dim2) # !!! check if I am using the right axis # !!! and np where returns the actual indices here no? # I can take this out of this function!
#################!!! 
#################!!! #ndim1, ndim2: number of cells in either dimension (nx or ny basically)
#################!!! 
#################!!! 

def precon_upwind_dimsplit(v, prev, Ctheta_first_c_jm0p5, Ctheta_first_c_jp0p5, Ctheta_first_f, dim1, dim2, divider_dim1, divider_dim2, i_start_arr_dim1, i_start_arr_dim2, ndim1, ndim2):
    """Dimensionally split upwind (i.e., tridiagonal) preconditioner, using sweeps to solve the tridiagonal matrix in each direction separately.
    dim = 0 if x first, dim = 1 if y first. This switching dimensions and advective vs conservative form for first and second dimension matches what they do for MACHO splitting I think (LLM96).
    
    Ctheta_first: C multiplied by theta for upwind (dependent on div or nondiv winds (what about the 1D part and it essentially always being div then??? but Idk if this quite applies here, as ultimately we are solving the 2D system)). For now, choose div wind setting. Could be changed in future (e.g. especially also when anisotropic testing happens perhaps)."""

    z = v.copy() # does the explicit part # v is the RHS, in terms of 'AdImEx upwind' essentially the already calculated RHS

    # Do first dimension (advective form, nonconservative)
    z /= 1. + divider_dim1[..., np.newaxis] # !!! check how this works with the dimensions - what the ..., np.newaxis does - ensure dims are correct
    # - Sweep in positive direction
    for i in range(i_start_arr_dim1, (i_start_arr_dim1 + ndim1)%ndim1): # loop over the first dimension (dim1)
        z[i] += max(0., Ctheta_first_c_jm0p5[i])*z[i-1]/(1. + divider_dim1[i]) # update z[i] based on z[i-1] in the dim1 direction (always dividing out by divider) # !!! I need to get flux setup correct, face flux areas etc and volume divisions etc etc etc ... The handwritten notes maths is very basic # !!! also, I need to not write this as z[i] etc nor for divider or Ctheta as it can be in either dimension!!! [i,:] or [:,i]
    # - Sweep in negative direction, dividing out
    for i in range((i_start_arr_dim1 + ndim1)%ndim1, i_start_arr_dim1, -1): # loop over the first dimension (dim1) in reverse # !!! check whether I am covering all the right indices or whether I do not quite have the +1 or -1 correct here (start and stop criteria etc)
        z[i] += -min(0., Ctheta_first_c_jp0p5[i])*z[i+1]/(1. + divider_dim1[i]) # update z[i] based on z[i+1] in the dim1 direction (always dividing out by divider) # !!! I need to get flux setup correct, face flux areas etc and volume divisions etc etc etc ... The handwritten notes maths is very basic # !!! also, I need to not write this as z[i] etc nor for divider or Ctheta as it can be in either dimension!!! [i,:] or [:,i]

    ########## - Divide by out factor for first dimension (advective form) # based on theta at centres (but C at faces) (but theta will need to be put on the cell faces with the max!!!)
    #########z /= divider_dim1[..., np.newaxis] # !!! check how this works with the dimensions - what the ..., np.newaxis does - ensure dims are correct

    # Do second dimension (flux form, conservative)
    z /= 1. + divider_dim2[..., np.newaxis] # !!! check how this works with the dimensions - what the ..., np.newaxis does - ensure dims are correct
    # - Sweep in positive direction
    for i in range(i_start_arr_dim2, (i_start_arr_dim2 + ndim2)%ndim2): # loop over the second dimension (dim2)
        z[i] += max(0., Ctheta_first_f[i])*z[i-1]/(1. + divider_dim2[i]) # update z[i] based on z[i-1] in the dim2 direction (always dividing out by divider) # !!! I need to get flux setup correct, face flux areas etc and volume divisions etc etc etc ... The handwritten notes maths is very basic # !!! also, I need to not write this as z[i] etc nor for divider or Ctheta as it can be in either dimension!!! [i,:] or [:,i]
    # - Sweep in negative direction, dividing out
    for i in range((i_start_arr_dim2 + ndim2)%ndim2, i_start_arr_dim2, -1): # loop over the second dimension (dim2) in reverse # !!! check whether I am covering all the right indices or whether I do not quite have the +1 or -1 correct here (start and stop criteria etc)
        z[i] += -min(0., Ctheta_first_f[i+1])*z[i+1]/(1. + divider_dim2[i]) # update z[i] based on z[i+1] in the dim2 direction (always dividing out by divider) # !!! I need to get flux setup correct, face flux areas etc and volume divisions etc etc etc ... The handwritten notes maths is very basic # !!! also, I need to not write this as z[i] etc nor for divider or Ctheta as it can be in either dimension!!! [i,:] or [:,i]

    ########### - Divide by out factor for second dimension (conservative form) # based on theta and C at faces
    ##########z /= divider_dim2[..., np.newaxis]  # !!! check how this works with the dimensions - what the ..., np.newaxis does - ensure dims are correct

    return z

# !!!!!!!!!! actually still just GMRESM
def gmresm_precon_upwind(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0):
    """
    Matrixfree solution of linear Ax=b system using GMRES(m) method. (matrixfree through a function that computes Ax with def A(x))).
    Semi-optimised version (i.e., implemented QR factorisation/least squares minimisation in Saad and Schultz 1986 p.860-862, but not the last step part).
    However, GMRES(m) does need a small matrix H (R_k here) to be stored and solved. Apart from that, it currently stores a V matrix, arrays of size (m+1,N) where N is the size of the problem. This could be improved to reduce memory usage (memory usage is already improved with the restarting).
    --- IN --- 
    A: function to implement the A matrix
    b: N vector, rhs of equation
    x: N vector, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution
    """
    x = x.copy()

    r0 = b - A(x)

    reltol = tolerance * np.linalg.norm(b) # relative tolerance; see GMRES slides https://www.dmsa.unipd.it/~berga/Teaching/Phd/gmres_slides.pdf and Wikipedia https://en.wikipedia.org/wiki/Generalized_minimal_residual_method; I think MATLAB and Python compare the residual to the relative tolerance as well: https://www.mathworks.com/help/matlab/ref/gmres.html and https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html
    norm_oldres = np.linalg.norm(r0)
    #print('initial residual:', norm_oldres)

    if norm_oldres <= reltol:
        #print(f"Initial guess is already good enough with residual {norm_oldres} (relative tolerance {reltol}).")
        return x
    #else: 
        #print(f"Iterating (it={it}). Initial residual: {norm_oldres} (relative tolerance {reltol}).")
    converged = False

    no_iters = 0

    for irestart in range(no_restarts): # restart loop
        h = np.zeros((m+1, m), dtype=np.float64)
        v = np.zeros((m+1, *np.shape(r0)), dtype=np.float64)
        v_hat = np.zeros(np.shape(r0), dtype=np.float64)
        v[0] = r0/norm_oldres

        cos = np.zeros(m, dtype=np.float64)
        sin = np.zeros(m, dtype=np.float64)
        g = np.zeros(m+1, dtype=np.float64)
        g[0] = norm_oldres # residual norm at start of restart loop
        jend = m

        for j in range(m): # 0 to incl m-1 # if no early convergence: v and h max size is m
            Avj = A(v[j])
            v_hat = Avj.copy()
            for i in range(j+1): # 0 to incl j # Gram-Schmidt
                h[i, j] = np.dot(Avj.ravel(), v[i].ravel())
                v_hat -= h[i, j] * v[i]

            h[j+1,j] = np.linalg.norm(v_hat)
            
            no_iters += 1

            # Apply previous rotations (before the exact-solution check below, as y is also solved for with column j of h when exiting there)
            for i in range(j): # 0 to incl j-1 (skipped when j=0 as desired)
                temp = cos[i]*h[i, j] - sin[i]*h[i+1, j]
                h[i+1, j] = sin[i]*h[i, j] + cos[i]*h[i+1, j]
                h[i, j] = temp

            if h[j+1, j] < 1e-15: # we will have v filled until and incl v[j], not v[j+1]. so nonzero v length = j+1. we will have h filled until and incl h[j,j]. so length is (j+1)x(j+1).
                # exact Krylov solution found
                converged = True
                jend = j + 1 # new m if you will
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            
            v[j+1] = v_hat/h[j+1,j]

            # Compute new rotation
            denom = np.hypot(h[j+1, j], h[j, j]) # sqrt(h[j+1,j]*h[j+1,j] + h[j,j]*h[j,j])
            cos[j], sin[j] = h[j, j]/denom, - h[j+1, j]/denom

            # Rotating Hbar (builds R in Q Hbar = R factorisation)
            h[j, j], h[j+1, j] = cos[j]*h[j, j] - sin[j]*h[j+1, j], sin[j]*h[j, j] + cos[j]*h[j+1, j]

            # Apply rotation to g (effectively applying Q to g)
            temp = cos[j] * g[j] - sin[j] * g[j+1]
            g[j+1] = sin[j] * g[j] + cos[j] * g[j+1]
            g[j] = temp

            residual = abs(g[j+1])

            if residual < reltol: # and no_iters > 3:
                converged = True
                jend = j + 1
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            else:
                if residual > norm_oldres: # if residual increased after restart, print a warning (this can happen with GMRES(m) if m is too small or the problem is hard)
                    raise ValueError(f"Residual increased after restart {irestart} (residual: {residual}, old: {norm_oldres}). This may indicate a problem with the solver or the choice of parameters.")
                
            norm_oldres = residual

            #print('residual, reltol:', residual, reltol)

        y = np.zeros(jend)
        for ji in range(jend - 1, -1, -1): # check ending criteria and zeros.
            y[ji] = (g[ji] - np.dot(h[ji, ji + 1:jend], y[ji + 1:]))/h[ji, ji]

        for i in range(len(y)):
            x += y[i]*v[i]

        r0 = b - A(x)

        if converged:
            break

        r0 = b - A(x)
        
    residual = np.linalg.norm(r0)
    if residual >= reltol: 
        print(f'GMRES(m) did not converge within the given iterations (ktotal,jtotal={no_restarts},{m}). Final residual: {residual}, relative tolerance: {reltol}')

    #print('no_iters, residual, reltol:', no_iters, residual, reltol)
    return x



# Symmetric Gauss-Seidel (SGS) for a five-point matrix, used as the 'upwind_sgs' preconditioner in adhimex() (schemes.py) with the first-order upwind coefficients from upwind_coeffs_adhimex().
# A compiled loop because the built-in route, SciPy's spsolve_triangular with tril/triu of the sparse matrix, gave the same z but cost about 3 times a full sparse LU solve per SGS iteration (per-call overhead).
# The explicit signature makes numba compile it (or load it from its cache) when solvers.py is imported, not during the first time step.
@njit('float64[:,:](float64[:,:], float64[:,:], float64[:,:], float64[:,:], float64[:,:], float64[:,:], int64)', **jitflags)
def sgs_5point(r, cc, cw, ce, cs, cn, nit):
    """
    Approximate solution of P z = r by nit iterations of symmetric Gauss-Seidel, starting from z = 0, for the five-point matrix
    (P z)[i,j] = cc*z[i,j] + cw*z[i-1,j] + ce*z[i+1,j] + cs*z[i,j-1] + cn*z[i,j+1], with the neighbours wrapping around periodically (as np.roll).
    Each iteration is a forward sweep over the cells in the order of z.ravel() (i, then j, increasing) followed by a backward sweep (decreasing), updating z[i,j] in place from the latest values of its neighbours.
    For a fixed nit, z = M^-1 r with a fixed matrix M, so it can be used as a (right) preconditioner in standard GMRES.
    --- IN ---
    r: 2D field, right-hand side
    cc, cw, ce, cs, cn: 2D fields, weights of z[i,j], z[i-1,j], z[i+1,j], z[i,j-1], z[i,j+1] in row [i,j] (cc nonzero)
    nit: number of SGS iterations (each one forward and one backward sweep)
    --- OUT ---
    z: 2D field, approximation of P^-1 r
    """
    nx, ny = r.shape
    z = np.zeros_like(r)
    for isgs in range(nit):
        for i in range(nx): # forward sweep
            im = i - 1 if i > 0 else nx - 1
            ip = i + 1 if i < nx - 1 else 0
            for j in range(ny):
                jm = j - 1 if j > 0 else ny - 1
                jp = j + 1 if j < ny - 1 else 0
                z[i,j] = (r[i,j] - cw[i,j]*z[im,j] - ce[i,j]*z[ip,j] - cs[i,j]*z[i,jm] - cn[i,j]*z[i,jp])/cc[i,j]
        for i in range(nx - 1, -1, -1): # backward sweep
            im = i - 1 if i > 0 else nx - 1
            ip = i + 1 if i < nx - 1 else 0
            for j in range(ny - 1, -1, -1):
                jm = j - 1 if j > 0 else ny - 1
                jp = j + 1 if j < ny - 1 else 0
                z[i,j] = (r[i,j] - cw[i,j]*z[im,j] - ce[i,j]*z[ip,j] - cs[i,j]*z[i,jm] - cn[i,j]*z[i,jp])/cc[i,j]
    return z


# Claude 10-12-2026: NumPy-only version of sgs_5point() above (no numba or other compiled code), for the 'upwind_sgs_numpy' preconditioner in adhimex() (schemes.py). Same z as sgs_5point() to rounding error.
# A Gauss-Seidel sweep cannot be written as a few np.roll() calls: each cell needs the new values of the neighbours visited before it. In the order of z.ravel() these are [i-1,j] and [i,j-1],
# which lie on the anti-diagonal i+j = k-1 when the cell lies on i+j = k. So the forward sweep can update all cells of one anti-diagonal at once, for k = 0, 1, ..., nx+ny-2 in turn, and the backward
# sweep likewise for k = nx+ny-2, ..., 0 (it needs [i+1,j] and [i,j+1], on k+1). In z.ravel(), anti-diagonal k is the strided slice of the cells k + i*(ny-1), i = lo..hi, so each step is four
# NumPy operations on slices (no copies or index arrays): nx+ny-1 steps per sweep, instead of nx*ny scalar updates in compiled code. The steps are sequential, so they cannot be vectorised further.
def sgs_5point_numpy(cc, cw, ce, cs, cn, nit):
    """
    Returns a function r -> z that gives the same z as sgs_5point(r, cc, cw, ce, cs, cn, nit), to rounding error, using NumPy only:
    nit iterations of symmetric Gauss-Seidel on P z = r, starting from z = 0, for the five-point matrix
    (P z)[i,j] = cc*z[i,j] + cw*z[i-1,j] + ce*z[i+1,j] + cs*z[i,j-1] + cn*z[i,j+1], with the neighbours wrapping around periodically (as np.roll).
    Everything that depends only on the weights is set up here, once per solve; the returned function is the part applied in every GMRES iteration.
    With P = D + L + U in the order of z.ravel() (D the diagonal, L and U the neighbours visited before and after the cell), each iteration is z <- z + M^-1 (r - P z) with M = (D + L) D^-1 (D + U)
    (symmetric Gauss-Seidel: Saad 2003, Iterative Methods for Sparse Linear Systems, 2nd ed., section 4.1 and eq. 10.9). M^-1 s is a forward sweep y = D^-1 s - D^-1 L y followed by a
    backward sweep z = y - D^-1 U z. In the first iteration (z = 0) these are the forward and backward sweeps of sgs_5point(); further iterations first compute D^-1 (r - P z) with np.roll.
    --- IN ---
    cc, cw, ce, cs, cn: 2D fields, weights of z[i,j], z[i-1,j], z[i+1,j], z[i,j-1], z[i,j+1] in row [i,j] (cc nonzero); at least 2 cells in each direction
    nit: number of SGS iterations (each one forward and one backward sweep)
    --- OUT ---
    function r -> z, with r a 2D field of the shape of cc and z the approximation of P^-1 r (a new array). It reuses one work array, so it must not be called from two threads at once.
    """
    nx, ny = np.shape(cc)
    if nx < 2 or ny < 2:
        raise ValueError('sgs_5point_numpy() needs at least 2 cells in each direction.')
    s = ny - 1 # step in z.ravel() between the cells [i,j] and [i+1,j-1] of an anti-diagonal
    pad = ny # zeros before and after z.ravel() in the work array, so that every neighbour slice below stays inside it

    # Weights divided by the diagonal, and their parts before (L) and after (U) the cell in the order of z.ravel()
    inv = 1./cc # at [i,j]
    dw, de, ds, dn = cw*inv, ce*inv, cs*inv, cn*inv # at [i,j]
    lw = dw.copy(); lw[0,:] = 0. # [i-1,j] comes before [i,j], unless i = 0 (it wraps around to [nx-1,j], which comes after)
    ls = ds.copy(); ls[:,0] = 0. # [i,j-1] comes before [i,j], unless j = 0
    ue = de.copy(); ue[-1,:] = 0. # [i+1,j] comes after [i,j], unless i = nx-1 (it wraps around to [0,j], which comes before)
    un = dn.copy(); un[:,-1] = 0. # [i,j+1] comes after [i,j], unless j = ny-1
    lw, ls, ue, un = lw.ravel(), ls.ravel(), ue.ravel(), un.ravel()

    work = np.zeros(nx*ny + 2*pad) # the zeros around z are only ever multiplied by zero weights
    z = work[pad:pad + nx*ny] # z.ravel(), as a view of work
    tmp = np.empty(min(nx, ny)) # products for one anti-diagonal (at most min(nx,ny) cells)

    # Wrap-around neighbours: [0,j] comes before [nx-1,j] (weight de there) and [i,0] before [i,ny-1] (weight dn); [nx-1,j] comes after [0,j] (weight dw) and [i,ny-1] after [i,0] (weight ds).
    # These pairs lie on anti-diagonals far apart, so their terms are subtracted in blocks of at most nx-1 (or ny-1) cells, each just before the sweep reaches the first of its cells,
    # when all the values it uses are final. Per anti-diagonal k, a list of (target, source, weight): target -= weight*source just before the sweep does k.
    wrap_fw = [[] for k in range(nx + ny - 1)]
    wrap_bw = [[] for k in range(nx + ny - 1)]
    for j0 in range(0, ny, nx - 1): # [nx-1,j] and [0,j], j = j0..j1
        j1 = min(j0 + nx - 2, ny - 1)
        last_row, first_row = z[(nx-1)*ny + j0:(nx-1)*ny + j1 + 1], z[j0:j1 + 1]
        wrap_fw[nx - 1 + j0].append((last_row, first_row, de[-1,j0:j1 + 1])) # [nx-1,j] is on anti-diagonal nx-1+j >= nx-1+j0, [0,j] on j <= j1 < nx-1+j0
        wrap_bw[j1].append((first_row, last_row, dw[0,j0:j1 + 1])) # [0,j] is on j <= j1, [nx-1,j] on nx-1+j >= nx-1+j0 > j1
    for i0 in range(0, nx, ny - 1): # [i,ny-1] and [i,0], i = i0..i1
        i1 = min(i0 + ny - 2, nx - 1)
        last_col, first_col = z[i0*ny + ny - 1:i1*ny + ny:ny], z[i0*ny:i1*ny + 1:ny]
        wrap_fw[ny - 1 + i0].append((last_col, first_col, dn[i0:i1 + 1,-1]))
        wrap_bw[i1].append((first_col, last_col, ds[i0:i1 + 1,0]))

    # Per anti-diagonal k: its cells, their two neighbours on k-1 (forward sweep) or k+1 (backward sweep), and the weights of those neighbours, all as views
    forward, backward = [], []
    for k in range(nx + ny - 1):
        lo, hi = max(0, k - ny + 1), min(k, nx - 1) # first and last i of the cells [i,k-i]
        n = hi - lo + 1
        a = pad + k + lo*s # [lo,k-lo] in work
        b = a + (n - 1)*s + 1 # one past [hi,k-hi] in work
        cells = work[a:b:s] # [i,k-i], i = lo..hi
        before = work[a - ny:b - ny + s:s] # [i,k-1-i], i = lo-1..hi: before[:-1] are the [i-1,j] and before[1:] the [i,j-1] of the cells (off the grid: padding or another cell, always with weight 0)
        after = work[a + 1:b + 1 + s:s] # [i,k+1-i], i = lo..hi+1: after[:-1] are the [i,j+1] and after[1:] the [i+1,j] of the cells (likewise)
        c = slice(a - pad, b - pad, s) # the cells in the raveled weights
        forward.append((wrap_fw[k], cells, before[:-1], lw[c], before[1:], ls[c], tmp[:n]))
        backward.append((wrap_bw[k], cells, after[:-1], un[c], after[1:], ue[c], tmp[:n]))
    backward.reverse()

    def sweeps(rhs):
        """M^-1 s for rhs = (D^-1 s).ravel(): forward sweep y = D^-1 s - D^-1 L y, then backward sweep z = y - D^-1 U z, in place in z."""
        z[:] = rhs
        for steps in (forward, backward):
            for wrap, cells, nb1, w1, nb2, w2, t in steps:
                for target, source, weight in wrap:
                    target -= weight*source
                np.multiply(w1, nb1, out=t) # out= avoids allocating temporary arrays in each step
                np.subtract(cells, t, out=cells)
                np.multiply(w2, nb2, out=t)
                np.subtract(cells, t, out=cells)
        return z.reshape(nx, ny).copy()

    def precon(r):
        rs = r*inv # D^-1 r, at [i,j]
        zk = sweeps(rs.ravel()) # first iteration, from z = 0
        for isgs in range(1, nit): # further iterations: z <- z + M^-1 (r - P z)
            zk = zk + sweeps((rs - zk - dw*np.roll(zk,1,0) - de*np.roll(zk,-1,0) - ds*np.roll(zk,1,1) - dn*np.roll(zk,-1,1)).ravel()) # D^-1 (r - P z), at [i,j]
        return zk

    return precon


def gmresm_precon(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0, precon=None):
    """
    Matrixfree solution of linear Ax=b system using GMRES(m) method. (matrixfree through a function that computes Ax with def A(x))).
    Semi-optimised version (i.e., implemented QR factorisation/least squares minimisation in Saad and Schultz 1986 p.860-862, but not the last step part).
    However, GMRES(m) does need a small matrix H (R_k here) to be stored and solved. Apart from that, it currently stores a V matrix, arrays of size (m+1,N) where N is the size of the problem. This could be improved to reduce memory usage (memory usage is already improved with the restarting).
    Jacobi/diagonal preconditioner is applied here (i.e., divide by the diagonal of A). This is a simple preconditioner that can be used to improve convergence for some problems.    
    --- IN --- 
    A: function to implement the A matrix
    b: N vector, rhs of equation
    x: N vector, initial guess for solution
    precon: function to implement the preconditioner
    --- OUT ---
    x : converged (or cut short) solution
    """
    x = x.copy()

    r0 = b - A(x)

    reltol = tolerance * np.linalg.norm(b) # relative tolerance; see GMRES slides https://www.dmsa.unipd.it/~berga/Teaching/Phd/gmres_slides.pdf and Wikipedia https://en.wikipedia.org/wiki/Generalized_minimal_residual_method; I think MATLAB and Python compare the residual to the relative tolerance as well: https://www.mathworks.com/help/matlab/ref/gmres.html and https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html
    norm_oldres = np.linalg.norm(r0)
    #print('initial residual:', norm_oldres)

    if norm_oldres <= reltol:
        #print(f"Initial guess is already good enough with residual {norm_oldres} (relative tolerance {reltol}).")
        return x
    #else: 
        #print(f"Iterating (it={it}). Initial residual: {norm_oldres} (relative tolerance {reltol}).")
    converged = False

    no_iters = 0

    for irestart in range(no_restarts): # restart loop
        h = np.zeros((m+1, m), dtype=np.float64)
        z = np.zeros((m+1, *np.shape(r0)), dtype=np.float64)
        v = np.zeros((m+1, *np.shape(r0)), dtype=np.float64) # !!! does not need to be stored fully I think
        v_hat = np.zeros(np.shape(r0), dtype=np.float64)
        v[0] = r0/norm_oldres

        cos = np.zeros(m, dtype=np.float64)
        sin = np.zeros(m, dtype=np.float64)
        g = np.zeros(m+1, dtype=np.float64)
        g[0] = norm_oldres # residual norm at start of restart loop
        jend = m

        for j in range(m): # 0 to incl m-1 # if no early convergence: v and h max size is m
            z[j] = precon(v[j]) # apply preconditioner to v[j]
            Azj = A(z[j])
            v_hat = Azj.copy()
            for i in range(j+1): # 0 to incl j # Gram-Schmidt
                h[i, j] = np.dot(Azj.ravel(), v[i].ravel())
                v_hat -= h[i, j] * v[i]

            h[j+1,j] = np.linalg.norm(v_hat)
            
            no_iters += 1

            # Apply previous rotations (before the exact-solution check below, as y is also solved for with column j of h when exiting there)
            for i in range(j): # 0 to incl j-1 (skipped when j=0 as desired)
                temp = cos[i]*h[i, j] - sin[i]*h[i+1, j]
                h[i+1, j] = sin[i]*h[i, j] + cos[i]*h[i+1, j]
                h[i, j] = temp

            if h[j+1, j] < 1e-15: # we will have v filled until and incl v[j], not v[j+1]. so nonzero v length = j+1. we will have h filled until and incl h[j,j]. so length is (j+1)x(j+1).
                # exact Krylov solution found
                converged = True
                jend = j + 1 # new m if you will
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            
            v[j+1] = v_hat/h[j+1,j]

            # Compute new rotation
            denom = np.hypot(h[j+1, j], h[j, j]) # sqrt(h[j+1,j]*h[j+1,j] + h[j,j]*h[j,j])
            cos[j], sin[j] = h[j, j]/denom, - h[j+1, j]/denom

            # Rotating Hbar (builds R in Q Hbar = R factorisation)
            h[j, j], h[j+1, j] = cos[j]*h[j, j] - sin[j]*h[j+1, j], sin[j]*h[j, j] + cos[j]*h[j+1, j]

            # Apply rotation to g (effectively applying Q to g)
            temp = cos[j] * g[j] - sin[j] * g[j+1]
            g[j+1] = sin[j] * g[j] + cos[j] * g[j+1]
            g[j] = temp

            residual = abs(g[j+1])

            if residual < reltol: # and no_iters > 3:
                converged = True
                jend = j + 1
                if iterations_convergence is not None:
                    iterations_convergence[it] += no_iters
                break
            else:
                if residual > norm_oldres: # if residual increased after restart, print a warning (this can happen with GMRES(m) if m is too small or the problem is hard)
                    raise ValueError(f"Residual increased after restart {irestart} (residual: {residual}, old: {norm_oldres}). This may indicate a problem with the solver or the choice of parameters.")
                
            norm_oldres = residual

            #print('residual, reltol:', residual, reltol)

        y = np.zeros(jend)
        for ji in range(jend - 1, -1, -1): # check ending criteria and zeros.
            y[ji] = (g[ji] - np.dot(h[ji, ji + 1:jend], y[ji + 1:]))/h[ji, ji]

        for i in range(len(y)):
            x += y[i]*z[i]

        r0 = b - A(x)

        if converged:
            break

        r0 = b - A(x)
        
    residual = np.linalg.norm(r0)
    if residual >= reltol: 
        print(f'GMRES(m) did not converge within the given iterations (ktotal,jtotal={no_restarts},{m}). Final residual: {residual}, relative tolerance: {reltol}')

    #print('no_iters, residual, reltol:', no_iters, residual, reltol)
    return x


def gmresm_nonopt(A, b, x, kiter=200, jiter=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0):
    """
    Matrixfree solution of linear Ax=b system using GMRES(m) method. (matrixfree through a function that computes Ax with def A(x))).
    However, GMRES(m) does need a small matrix H to be stored and solved (done here through np.linalg.solve). Apart from that, it currently stores a V matrix, arrays of size (m+1,N) where N is the size of the problem. This could be improved to reduce memory usage (memory usage is already improved with the restarting).
    --- IN --- 
    A: function to implement the A matrix
    b: N vector, rhs of equation
    x: N vector, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution
    """
    print('WARNING: gmres_nonopt might not have the correct exiting criterion (10-10-2026).')
    x = x.copy()

    r0 = b - A(x)

    reltol = tolerance * np.linalg.norm(b) # relative tolerance; see GMRES slides https://www.dmsa.unipd.it/~berga/Teaching/Phd/gmres_slides.pdf and Wikipedia https://en.wikipedia.org/wiki/Generalized_minimal_residual_method; I think MATLAB and Python compare the residual to the relative tolerance as well: https://www.mathworks.com/help/matlab/ref/gmres.html and https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.gmres.html
    oldresidual = np.linalg.norm(r0)

    if oldresidual < reltol: # Was not originally in the old GMRES(m)
        print(f"Initial guess is already good enough with residual {oldresidual} (relative tolerance {reltol}).")
        return x

    no_iters = 0

    for irestart in range(kiter):
        h = np.zeros((jiter+1, jiter), dtype=np.float64)
        v = np.zeros((jiter+1, *np.shape(r0)), dtype=np.float64)
        v_hat = np.zeros(np.shape(r0), dtype=np.float64)
        v[0] = r0/np.linalg.norm(r0)

        for j in range(jiter):            
            Avj = A(v[j])
            for i in range(j+1):
                h[i, j] = np.dot(Avj.ravel(), v[i].ravel())

            v_hat = Avj.copy()
            for i in range(j+1):
                v_hat -= h[i, j] * v[i]

            h[j+1,j] = np.linalg.norm(v_hat)
            if h[j+1, j] < 1e-15:
                # exact Krylov solution found
                break
            
            v[j+1] = v_hat/h[j+1,j]
            no_iters += 1
            #print(no_iters, irestart)

        e1 = np.zeros(jiter+1)
        e1[0] = oldresidual # np.linalg.norm(r0) # residual norm at start of restart loop
        y = np.linalg.lstsq(h, e1, rcond=None)[0] # residual here is the norm of the previous residual

        for i in range(len(y)):
            x += y[i] * v[i]

        r0 = b - A(x)

        residual = np.linalg.norm(r0)
        #residual_minimised = np.linalg.norm(e1 - h @ y)
        maxr0 = np.max(np.abs(r0)) # = maxr0
        #residual = maxr0

        if residual < reltol or maxr0 < reltol/np.sqrt(b.size): #tolerance: #residual_minimised < tolerance: 
            #print(f"Converged after restart {irestart} with residual {residual} (relative tolerance {reltol}).")
            iterations_convergence[it] += no_iters
            # incorrect exiting!!!
            break
        else:
            if residual > oldresidual: # if residual increased after restart, print a warning (this can happen with GMRES(m) if m is too small or the problem is hard)
                print(f"Residual increased after restart {irestart} (residual: {residual}, old: {oldresidual}). This may indicate a problem with the solver or the choice of parameters.")
        oldresidual = residual

    if residual >= reltol and maxr0 >= reltol/np.sqrt(b.size): # This second part wasn't here yet for the trial run.
        print(f'GMRES(m) did not converge within the given iterations (ktotal,jtotal={kiter},{jiter}). Final residual: {residual}, relative tolerance: {reltol}')

    return x

#gmresm_scipy
def gmresm_scipy(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0):
    """
    Matrixfree solution of linear Ax=b system using the SciPy implementation of GMRES(m) (scipy.sparse.linalg.gmres), with the same settings as gmresm(): restart length m, at most no_restarts restarts, no preconditioner, and convergence when ||b - Ax|| <= tolerance*||b||.
    A acts on fields with the shape of b (e.g. 2D), while SciPy works with 1D vectors. A is therefore wrapped in a LinearOperator that reshapes each vector to the shape of b, applies A, and flattens the result. b and x are flattened for SciPy and the solution is reshaped back.
    --- IN ---
    A: function to implement the A matrix (takes and returns a field with the shape of b)
    b: field, rhs of equation
    x: field, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution, with the shape of b
    """
    shape, N = np.shape(b), np.size(b)
    A_linop = LinearOperator((N, N), matvec=lambda v: A(v.reshape(shape)).ravel(), dtype=np.float64) # giving the dtype avoids SciPy calling A once just to determine it

    no_iters = [0] # number of inner iterations summed over all restarts, as no_iters in gmresm() (a list so that count_iters can update it)
    def count_iters(_):
        no_iters[0] += 1

    # rtol=tolerance with atol=0. gives the convergence test of gmresm(): ||b - Ax|| <= tolerance*||b||.
    # callback_type='pr_norm' calls count_iters once per inner iteration and keeps maxiter as the number of restarts. (Without it, SciPy falls back to 'legacy', where maxiter counts inner iterations instead.)
    x_flat, exitCode = spla_gmres(A_linop, np.ravel(b), x0=np.ravel(x), rtol=tolerance, atol=0., restart=m, maxiter=no_restarts, callback=count_iters, callback_type='pr_norm')
    x = x_flat.reshape(shape)

    if exitCode == 0:
        if iterations_convergence is not None:
            iterations_convergence[it] += no_iters[0]
    else:
        residual = np.linalg.norm(b - A(x))
        reltol = tolerance * np.linalg.norm(b)
        print(f'SciPy GMRES(m) did not converge within the given iterations (ktotal,jtotal={no_restarts},{m}). Final residual: {residual}, relative tolerance: {reltol}')

    return x


def gmresm_scipy_precon(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0, precon=None):
    """
    Matrixfree solution of linear Ax=b system using the SciPy implementation of GMRES(m) (scipy.sparse.linalg.gmres), with the same settings as gmresm(): restart length m, at most no_restarts restarts, no preconditioner, and convergence when ||b - Ax|| <= tolerance*||b||.
    A acts on fields with the shape of b (e.g. 2D), while SciPy works with 1D vectors. A is therefore wrapped in a LinearOperator that reshapes each vector to the shape of b, applies A, and flattens the result. b and x are flattened for SciPy and the solution is reshaped back.
    --- IN ---
    A: function to implement the A matrix (takes and returns a field with the shape of b)
    b: field, rhs of equation
    x: field, initial guess for solution
    --- OUT ---
    x : converged (or cut short) solution, with the shape of b
    """
    shape, N = np.shape(b), np.size(b)
    A_linop = LinearOperator((N, N), matvec=lambda v: A(v.reshape(shape)).ravel(), dtype=np.float64) # giving the dtype avoids SciPy calling A once just to determine it
    precon_linop = LinearOperator((N, N), matvec=lambda v: precon(v.reshape(shape)).ravel(), dtype=np.float64) # giving the dtype avoids SciPy calling A once just to determine it

    no_iters = [0] # number of inner iterations summed over all restarts, as no_iters in gmresm() (a list so that count_iters can update it)
    def count_iters(_):
        no_iters[0] += 1

    # rtol=tolerance with atol=0. gives the convergence test of gmresm(): ||b - Ax|| <= tolerance*||b||.
    # callback_type='pr_norm' calls count_iters once per inner iteration and keeps maxiter as the number of restarts. (Without it, SciPy falls back to 'legacy', where maxiter counts inner iterations instead.) # from scipy docs: left preconditioning is used, and the preconditioned residual is minimized. However, the final convergence is tested with respect to the b - A @ x residual.
    x_flat, exitCode = spla_gmres(A_linop, np.ravel(b), x0=np.ravel(x), rtol=tolerance, atol=0., restart=m, maxiter=no_restarts, callback=count_iters, callback_type='pr_norm', M=precon_linop)
    x = x_flat.reshape(shape)

    if exitCode == 0:
        if iterations_convergence is not None:
            iterations_convergence[it] += no_iters[0]
    else:
        residual = np.linalg.norm(b - A(x))
        reltol = tolerance * np.linalg.norm(b)
        print(f'SciPy GMRES(m) did not converge within the given iterations (ktotal,jtotal={no_restarts},{m}). Final residual: {residual}, relative tolerance: {reltol}')

    return x


# Claude 07-12-2026: new block (sgs_matrixfree() and its compiled helpers): a matrix-free symmetric Gauss-Seidel (SGS) solver for the first-order upwind matrix of AdLImHEx (also AdImEx upwind). Choose it with solver: sgs_matrixfree in the config.
# Matrix-free: no matrix entries or coefficient fields are stored. Gauss-Seidel needs the diagonal and the neighbour weights of each row of A, which the function A(x) alone does not give,
# so they are recomputed at every cell visit from the same inputs as adimex_upwind_matrix_func() in schemes.py (u, v, thetafc, thetacf, dt*cEx, dxcc, dycc), which sgs_matrixfree() reads from A.keywords.
#from numba import njit # Claude 07-12-2026: imported here as well, so that this block does not depend on the imports at the top of the file
#from src.jit import jitflags # Claude 07-12-2026: same numba settings as in src/grid.py


@njit(**jitflags)
def _sgs_matrixfree_row(x, u, v, wfc, wcf, dxcc, dycc, tau, i, j, im, ip, jm, jp):
    """
    Row [i,j] of the first-order upwind matrix A x = x - tau*fluxdiv_first(x, wfc, wcf) (adimex_upwind_matrix_func in schemes.py), computed from the velocities and weights at the four faces of cell [i,j].
    Returns diag and nb, with (A x)[i,j] = diag*x[i,j] - nb: diag is 1 plus the outflow weights, nb the inflow weights times the upwind neighbours in x.
    im, ip, jm, jp: indices of the neighbours [i-1,j], [i+1,j], [i,j-1], [i,j+1], wrapping around as np.roll does.
    """
    # tau times the weights of the first-order fluxes through the four faces of the cell, as in fluxdiv_first()
    fw_p = tau*wfc[i,j]*max(u[i,j], 0.) # at [i-1/2,j], weight of x[i-1,j] (inflow if u > 0)
    fw_m = tau*wfc[i,j]*min(u[i,j], 0.) # at [i-1/2,j], weight of x[i,j] (outflow if u < 0)
    fe_p = tau*wfc[ip,j]*max(u[ip,j], 0.) # at [i+1/2,j], weight of x[i,j] (outflow if u > 0)
    fe_m = tau*wfc[ip,j]*min(u[ip,j], 0.) # at [i+1/2,j], weight of x[i+1,j] (inflow if u < 0)
    fs_p = tau*wcf[i,j]*max(v[i,j], 0.) # at [i,j-1/2], weight of x[i,j-1] (inflow if v > 0)
    fs_m = tau*wcf[i,j]*min(v[i,j], 0.) # at [i,j-1/2], weight of x[i,j] (outflow if v < 0)
    fn_p = tau*wcf[i,jp]*max(v[i,jp], 0.) # at [i,j+1/2], weight of x[i,j] (outflow if v > 0)
    fn_m = tau*wcf[i,jp]*min(v[i,jp], 0.) # at [i,j+1/2], weight of x[i,j+1] (inflow if v < 0)

    diag = 1. + (fe_p - fw_m)/dxcc[i,j] + (fn_p - fs_m)/dycc[i,j] # at [i,j]
    nb = (fw_p*x[im,j] - fe_m*x[ip,j])/dxcc[i,j] + (fs_p*x[i,jm] - fn_m*x[i,jp])/dycc[i,j] # at [i,j]
    return diag, nb


# The explicit signatures make numba compile these two (or load them from its cache) when solvers.py is imported, not during the first time step.
@njit('void(float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64, int64)', **jitflags)
def sgs_matrixfree_sweeps(x, b, u, v, wfc, wcf, dxcc, dycc, tau, nsweeps):
    """
    nsweeps symmetric Gauss-Seidel iterations for A x = b, in place on x, with A the first-order upwind matrix A x = x - tau*fluxdiv_first(x, wfc, wcf) (adimex_upwind_matrix_func in schemes.py).
    Matrix-free: the row of each cell is recomputed from u, v, wfc, wcf, dxcc and dycc when the cell is visited (_sgs_matrixfree_row()).
    Each iteration is a forward sweep over the cells in the order of x.ravel() (i, then j, increasing) followed by a backward sweep (decreasing), setting x[i,j] = (b[i,j] + nb)/diag from the latest values of its neighbours.
    --- IN ---
    x: 2D field, initial guess, overwritten with the result
    b: 2D field, rhs of equation
    u, v: velocities at [i-1/2,j] and [i,j-1/2]
    wfc, wcf: implicit weights at [i-1/2,j] and [i,j-1/2] (alpha*beta for AdLImHEx, theta for AdImEx upwind)
    dxcc, dycc: grid spacings at [i,j]
    tau: dt*cEx
    nsweeps: number of SGS iterations (each one forward and one backward sweep)
    """
    nx, ny = x.shape
    for isweep in range(nsweeps):
        for i in range(nx): # forward sweep
            im = i - 1 if i > 0 else nx - 1
            ip = i + 1 if i < nx - 1 else 0
            for j in range(ny):
                jm = j - 1 if j > 0 else ny - 1
                jp = j + 1 if j < ny - 1 else 0
                diag, nb = _sgs_matrixfree_row(x, u, v, wfc, wcf, dxcc, dycc, tau, i, j, im, ip, jm, jp)
                x[i,j] = (b[i,j] + nb)/diag
        for i in range(nx - 1, -1, -1): # backward sweep
            im = i - 1 if i > 0 else nx - 1
            ip = i + 1 if i < nx - 1 else 0
            for j in range(ny - 1, -1, -1):
                jm = j - 1 if j > 0 else ny - 1
                jp = j + 1 if j < ny - 1 else 0
                diag, nb = _sgs_matrixfree_row(x, u, v, wfc, wcf, dxcc, dycc, tau, i, j, im, ip, jm, jp)
                x[i,j] = (b[i,j] + nb)/diag


@njit('float64(float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64[:,::1], float64)', **jitflags)
def sgs_matrixfree_residual(r, x, b, u, v, wfc, wcf, dxcc, dycc, tau):
    """
    Residual r = b - A x (written into r) for the first-order upwind matrix of sgs_matrixfree_sweeps(), matrix-free in the same way. Returns ||r||_2.
    """
    nx, ny = x.shape
    rr = 0.
    for i in range(nx):
        im = i - 1 if i > 0 else nx - 1
        ip = i + 1 if i < nx - 1 else 0
        for j in range(ny):
            jm = j - 1 if j > 0 else ny - 1
            jp = j + 1 if j < ny - 1 else 0
            diag, nb = _sgs_matrixfree_row(x, u, v, wfc, wcf, dxcc, dycc, tau, i, j, im, ip, jm, jp)
            r[i,j] = b[i,j] - diag*x[i,j] + nb
            rr += r[i,j]*r[i,j]
    return np.sqrt(rr)


def sgs_matrixfree(A, b, x, no_restarts=200, m=4, tolerance=1e-6, iterations_convergence=np.zeros(10), it=0, conservative=True):
    """
    Matrix-free solution of linear Ax=b system using symmetric Gauss-Seidel (SGS) iterations, for the first-order upwind matrix of AdLImHEx (and AdImEx upwind):
    A = partial(adimex_upwind_matrix_func, ...) from schemes.py, i.e. A x = x - dt*cEx*fluxdiv_first(x, thetafc, thetacf).
    Gauss-Seidel needs the diagonal and the neighbour weights of every row of A, which the function A(x) alone does not give. They are recomputed in every sweep from the
    inputs of that matrix function, taken from A.keywords: fields.u, fields.v, thetafc, thetacf (alpha*beta for AdLImHEx), config.dt*cEx, fields.dxcc and fields.dycc. No matrix is stored.
    Same arguments and convergence test as gmresm(), so that it can be chosen with solver: sgs_matrixfree in the config: it stops when ||b - A x|| <= tolerance*||b||.
    no_restarts*m is the maximum number of SGS iterations (800 with the values used in schemes.py, the maximum number of iterations of gmresm()).
    iterations_convergence[it] counts SGS iterations (each a forward and a backward sweep) when converged, as gmresm() counts its iterations.
    conservative: SGS iterates only have the mass of b (the sum of b*dxcc*dycc) once fully converged, so plain SGS changes the mass by about the tolerance
    (GMRES does not: when the initial guess has the mass of b, as field_prev in adlimhex(), all its updates have zero sum).
    With conservative=True (default), the solution returned is x + (b - A x) = b + dt*cEx*fluxdiv_first(x, thetafc, thetacf), the flux form, which has the mass of b to rounding error.
    Its residual is r - A r (r = b - A x), and that is what has to meet the tolerance, which can take an extra iteration.
    --- IN ---
    A: functools.partial of adimex_upwind_matrix_func (schemes.py); any other A raises a ValueError
    b: 2D field, rhs of equation
    x: 2D field, initial guess for solution
    conservative: return the flux form x + (b - A x) (see above); False for plain SGS
    --- OUT ---
    x : converged (or cut short) solution
    """
    if getattr(getattr(A, 'func', None), '__name__', None) != 'adimex_upwind_matrix_func':
        raise ValueError('sgs_matrixfree only solves the first-order upwind matrix of AdLImHEx and AdImEx upwind (A = partial(adimex_upwind_matrix_func, ...)), because it computes the coefficients of each row from the inputs of that matrix function.')

    # Inputs of the matrix function (the same arrays, not copies, as long as they are C-contiguous)
    config, fields = A.keywords['config'], A.keywords['fields']
    k = config.store_all_timesteps*A.keywords['it']
    u = np.ascontiguousarray(fields.u[k], dtype=np.float64) # at [i-1/2,j]
    v = np.ascontiguousarray(fields.v[k], dtype=np.float64) # at [i,j-1/2]
    wfc = np.ascontiguousarray(A.keywords['thetafc'], dtype=np.float64) # at [i-1/2,j]
    wcf = np.ascontiguousarray(A.keywords['thetacf'], dtype=np.float64) # at [i,j-1/2]
    dxcc = np.ascontiguousarray(fields.dxcc, dtype=np.float64) # at [i,j]
    dycc = np.ascontiguousarray(fields.dycc, dtype=np.float64) # at [i,j]
    tau = config.dt*A.keywords.get('cEx', 1.) # cEx is 1. by default in adimex_upwind_matrix_func (AdImEx upwind does not set it)

    b = np.ascontiguousarray(b, dtype=np.float64)
    x = np.array(x, dtype=np.float64, order='C') # copy, updated in place by the sweeps
    r = np.zeros_like(x) # b - A x
    rc = np.zeros_like(x) # r - A r, the residual of x + r (conservative only)

    reltol = tolerance * np.linalg.norm(b) # relative tolerance, as in gmresm()
    no_iters = 0
    while True:
        residual = sgs_matrixfree_residual(r, x, b, u, v, wfc, wcf, dxcc, dycc, tau)
        if conservative and residual <= reltol:
            residual = sgs_matrixfree_residual(rc, r, r, u, v, wfc, wcf, dxcc, dycc, tau) # residual of x + r (only checked once x itself has converged)
        if residual <= reltol or no_iters == no_restarts*m:
            break
        sgs_matrixfree_sweeps(x, b, u, v, wfc, wcf, dxcc, dycc, tau, 1)
        no_iters += 1

    if conservative:
        x += r # x + (b - A x) = b + dt*cEx*fluxdiv_first(x, thetafc, thetacf), so that mass is conserved to rounding

    if residual <= reltol:
        if iterations_convergence is not None:
            iterations_convergence[it] += no_iters
    else:
        if conservative: # residual of the x returned
            residual = sgs_matrixfree_residual(rc, x, b, u, v, wfc, wcf, dxcc, dycc, tau)
        print(f'SGS did not converge within the given iterations ({no_restarts*m}). Final residual: {residual}, relative tolerance: {reltol}')

    return x


# !!! check conservation - ensure it is not some sort of mass fixer!
