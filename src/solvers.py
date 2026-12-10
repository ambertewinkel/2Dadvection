import numpy as np
import logging
import warnings
from scipy.sparse.linalg import gmres as spla_gmres
from scipy.sparse.linalg import LinearOperator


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


