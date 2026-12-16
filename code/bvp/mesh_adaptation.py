
import numpy as np

from mesh import MultiArcMesh
from numpy.polynomial.legendre import leggauss





def mesh_adaptation_bvp4c(
    mesh,
    y,
    F,
    interval_residual,
    *,
    rtol,
    Nmax,
    can_remove_points=True,
    coarsen_factor=0.1,
):
    """
    Adapt a multi-arc BVP mesh using interval residual estimates.

    Refinement:
        residual > rtol       -> add one point
        residual > 100 * rtol -> add two points

    Coarsening:
        Three consecutive intervals may be replaced by two intervals
        if the predicted residual is below coarsen_factor * rtol.

    Every arc is adapted independently. Its endpoints remain separate
    mesh points, even when two consecutive arcs share the same time.
    """

    x = mesh.x
    y = np.asarray(y, dtype=float)
    F = np.asarray(F, dtype=float)
    interval_residual = np.asarray(interval_residual, dtype=float)

    num_ode, N = y.shape

    # ------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------
    if rtol <= 0.0:
        raise ValueError("rtol must be positive.")

    if not 0.0 < coarsen_factor < 1.0:
        raise ValueError("coarsen_factor must lie between 0 and 1.")

    if N != mesh.num_points:
        raise ValueError("Incompatible number of solution points.")

    if F.shape != y.shape:
        raise ValueError("F and y must have the same shape.")

    if interval_residual.shape != (N - 1,):
        raise ValueError(
            "interval_residual must have one entry per global mesh interval."
        )

    if not np.all(np.isfinite(interval_residual)):
        raise ValueError("Interval residuals must be finite.")

    # ------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------
    x_parts = []
    y_parts = []
    left_idx = []
    right_idx = []

    coarsen_rtol = coarsen_factor * rtol
    total_points = 0

    # ------------------------------------------------------------
    # Adapt each arc independently
    # ------------------------------------------------------------
    for arc in range(mesh.num_arc):

        idx = mesh.arc_indices(arc)

        xreg = x[idx]
        yreg = y[:, idx]
        Freg = F[:, idx]

        hreg = np.diff(xreg)
        resreg = interval_residual[idx[:-1]]

        Nreg = len(idx)
        last_interval = Nreg - 2

        xxreg = [xreg[0]]
        yyreg = [yreg[:, 0].copy()]

        i = 0

        while i <= last_interval:

            # ----------------------------------------------------
            # Mesh refinement
            # ----------------------------------------------------
            if resreg[i] > rtol:

                if resreg[i] > 100.0 * rtol:
                    Ni = 2
                else:
                    Ni = 1

                xnew = np.linspace(
                    xreg[i],
                    xreg[i + 1],
                    Ni + 2,
                )[1:-1]

                ynew = hermite_interpolate(
                    xnew,
                    xreg[i],
                    yreg[:, i],
                    xreg[i + 1],
                    yreg[:, i + 1],
                    Freg[:, i],
                    Freg[:, i + 1],
                )

                for j in range(Ni):
                    xxreg.append(xnew[j])
                    yyreg.append(ynew[:, j])

                xxreg.append(xreg[i + 1])
                yyreg.append(yreg[:, i + 1].copy())

                i += 1
                continue

            # ----------------------------------------------------
            # Mesh coarsening
            # ----------------------------------------------------
            can_coarsen = (
                can_remove_points
                and i <= last_interval - 2
                and np.all(resreg[i:i + 3] < rtol)
            )

            if can_coarsen:

                # Length of each proposed new interval.
                hnew = np.sum(hreg[i:i + 3]) / 2.0

                # Predict residuals using the 7/2 scaling law.
                C1 = resreg[i] * (hnew / hreg[i])**3.5
                C2 = resreg[i + 1] * (hnew / hreg[i + 1])**3.5
                C3 = resreg[i + 2] * (hnew / hreg[i + 2])**3.5

                predicted_residual = max(C1, C2, C3)

                if predicted_residual < coarsen_rtol:

                    # Replace three intervals by two.
                    xnew = xreg[i] + hnew

                    ynew = hermite_interpolate(
                        np.array([xnew]),
                        xreg[i + 1],
                        yreg[:, i + 1],
                        xreg[i + 2],
                        yreg[:, i + 2],
                        Freg[:, i + 1],
                        Freg[:, i + 2],
                    )

                    xxreg.append(xnew)
                    yyreg.append(ynew[:, 0])

                    # Preserve the endpoint after the three intervals.
                    xxreg.append(xreg[i + 3])
                    yyreg.append(yreg[:, i + 3].copy())

                    i += 3
                    continue

            # ----------------------------------------------------
            # Keep the existing interval
            # ----------------------------------------------------
            xxreg.append(xreg[i + 1])
            yyreg.append(yreg[:, i + 1].copy())

            i += 1

        # --------------------------------------------------------
        # Finish current arc
        # --------------------------------------------------------
        xxreg = np.asarray(xxreg)
        yyreg = np.column_stack(yyreg)

        total_points += len(xxreg)

        if total_points > Nmax:
            # Reject the entire adaptation.
            return mesh, y.copy()

        left_idx.append(
            sum(len(part) for part in x_parts)
        )

        right_idx.append(
            left_idx[-1] + len(xxreg) - 1
        )

        x_parts.append(xxreg)
        y_parts.append(yyreg)

    # ------------------------------------------------------------
    # Construct adapted multi-arc mesh
    # ------------------------------------------------------------
    x_new = np.concatenate(x_parts)
    y_new = np.concatenate(y_parts, axis=1)

    mesh_new = MultiArcMesh(
        x=x_new,
        left_idx=np.asarray(left_idx),
        right_idx=np.asarray(right_idx),
    )

    return mesh_new, y_new


def hermite_interpolate(xq, x0, y0, x1, y1, yp0, yp1):
    """
    Evaluate the cubic Hermite interpolant.

    Parameters
    ----------
    xq : ndarray
        Interpolation points.
    x0, x1 : float
        Interval endpoints.
    y0, y1 : ndarray
        Solution values at the endpoints.
    yp0, yp1 : ndarray
        Derivative values at the endpoints.

    Returns
    -------
    ndarray, shape (num_ode, num_points)
        Interpolated solution values.
    """

    xq = np.atleast_1d(np.asarray(xq, dtype=float))

    h = x1 - x0
    s = (xq - x0) / h

    slope = (y1 - y0) / h

    c = 3.0 * slope - 2.0 * yp0 - yp1
    d = yp0 + yp1 - 2.0 * slope

    s2 = s**2
    s3 = s**3

    return (
        y0[:, None]
        + h * d[:, None] * s3[None, :]
        + h * c[:, None] * s2[None, :]
        + h * yp0[:, None] * s[None, :]
    )


def interpolate_continuation_tangent(
    mesh_new,
    mesh,
    tangent,
    num_ode,
):
    """
    Transfer a continuation tangent from an old mesh to a new mesh.

    The state components are interpolated linearly and independently
    on each arc. Parameter components are left unchanged.

    Parameters
    ----------
    mesh_new : MultiArcMesh
        Adapted mesh.
    mesh : MultiArcMesh
        Original mesh.
    tangent : ndarray
        Continuation tangent, ordered as

            [vec(T_y), T_p]

        where vec(T_y) uses Fortran ordering.
    num_ode : int
        Number of state variables per mesh point.

    Returns
    -------
    ndarray
        Interpolated and normalized continuation tangent.
    """

    tangent = np.asarray(tangent, dtype=float)

    if tangent.size == 0:
        return np.empty(0)

    if mesh.num_arc != mesh_new.num_arc:
        raise ValueError(
            "The old and new meshes must have the same number of arcs."
        )

    N = mesh.num_points
    num_state_components = num_ode * N

    if tangent.size < num_state_components:
        raise ValueError("Tangent vector has too few state components.")

    # Separate state and free-parameter components.
    tangent_y = tangent[:num_state_components].reshape(
        (num_ode, N),
        order="F",
    )

    tangent_par = tangent[num_state_components:]

    # Interpolate state components independently on each arc.
    tangent_y_new = []

    for arc in range(mesh.num_arc):

        idx_old = mesh.arc_indices(arc)
        idx_new = mesh_new.arc_indices(arc)

        x_old = mesh.x[idx_old]
        x_new = mesh_new.x[idx_new]

        if not np.isclose(x_old[0], x_new[0]) or not np.isclose(
            x_old[-1], x_new[-1]
        ):
            raise ValueError(
                f"Arc {arc + 1} has different endpoints on the two meshes."
            )

        tangent_arc = np.empty((num_ode, len(x_new)))

        for j in range(num_ode):
            tangent_arc[j, :] = np.interp(
                x_new,
                x_old,
                tangent_y[j, idx_old],
            )

        tangent_y_new.append(tangent_arc)

    # Concatenate arc contributions, preserving duplicated endpoints.
    tangent_y_new = np.concatenate(tangent_y_new, axis=1)

    # Reconstruct the continuation tangent.
    tangent_new = np.concatenate([
        tangent_y_new.ravel(order="F"),
        tangent_par,
    ])

    # Normalize the complete tangent, including parameter components.
    tangent_norm = np.linalg.norm(tangent_new)

    if not np.isfinite(tangent_norm) or tangent_norm == 0.0:
        raise ValueError("Cannot normalize a zero or non-finite tangent.")

    return tangent_new / tangent_norm



def mesh_error_estimator(
    mesh,
    y,
    F,
    problem,
    freepar,
):
    """
    Estimate the local ODE defect on every mesh interval.

    Uses the cubic Hermite interpolant and three-point
    Gauss-Legendre quadrature.

    Returns
    -------
    interval_error : ndarray, shape (mesh.num_points - 1,)
        Integrated infinity norm of the ODE defect on each interval.
    """

    # Three-point Gauss-Legendre quadrature.
    gauss_nodes, gauss_weights = leggauss(3)

    interval_error = np.zeros(mesh.num_points - 1)

    for arc in range(mesh.num_arc):

        idx = mesh.arc_indices(arc)

        xreg = mesh.x[idx]
        yreg = y[:, idx]
        Freg = F[:, idx]

        for k in range(len(idx) - 1):

            i_global = idx[k]

            x0 = xreg[k]
            x1 = xreg[k + 1]
            h = x1 - x0

            if h <= 0.0:
                raise ValueError("Mesh intervals must have positive length.")

            y0 = yreg[:, k]
            y1 = yreg[:, k + 1]

            F0 = Freg[:, k]
            F1 = Freg[:, k + 1]

            # Transform Gauss points from [-1,1] to [x0,x1].
            xq = 0.5 * (x0 + x1) + 0.5 * h * gauss_nodes

            s = (xq - x0) / h

            # Cubic Hermite coefficients.
            slope = (y1 - y0) / h
            c = 3.0 * slope - 2.0 * F0 - F1
            d = F0 + F1 - 2.0 * slope

            s2 = s**2
            s3 = s**3

            # Interpolated state P(xq).
            yq = (
                y0[:, None]
                + h * d[:, None] * s3[None, :]
                + h * c[:, None] * s2[None, :]
                + h * F0[:, None] * s[None, :]
            )

            # Derivative P'(xq).
            yp = (
                3.0 * d[:, None] * s2[None, :]
                + 2.0 * c[:, None] * s[None, :]
                + F0[:, None]
            )

            # Evaluate the ODE at the quadrature points.
            fq = np.asarray(
                problem.ode(
                    xq,
                    yq,
                    arc + 1,
                    freepar,
                    problem.modelpar,
                ),
                dtype=float,
            )

            if fq.shape != yp.shape:
                raise ValueError(
                    "ODE evaluation has an unexpected shape. "
                    f"Expected {yp.shape}, got {fq.shape}."
                )

            defect = yp - fq

            # Integrated infinity norm of the defect.
            defect_norm = np.max(np.abs(defect), axis=0)

            interval_error[i_global] = (
                0.5 * h * np.dot(gauss_weights, defect_norm)
            )

    return interval_error


def transfer_solution_to_mesh(mesh_new, mesh, coeff, num_ode):
    """
    Transfer a continuation solution from an old mesh to a new mesh.

    State variables are interpolated independently on each arc.
    The continuation parameter is copied unchanged.

    Parameters
    ----------
    mesh_new : MultiArcMesh
        New mesh.
    mesh : MultiArcMesh
        Original mesh.
    coeff : array_like
        Continuation coefficients [vec(y), freepar], with
        vec(y) stored in Fortran order.
    num_ode : int
        Number of ODE state variables.

    Returns
    -------
    coeff_new : ndarray
        Solution coefficients on the new mesh.
    """
    coeff = np.asarray(coeff, dtype=float)

    if mesh.num_arc != mesh_new.num_arc:
        raise ValueError("The old and new meshes must have the same number of arcs.")

    N = mesh.num_points
    N_new = mesh_new.num_points
    nstate = num_ode * N

    # if coeff.size <= nstate:
    #     raise ValueError(
    #         f"Expected at least {nstate + 1} coefficients "
    #         f"(state variables and free parameters), "
    #         f"got {coeff.size}."
    #     )
    
    y = coeff[:nstate].reshape((num_ode, N), order="F")
    freepar = coeff[nstate:].copy()

    y_new_parts = []

    for arc in range(mesh.num_arc):
        idx_old = mesh.arc_indices(arc)
        idx_new = mesh_new.arc_indices(arc)

        x_old = mesh.x[idx_old]
        x_new = mesh_new.x[idx_new]

        if not np.isclose(x_old[0], x_new[0]):
            raise ValueError(f"Left endpoint changed on arc {arc}.")

        if not np.isclose(x_old[-1], x_new[-1]):
            raise ValueError(f"Right endpoint changed on arc {arc}.")

        y_arc = np.empty((num_ode, len(x_new)))

        for j in range(num_ode):
            y_arc[j, :] = np.interp(
                x_new,
                x_old,
                y[j, idx_old],
            )

        y_new_parts.append(y_arc)

    y_new = np.concatenate(y_new_parts, axis=1)

    if y_new.shape != (num_ode, N_new):
        raise RuntimeError("Unexpected shape after transferring the solution.")

    coeff_new = np.concatenate([
        y_new.ravel(order="F"),
        freepar,
    ])

    return coeff_new


def estimate_mesh_error(
    mesh,
    y,
    problem,
    freepar,
    mesh_error_estimator,
):
    """
    Evaluate the ODE at mesh points and estimate interval errors.

    Parameters
    ----------
    mesh : MultiArcMesh
        Multi-arc computational mesh.
    y : ndarray, shape (num_ode, N)
        BVP solution at mesh points.
    problem : BVPProblem
        Problem definition containing the ODE and model parameters.
    freepar : ndarray
        Current free parameters.
    mesh_error_estimator : callable
        Error estimator with signature

            estimator(mesh, y, F, problem, freepar)

    Returns
    -------
    interval_residual : ndarray, shape (N - 1,)
        Estimated error indicator for every mesh interval.
    F : ndarray, shape (num_ode, N)
        ODE values at mesh points.
    """
    y = np.asarray(y, dtype=float)
    freepar = np.asarray(freepar, dtype=float)

    N = mesh.num_points

    if y.ndim != 2:
        raise ValueError("y must be a two-dimensional array.")

    num_ode, N_y = y.shape

    if N_y != N:
        raise ValueError(
            f"Solution has {N_y} points, but mesh has {N} points."
        )

    if not np.all(np.isfinite(y)):
        raise FloatingPointError("Solution contains non-finite values.")

    # Evaluate the ODE independently on every arc.
    F = np.empty_like(y)

    for arc in range(mesh.num_arc):
        idx = mesh.arc_indices(arc)

        x_arc = mesh.x[idx]
        y_arc = y[:, idx]

        F_arc = np.asarray(
            problem.ode(
                x_arc,
                y_arc,
                arc + 1,
                freepar,
                problem.modelpar,
            ),
            dtype=float,
        )

        if F_arc.shape != y_arc.shape:
            raise ValueError(
                f"ODE returned shape {F_arc.shape} on arc {arc + 1}; "
                f"expected {y_arc.shape}."
            )

        if not np.all(np.isfinite(F_arc)):
            raise FloatingPointError(
                f"ODE evaluation contains non-finite values on arc {arc + 1}."
            )

        F[:, idx] = F_arc

    # Evaluate the actual interval error estimator.
    interval_residual = np.asarray(
        mesh_error_estimator(
            mesh,
            y,
            F,
            problem,
            freepar,
        ),
        dtype=float,
    )

    if interval_residual.shape != (N - 1,):
        raise ValueError(
            f"Error estimator returned shape {interval_residual.shape}; "
            f"expected {(N - 1,)}."
        )

    if not np.all(np.isfinite(interval_residual)):
        raise FloatingPointError(
            "Mesh error estimator returned non-finite values."
        )

    if np.any(interval_residual < 0):
        raise ValueError(
            "Mesh error indicators must be non-negative."
        )

    return interval_residual, F