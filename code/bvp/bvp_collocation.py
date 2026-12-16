

from dataclasses import dataclass
import numpy as np

from scipy.sparse import lil_matrix
from finite_differences import numerical_bc_jacobian, numerical_ode_jacobian


@dataclass
class BVPProblem:
    ode: callable
    bc: callable
    modelpar: object

    ode_jac: callable = None
    bc_jac: callable = None

    vectorized: bool = True
    admissibility: callable = None
    plot_solution: callable = None

    # Continuation target
    target_function: callable = None

def calcres_bvp4c(mesh, problem, y, freepar):
    """
    Evaluate the multi-arc Lobatto IIIa collocation residual.

    Returns
    -------
    res : ndarray
        Global residual.

    F : ndarray
        ODE values at mesh points.

    Fmid : ndarray
        ODE values at collocation midpoints.
    """

    x = mesh.x
    y = np.asarray(y, dtype=float)
    freepar = np.atleast_1d(np.asarray(freepar, dtype=float))

    num_ode, N = y.shape

    if N != mesh.num_points:
        raise ValueError("Incompatible number of mesh points.")

    F = np.zeros((num_ode, N))
    Fmid = np.zeros((num_ode, N - 1))

    # Boundary and matching conditions
    y_left = y[:, mesh.left_idx]
    y_right = y[:, mesh.right_idx]

    bc_res = np.asarray(
        problem.bc(
            y_left, y_right, freepar, problem.modelpar
        ),
        dtype=float,
    ).ravel()

    res = np.empty(
        len(bc_res) + num_ode * mesh.total_intervals
    )

    res[:len(bc_res)] = bc_res
    row = len(bc_res)

    # Collocation equations
    for arc in range(mesh.num_arc):

        idx = mesh.arc_indices(arc)

        x_reg = x[idx]
        y_reg = y[:, idx]

        F_reg = evaluate_ode(
            problem, x_reg, y_reg, arc + 1, freepar
        )

        h = np.diff(x_reg)

        x_mid = 0.5 * (x_reg[:-1] + x_reg[1:])

        y_mid = (
            0.5 * (y_reg[:, :-1] + y_reg[:, 1:])
            - (h / 8.0) * (F_reg[:, 1:] - F_reg[:, :-1])
        )

        F_mid = evaluate_ode(
            problem, x_mid, y_mid, arc + 1, freepar
        )

        Phi = (
            y_reg[:, 1:] - y_reg[:, :-1]
            - (h / 6.0) * (
                F_reg[:, :-1]
                + 4.0 * F_mid
                + F_reg[:, 1:]
            )
        )

        n_values = Phi.size
        res[row:row + n_values] = Phi.ravel(order="F")
        row += n_values

        F[:, idx] = F_reg
        Fmid[:, idx[:-1]] = F_mid

    return res, F, Fmid


def evaluate_ode(problem, x, y, arc, freepar):
    """Evaluate the ODE in vectorized or pointwise mode."""

    if problem.vectorized:
        return np.asarray(
            problem.ode(
                x, y, arc, freepar, problem.modelpar
            ),
            dtype=float,
        )

    F = np.empty_like(y)

    for i in range(len(x)):
        F[:, i] = problem.ode(
            x[i], y[:, i], arc, freepar, problem.modelpar
        )

    return F



def calcresjac_bvp4c(
    mesh, problem, y, freepar, F, Fmid, fd_eps=1e-6
):
    """
    Assemble the sparse Jacobian of the multi-arc
    Lobatto IIIa collocation residual.
    """

    x = mesh.x
    y = np.asarray(y, dtype=float)
    freepar = np.atleast_1d(np.asarray(freepar, dtype=float))

    num_ode, N = y.shape
    num_par = freepar.size

    # Boundary-condition Jacobian
    y_left = y[:, mesh.left_idx]
    y_right = y[:, mesh.right_idx]

    if problem.bc_jac is None:
        dGdya, dGdyb, dGdpar = numerical_bc_jacobian(
            problem, y_left, y_right, freepar, fd_eps
        )
    else:
        dGdya, dGdyb, dGdpar = problem.bc_jac(
            y_left, y_right, freepar, problem.modelpar
        )

    num_bc = np.asarray(
        problem.bc(y_left, y_right, freepar, problem.modelpar)
    ).size

    num_y = num_ode * N
    num_rows = num_bc + num_ode * mesh.total_intervals

    Jac = lil_matrix((num_rows, num_y + num_par))

    # Boundary-condition rows
    for arc in range(mesh.num_arc):

        left_columns = (
            mesh.left_idx[arc] * num_ode
            + np.arange(num_ode)
        )

        right_columns = (
            mesh.right_idx[arc] * num_ode
            + np.arange(num_ode)
        )

        arc_columns = slice(
            arc * num_ode, (arc + 1) * num_ode
        )

        Jac[:num_bc, left_columns] = dGdya[:, arc_columns]
        Jac[:num_bc, right_columns] = dGdyb[:, arc_columns]

    if num_par:
        Jac[:num_bc, num_y:] = dGdpar

    # Collocation rows
    row = num_bc
    identity = np.eye(num_ode)

    for arc in range(mesh.num_arc):

        idx = mesh.arc_indices(arc)

        x_reg = x[idx]
        y_reg = y[:, idx]
        F_reg = F[:, idx]

        h_reg = np.diff(x_reg)

        # Derivatives at the first mesh point
        Ji, dFdpar_i = evaluate_ode_jacobian(
            problem, x_reg[0], y_reg[:, 0],
            arc + 1, freepar, fd_eps
        )

        for i, hi in enumerate(h_reg):

            yi = y_reg[:, i]
            yip1 = y_reg[:, i + 1]

            Fi = F_reg[:, i]
            Fip1 = F_reg[:, i + 1]

            # Right endpoint derivatives
            Jip1, dFdpar_ip1 = evaluate_ode_jacobian(
                problem, x_reg[i + 1], yip1,
                arc + 1, freepar, fd_eps
            )

            # Midpoint derivatives
            x_mid = 0.5 * (x_reg[i] + x_reg[i + 1])

            y_mid = (
                0.5 * (yi + yip1)
                - hi / 8.0 * (Fip1 - Fi)
            )

            Jmid, dFdpar_mid = evaluate_ode_jacobian(
                problem, x_mid, y_mid,
                arc + 1, freepar, fd_eps
            )

            # Local Jacobian blocks
            A_left = -(
                identity
                + hi / 6.0 * (
                    Ji
                    + 2.0 * Jmid @ (
                        identity + hi / 4.0 * Ji
                    )
                )
            )

            A_right = (
                identity
                - hi / 6.0 * (
                    Jip1
                    + 2.0 * Jmid @ (
                        identity - hi / 4.0 * Jip1
                    )
                )
            )

            left_columns = (
                idx[i] * num_ode + np.arange(num_ode)
            )

            right_columns = (
                idx[i + 1] * num_ode + np.arange(num_ode)
            )

            rows = np.arange(row, row + num_ode)

            Jac[np.ix_(rows, left_columns)] = A_left
            Jac[np.ix_(rows, right_columns)] = A_right

            # Parameter derivatives
            if num_par:
                dFdpar = (
                    dFdpar_ip1
                    - 0.5 * hi * Jmid @ (
                        dFdpar_ip1 - dFdpar_i
                    )
                    + 4.0 * dFdpar_mid
                    + dFdpar_i
                )

                Jac[rows, num_y:] = -hi / 6.0 * dFdpar

            row += num_ode

            Ji = Jip1
            dFdpar_i = dFdpar_ip1

    return Jac.tocsc()


def evaluate_ode_jacobian(
    problem, t, y, arc, freepar, fd_eps
):
    if problem.ode_jac is not None:
        return problem.ode_jac(
            t, y, arc, freepar, problem.modelpar
        )

    return numerical_ode_jacobian(
        problem, t, y, arc, freepar, fd_eps
    )

def compare_two_arc_jacobian(
    mesh,
    problem,
    coeff,
    *,
    num_ode=2,
    fd_eps=1e-6,
):
    """
    Compare the Jacobian from calcresjac_bvp4c with an
    independent central finite-difference approximation.

    Coefficient layout:
        coeff = [y(:), freepar]

    Returns the analytic and numerical Jacobians.
    """

    from bvp_collocation import (
        calcres_bvp4c,
        calcresjac_bvp4c,
    )

    coeff = np.asarray(coeff, dtype=float)

    n_points = mesh.num_points
    n_state = num_ode * n_points

    y = coeff[:n_state].reshape(
        (num_ode, n_points),
        order="F",
    )

    freepar = coeff[n_state:]

    # --------------------------------------------------------
    # Residual and analytic Jacobian
    # --------------------------------------------------------

    res, F, Fmid = calcres_bvp4c(
        mesh,
        problem,
        y,
        freepar,
    )

    J_analytic = calcresjac_bvp4c(
        mesh,
        problem,
        y,
        freepar,
        F,
        Fmid,
        fd_eps=fd_eps,
    )

    if hasattr(J_analytic, "toarray"):
        J_analytic = J_analytic.toarray()
    else:
        J_analytic = np.asarray(J_analytic)
    
    # --------------------------------------------------------
    # Independent central finite-difference Jacobian
    # --------------------------------------------------------

    def residual_from_coeff(z):

        z = np.asarray(z, dtype=float)

        y_z = z[:n_state].reshape(
            (num_ode, n_points),
            order="F",
        )

        freepar_z = z[n_state:]

        res_z, _, _ = calcres_bvp4c(
            mesh,
            problem,
            y_z,
            freepar_z,
        )

        return np.asarray(res_z, dtype=float).ravel()

    n = coeff.size
    F0 = residual_from_coeff(coeff)

    J_numeric = np.empty(
        (F0.size, n),
        dtype=float,
    )

    for j in range(n):

        h = fd_eps * max(1.0, abs(coeff[j]))

        z_plus = coeff.copy()
        z_minus = coeff.copy()

        z_plus[j] += h
        z_minus[j] -= h

        F_plus = residual_from_coeff(z_plus)
        F_minus = residual_from_coeff(z_minus)

        J_numeric[:, j] = (
            F_plus - F_minus
        ) / (2.0 * h)

    J_numeric = np.asarray(J_numeric, dtype=float)
    # --------------------------------------------------------
    # Compare
    # --------------------------------------------------------

    difference = J_analytic - J_numeric

    abs_error = np.abs(difference)

    max_abs_error = np.max(abs_error)

    relative_error = (
        np.linalg.norm(difference)
        / max(
            np.linalg.norm(J_numeric),
            np.finfo(float).eps,
        )
    )

    max_row, max_col = np.unravel_index(
        np.argmax(abs_error),
        abs_error.shape,
    )

    print("\nTwo-arc Jacobian comparison")
    print("---------------------------")
    print("Analytic Jacobian shape:", J_analytic.shape)
    print("Numerical Jacobian shape:", J_numeric.shape)
    print("Maximum absolute error:", max_abs_error)
    print("Relative Frobenius error:", relative_error)
    print("Largest discrepancy at (row, column):",
          (max_row, max_col))
    print("Analytic entry:", J_analytic[max_row, max_col])
    print("Numerical entry:", J_numeric[max_row, max_col])

    # --------------------------------------------------------
    # Separate state and free-parameter columns
    # --------------------------------------------------------

    print("\nColumn-wise comparison")
    print("State columns:")
    print(
        np.max(abs_error[:, :n_state])
    )

    print("Free-parameter columns:")
    print(
        np.max(abs_error[:, n_state:])
    )

    return {
        "J_analytic": J_analytic,
        "J_numeric": J_numeric,
        "difference": difference,
        "max_abs_error": max_abs_error,
        "relative_error": relative_error,
        "max_error_index": (max_row, max_col),
    }
