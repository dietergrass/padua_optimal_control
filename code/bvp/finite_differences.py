
import numpy as np


def finite_difference_jacobian(fun, x, eps=1e-6):
    """
    Compute the Jacobian of a vector-valued function
    using central finite differences.

    Parameters
    ----------
    fun : callable
        Function R^n -> R^m.

    x : ndarray, shape (n,)
        Evaluation point.

    eps : float
        Relative finite-difference step size.

    Returns
    -------
    Jac : ndarray, shape (m, n)
        Approximation of the Jacobian.
    """

    x = np.asarray(x, dtype=float)

    f0 = np.asarray(fun(x), dtype=float).ravel()

    Jac = np.empty((f0.size, x.size))

    for j in range(x.size):

        step = eps * max(1.0, abs(x[j]))

        xp = x.copy()
        xm = x.copy()

        xp[j] += step
        xm[j] -= step

        fp = np.asarray(fun(xp), dtype=float).ravel()
        fm = np.asarray(fun(xm), dtype=float).ravel()

        Jac[:, j] = (fp - fm) / (2.0 * step)

    return Jac


def numerical_ode_jacobian(
    problem,
    t,
    y,
    arc,
    freepar,
    eps=1e-6,
):
    """
    Numerically evaluate the ODE Jacobians with respect
    to the state and free parameters.

    Returns
    -------
    df_dy : ndarray, shape (num_ode, num_ode)
    df_dpar : ndarray, shape (num_ode, num_par)
    """

    y = np.asarray(y, dtype=float)
    freepar = np.atleast_1d(
        np.asarray(freepar, dtype=float)
    )

    def fun_y(yy):
        return problem.ode(
            t, yy, arc, freepar, problem.modelpar
        )

    def fun_par(p):
        return problem.ode(
            t, y, arc, p, problem.modelpar
        )

    df_dy = finite_difference_jacobian(
        fun_y, y, eps
    )

    df_dpar = finite_difference_jacobian(
        fun_par, freepar, eps
    )

    return df_dy, df_dpar


def numerical_bc_jacobian(
    problem,
    y_left,
    y_right,
    freepar,
    eps=1e-6,
):
    """
    Numerically evaluate the boundary-condition Jacobians.

    Returns
    -------
    dg_dyleft : ndarray, shape (num_bc, num_ode*num_arc)
    dg_dyright : ndarray, shape (num_bc, num_ode*num_arc)
    dg_dpar : ndarray, shape (num_bc, num_par)
    """

    y_left = np.asarray(y_left, dtype=float)
    y_right = np.asarray(y_right, dtype=float)

    freepar = np.atleast_1d(
        np.asarray(freepar, dtype=float)
    )

    def fun_left(yl):
        return problem.bc(
            yl, y_right, freepar, problem.modelpar
        )

    def fun_right(yr):
        return problem.bc(
            y_left, yr, freepar, problem.modelpar
        )

    def fun_par(p):
        return problem.bc(
            y_left, y_right, p, problem.modelpar
        )

    # Flatten endpoint arrays in column-major order
    left_shape = y_left.shape
    right_shape = y_right.shape

    dg_dyleft = finite_difference_jacobian(
        lambda v: fun_left(v.reshape(left_shape, order="F")),
        y_left.ravel(order="F"),
        eps,
    )

    dg_dyright = finite_difference_jacobian(
        lambda v: fun_right(v.reshape(right_shape, order="F")),
        y_right.ravel(order="F"),
        eps,
    )

    dg_dpar = finite_difference_jacobian(
        fun_par,
        freepar,
        eps,
    )

    return dg_dyleft, dg_dyright, dg_dpar
