import numpy as np
from newton_corrector import newton_corrector_bvp
from bvp_continuation import _make_corrector_callbacks
# ============================================================
# Test-function refinement
# ============================================================

def locate_test(
    tmesh0,
    residual_bvp,
    jacobian_bvp,
    z_left,
    tangent_left,
    z_right,
    tangent_right,
    test_function,
    *,
    tol=1e-9,
    max_newton_iter=10,
    max_probes=5,
    max_test_iters=20,
    test_tol=1e-8,
):
    """
    Locate a zero of a scalar test function along a BVP continuation branch.

    The test function is assumed to change sign between the two
    supplied continuation points.

    Each trial point is corrected using newton_corrector_bvp
    and a pseudo-arclength hyperplane through its interpolated predictor.

    Returns
    -------
    coeff, tangent, iterations

    On failure:
        None, None, iterations
    """

    z_left = np.asarray(z_left, dtype=float).copy()
    z_right = np.asarray(z_right, dtype=float).copy()

    tangent_left = np.asarray(
        tangent_left, dtype=float
    ).ravel().copy()

    tangent_right = np.asarray(
        tangent_right, dtype=float
    ).ravel().copy()

    # ------------------------------------------------------------
    # Evaluate test function at bracket endpoints
    # ------------------------------------------------------------

    f_left = float(test_function(z_left))
    f_right = float(test_function(z_right))

    if not np.isfinite(f_left) or not np.isfinite(f_right):
        return None, None, 0

    if abs(f_left) <= test_tol:
        return z_left, tangent_left, 0

    if abs(f_right) <= test_tol:
        return z_right, tangent_right, 0

    if f_left * f_right > 0.0:
        raise ValueError(
            "The test function must change sign across the bracket."
        )

    # ------------------------------------------------------------
    # Orient tangents consistently
    # ------------------------------------------------------------

    if np.dot(tangent_left, tangent_right) < 0.0:
        tangent_right *= -1.0

    best_coeff = None
    best_tangent = None
    best_residual = np.inf

    # ------------------------------------------------------------
    # Target refinement
    # ------------------------------------------------------------

    for iteration in range(1, max_test_iters + 1):

        # Secant interpolation parameter.
        denominator = f_left - f_right

        if abs(denominator) > np.finfo(float).eps:
            theta = f_left / denominator
        else:
            theta = 0.5

        # Safeguard against interpolation too close to an endpoint.
        theta = np.clip(theta, 0.1, 0.9)

        # Interpolated predictor.
        z_guess = (
            (1.0 - theta) * z_left
            + theta * z_right
        )

        tangent_guess = (
            (1.0 - theta) * tangent_left
            + theta * tangent_right
        )

        tangent_norm = np.linalg.norm(tangent_guess)

        if not np.isfinite(tangent_norm) or tangent_norm == 0.0:
            tangent_guess = tangent_left.copy()
        else:
            tangent_guess /= tangent_norm

        # --------------------------------------------------------
        # Build corrector callbacks around this predictor
        # --------------------------------------------------------

        residual, jacobian = _make_corrector_callbacks(
            residual_bvp,
            jacobian_bvp,
            z_guess,
        )

        # --------------------------------------------------------
        # Correct the interpolated point
        # --------------------------------------------------------

        _, z_new, tangent_new, newton_iterations = (
            newton_corrector_bvp(
                tmesh0,
                z_guess,
                tangent_guess,
                residual,
                jacobian,
                max_newton_iter=max_newton_iter,
                max_probes=max_probes,
                newton_rel_tol=tol,
                continuation_method="arclength",
            )
        )

        if z_new.size == 0:
            return None, None, iteration

        # --------------------------------------------------------
        # Evaluate target function
        # --------------------------------------------------------

        f_new = float(test_function(z_new))

        if not np.isfinite(f_new):
            return None, None, iteration

        if abs(f_new) < best_residual:
            best_residual = abs(f_new)

        if abs(f_new) <= test_tol:
            return z_new, tangent_new, iteration

        # --------------------------------------------------------
        # Update bracket
        # --------------------------------------------------------

        if f_left * f_new < 0.0:

            z_right = z_new.copy()
            tangent_right = tangent_new.copy()
            f_right = f_new

        else:

            z_left = z_new.copy()
            tangent_left = tangent_new.copy()
            f_left = f_new

    # ------------------------------------------------------------
    # Refinement failed to reach tolerance
    # ------------------------------------------------------------

    return None, None, max_test_iters