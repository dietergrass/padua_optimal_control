
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu


def newton_corrector_bvp(
    tmesh0,
    coeff0,
    tangent0,
    residual,
    jacobian,
    *,
    max_newton_iter=10,
    max_probes=5,
    newton_rel_tol=1e-8,
    moore_penrose=True,
    check_singular=True,
    singularity_check=None,
):
    """
    Newton corrector for a collocation BVP with continuation.

    Parameters
    ----------
    tmesh0 : MultiArcMesh or array_like
        Current mesh. It is returned unchanged by this routine.
    coeff0 : ndarray
        Initial coefficient vector.
    tangent0 : ndarray
        Initial continuation tangent.
    residual : callable
        residual(coeff, tangent) -> ndarray
        Evaluates the augmented residual vector.
    jacobian : callable
        jacobian(coeff, tangent) -> matrix
        Evaluates the global Jacobian before replacing its last row
        by the continuation orthogonality condition.
    max_newton_iter : int
        Maximum number of Newton iterations.
    max_probes : int
        Maximum number of line-search probes.
    newton_rel_tol : float
        Convergence tolerance for the scaled Newton correction.
    continuation_method : {"moore_penrose", "arclength"}
        Moore-Penrose updates the tangent during correction.
        Arclength keeps the supplied tangent fixed.
    check_singular : bool
        Whether to perform the optional singularity check.
    singularity_check : callable or None
        Optional callback singularity_check(A, factorization).
        It should return True if A is considered singular.

    Returns
    -------
    tmesh, coeff, tangent, iterations
        On success, the corrected coefficients and tangent.
        On failure, the mesh and coefficient/tangent vectors are empty.
    """

    coeff = np.asarray(coeff0, dtype=float).copy()
    tangent = np.asarray(tangent0, dtype=float).ravel().copy()

    num_variables = coeff.size

    if tangent.size != num_variables:
        raise ValueError("coeff and tangent must have the same size.")

    if max_newton_iter < 1 or max_probes < 1:
        raise ValueError("Iteration and probe limits must be positive.")

    # Identity vector used for the Moore-Penrose update and final tangent.
    e_last = np.zeros(num_variables)
    e_last[-1] = 1.0

    need_global_jacobian = True

    # ------------------------------------------------------------
    # Initial residual
    # ------------------------------------------------------------
    phi = np.asarray(residual(coeff, tangent), dtype=float).ravel()

    if phi.size != num_variables:
        raise ValueError(
            "The residual and coefficient vector must have equal dimensions."
        )

    for iteration in range(1, max_newton_iter + 1):

        # --------------------------------------------------------
        # Assemble and factorize the global Jacobian when required
        # --------------------------------------------------------
        if need_global_jacobian:

            J = jacobian(coeff, tangent)

            if J is None:
                break

            J = _as_matrix(J)

            if J.shape != (num_variables, num_variables):
                raise ValueError("Incompatible global Jacobian dimensions.")

            # Determine row scaling from the original Jacobian.
            weights = _row_max_abs(J)
            weights[-1] = 1.0

            # Replace the last row by the continuation condition.
            J = J.copy()
            J[-1, :] = tangent

            if (
                np.any(weights == 0.0)
                or not np.all(np.isfinite(weights))
                or not _all_finite(J)
            ):
                break

            # Row scaling: A = diag(1 / weights) * J.
            A = _row_scale(J, weights)

            try:
                factorization = _factorize(A)
            except (RuntimeError, ValueError):
                break

            if check_singular and singularity_check is not None:
                if singularity_check(A, factorization):
                    break

        # --------------------------------------------------------
        # Calculate the Newton direction
        # --------------------------------------------------------
        scaled_phi = phi / weights

        if moore_penrose:

            rhs = np.column_stack([
                scaled_phi,
                e_last / weights,
            ])

            try:
                D = _solve(factorization, rhs)
            except (RuntimeError, ValueError):
                break

            coeff_del = D[:, 0]
            tangent = D[:, 1]

            tangent_norm = np.linalg.norm(tangent)

            if not np.isfinite(tangent_norm) or tangent_norm == 0.0:
                break

            tangent /= tangent_norm

        else:
            try:
                coeff_del = _solve(factorization, scaled_phi)
            except (RuntimeError, ValueError):
                break

        coeff_dist = np.linalg.norm(coeff_del)

        if not np.isfinite(coeff_dist):
            break

        # --------------------------------------------------------
        # Weak line search with affine stopping criterion
        # --------------------------------------------------------
        lam = 1.0

        for probe in range(max_probes):

            coeff_new = coeff - lam * coeff_del

            phi_new = np.asarray(
                residual(coeff_new, tangent),
                dtype=float,
            ).ravel()

            if phi_new.size != num_variables:
                raise ValueError("Incompatible residual dimension.")

            if not np.all(np.isfinite(phi_new)):
                new_dist = np.inf
            else:
                try:
                    new_dist = np.linalg.norm(
                        _solve(factorization, phi_new / weights)
                    )
                except (RuntimeError, ValueError):
                    new_dist = np.inf

            if new_dist < 0.9 * coeff_dist:
                break

            lam *= 0.5

        # Retain the last trial, as in the MATLAB implementation.
        coeff = coeff_new
        phi = phi_new

        need_global_jacobian = new_dist > 0.1 * coeff_dist

        # --------------------------------------------------------
        # Convergence and final tangent calculation
        # --------------------------------------------------------
        if new_dist < newton_rel_tol:

            J = jacobian(coeff, tangent)

            if J is None:
                break

            J = _as_matrix(J)

            if J.shape != (num_variables, num_variables):
                raise ValueError("Incompatible global Jacobian dimensions.")

            weights = _row_max_abs(J)
            weights[-1] = 1.0

            J = J.copy()
            J[-1, :] = tangent

            if (
                np.any(weights == 0.0)
                or not np.all(np.isfinite(weights))
                or not _all_finite(J)
            ):
                break

            A = _row_scale(J, weights)

            try:
                factorization = _factorize(A)

                if check_singular and singularity_check is not None:
                    if singularity_check(A, factorization):
                        break

                tangent = _solve(factorization, e_last / weights)

            except (RuntimeError, ValueError):
                break

            tangent_norm = np.linalg.norm(tangent)

            if not np.isfinite(tangent_norm) or tangent_norm == 0.0:
                break

            tangent /= tangent_norm

            return tmesh0, coeff, tangent, iteration

    # ------------------------------------------------------------
    # Corrector failed
    # ------------------------------------------------------------
    return (
        None,
        np.empty(0),
        np.empty(0),
        iteration if "iteration" in locals() else 0,
    )



def newton_solver_bvp(
    tmesh0,
    coeff0,
    residual,
    jacobian,
    *,
    max_newton_iter=20,
    max_probes=10,
    newton_rel_tol=1e-8,
    check_singular=True,
    singularity_check=None,
):
    """
    Newton solver for a collocation BVP without continuation.

    Parameters
    ----------
    tmesh0 : MultiArcMesh or array_like
        Current mesh. It is returned unchanged.
    coeff0 : ndarray
        Initial coefficient vector.
    residual : callable
        residual(coeff) -> ndarray
        Evaluates the BVP residual.
    jacobian : callable
        jacobian(coeff) -> matrix
        Evaluates the square BVP Jacobian.
    max_newton_iter : int
        Maximum number of Newton iterations.
    max_probes : int
        Maximum number of line-search probes.
    newton_rel_tol : float
        Convergence tolerance for the scaled Newton correction.
    check_singular : bool
        Whether to perform the optional singularity check.
    singularity_check : callable or None
        Optional callback singularity_check(A, factorization).
        It should return True if A is considered singular.

    Returns
    -------
    tmesh, coeff, iterations
        On success, the corrected coefficients.
        On failure, the mesh and coefficient vector are empty.
    """

    coeff = np.asarray(coeff0, dtype=float).ravel().copy()

    num_variables = coeff.size

    if num_variables == 0:
        raise ValueError("The coefficient vector must not be empty.")

    if max_newton_iter < 1 or max_probes < 1:
        raise ValueError("Iteration and probe limits must be positive.")

    # ------------------------------------------------------------
    # Initial residual
    # ------------------------------------------------------------

    phi = np.asarray(residual(coeff), dtype=float).ravel()

    if phi.size != num_variables:
        raise ValueError(
            "The residual and coefficient vector must have equal dimensions."
        )

    if not np.all(np.isfinite(phi)):
        return None, np.empty(0), 0

    # ------------------------------------------------------------
    # Newton iteration
    # ------------------------------------------------------------

    for iteration in range(1, max_newton_iter + 1):

        # --------------------------------------------------------
        # Assemble the global Jacobian
        # --------------------------------------------------------

        J = jacobian(coeff)

        if J is None:
            break

        J = _as_matrix(J)

        if J.shape != (num_variables, num_variables):
            raise ValueError(
                "The BVP Jacobian must be square and have dimensions "
                "(num_variables, num_variables)."
            )

        # --------------------------------------------------------
        # Row scaling
        # --------------------------------------------------------

        weights = _row_max_abs(J)

        if (
            np.any(weights == 0.0)
            or not np.all(np.isfinite(weights))
            or not _all_finite(J)
        ):
            break

        A = _row_scale(J, weights)

        if not np.all(np.isfinite(phi)):
            break

        scaled_phi = phi / weights

        # --------------------------------------------------------
        # Factorize the scaled Jacobian
        # --------------------------------------------------------

        try:
            factorization = _factorize(A)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            break

        if check_singular and singularity_check is not None:
            if singularity_check(A, factorization):
                break

        # --------------------------------------------------------
        # Calculate the Newton direction
        #
        # J * delta = phi
        # coeff_new = coeff - delta
        # --------------------------------------------------------

        try:
            coeff_del = _solve(factorization, scaled_phi)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            break

        coeff_dist = np.linalg.norm(coeff_del)

        if not np.isfinite(coeff_dist):
            break

        # --------------------------------------------------------
        # Convergence check
        # --------------------------------------------------------

        if coeff_dist < newton_rel_tol:
            return tmesh0, coeff, iteration

        # --------------------------------------------------------
        # Line search
        # --------------------------------------------------------

        lam = 1.0

        for probe in range(max_probes):

            coeff_new = coeff - lam * coeff_del

            phi_new = np.asarray(
                residual(coeff_new),
                dtype=float,
            ).ravel()

            if phi_new.size != num_variables:
                raise ValueError("Incompatible residual dimension.")

            if not np.all(np.isfinite(phi_new)):
                new_dist = np.inf
            else:
                try:
                    new_dist = np.linalg.norm(
                        _solve(factorization, phi_new / weights)
                    )
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    new_dist = np.inf

            if new_dist < 0.9 * coeff_dist:
                break

            lam *= 0.5

        # Retain the last trial, as in the original corrector.
        coeff = coeff_new
        phi = phi_new

    # ------------------------------------------------------------
    # Newton iteration failed
    # ------------------------------------------------------------

    return None, np.empty(0), iteration

# ================================================================
# Linear algebra helpers
# ================================================================

def _as_matrix(J):
    if sparse.issparse(J):
        return J.tocsc()
    return np.asarray(J, dtype=float)


def _row_max_abs(J):
    if sparse.issparse(J):
        return np.asarray(
            abs(J).max(axis=1).toarray()
        ).ravel()

    return np.max(np.abs(J), axis=1)


def _all_finite(J):
    if sparse.issparse(J):
        return np.all(np.isfinite(J.data))

    return np.all(np.isfinite(J))


def _row_scale(J, weights):
    if sparse.issparse(J):
        return (sparse.diags(1.0 / weights) @ J).tocsc()

    return J / weights[:, None]


def _factorize(A):
    if sparse.issparse(A):
        return ("sparse", splu(A.tocsc()))

    return ("dense", lu_factor(A))


def _solve(factorization, rhs):
    kind, factor = factorization

    if kind == "sparse":
        return factor.solve(np.asarray(rhs, dtype=float))

    return lu_solve(factor, np.asarray(rhs, dtype=float))
