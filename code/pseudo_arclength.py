# pseudo_arclength.py

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Numerical Jacobian
# ============================================================

def numerical_jacobian(G, z, h=1e-6):
    """Compute a centered finite-difference Jacobian."""
    z = np.asarray(z, dtype=float)
    residual = np.asarray(G(z), dtype=float).reshape(-1)

    J = np.empty((residual.size, z.size))

    for j in range(z.size):
        dz = np.zeros_like(z)
        dz[j] = h

        J[:, j] = (
            np.asarray(G(z + dz)).reshape(-1)
            - np.asarray(G(z - dz)).reshape(-1)
        ) / (2.0 * h)

    return J


# ============================================================
# Gradient of the equilibrium equation
# ============================================================

def make_jacobian(F, DF=None, h=1e-6):
    """Construct a validated Jacobian evaluator."""

    def jacobian(z):

        J = (
            DF(z)
            if DF is not None
            else numerical_jacobian(F, z, h=h)
        )

        if J.ndim == 1:
            J = J.reshape(1, -1)

        if J.ndim != 2 or J.shape[1] != z.size:
            raise ValueError(
                f"Incompatible Jacobian shape {J.shape} "
                f"for point dimension {z.size}."
            )

        if not np.all(np.isfinite(J)):
            raise ValueError("Jacobian contains non-finite values.")

        return J

    return jacobian


# ============================================================
# Tangent computation
# ============================================================

def tangent_vector(z, jacobian, reference):
    """Compute a unit tangent oriented consistently with reference."""
    J = np.vstack([
        jacobian(z),
        reference,
    ])

    rhs = np.zeros(len(reference))
    rhs[-1] = 1.0

    tangent = np.linalg.solve(J, rhs)

    norm = np.linalg.norm(tangent)

    if not np.isfinite(norm) or norm < 1e-14:
        raise RuntimeError("Cannot determine tangent.")

    tangent /= norm

    if np.dot(tangent, reference) < 0:
        tangent = -tangent

    return tangent


# ============================================================
# Newton method
# ============================================================
def newton_system(
    z0,
    *,
    F,
    jacobian,
    tangent,
    z_pred,
    moore_penrose=False,
    line_search=True,
    tol=1e-10,
    max_iter=20,
    max_backtracks=12,
    armijo=1e-4,
    backtrack_factor=0.5,
    min_step=1e-8,
):
    """Correct a predictor using damped Newton's method.

    Standard continuation:
        The tangent is fixed during Newton iterations and updated
        once at the converged solution.

    Moore-Penrose continuation:
        The tangent is updated after every accepted Newton step.

    Uses an Armijo backtracking line search on the augmented
    residual norm.

    Returns
    -------
    z, tangent, iterations
    """

    z = np.asarray(z0, dtype=float).copy()
    tangent = np.asarray(tangent, dtype=float).copy()
    z_pred = np.asarray(z_pred, dtype=float)

    if tangent.shape != z.shape or z_pred.shape != z.shape:
        raise ValueError("Invalid tangent or predictor dimension.")

    if not 0.0 < armijo < 1.0:
        raise ValueError("armijo must lie between 0 and 1.")

    if not 0.0 < backtrack_factor < 1.0:
        raise ValueError("backtrack_factor must lie between 0 and 1.")

    if min_step <= 0.0:
        raise ValueError("min_step must be positive.")

    # --------------------------------------------------------
    # Augmented residual
    # --------------------------------------------------------

    def residual_at(z, tangent):
        return np.r_[
            np.asarray(F(z), dtype=float).reshape(-1),
            np.dot(tangent, z - z_pred),
        ]

    # --------------------------------------------------------
    # Newton iterations
    # --------------------------------------------------------

    for k in range(max_iter):

        residual = residual_at(z, tangent)

        residual_norm = np.linalg.norm(residual, ord=np.inf)

        # ----------------------------------------------------
        # Convergence check
        # ----------------------------------------------------

        if residual_norm < tol:

            if not moore_penrose:
                tangent = tangent_vector(z, jacobian, tangent)

            return z, tangent, k

        # ----------------------------------------------------
        # Augmented Jacobian
        # ----------------------------------------------------
        
        J = np.vstack([jacobian(z), tangent])
        
        if not np.all(np.isfinite(J)):
            raise ValueError("Jacobian contains non-finite values.")
        
        delta = np.linalg.solve(J, -residual)
        
        if line_search:
            phi = 0.5 * np.dot(residual, residual)
        
            step = 1.0
            accepted = False
        
            for _ in range(max_backtracks + 1):
                z_trial = z + step * delta
                residual_trial = residual_at(z_trial, tangent)
                phi_trial = 0.5 * np.dot(residual_trial, residual_trial)
        
                if (
                    np.all(np.isfinite(residual_trial))
                    and phi_trial
                    <= phi - armijo * step * np.dot(residual, residual)
                ):
                    accepted = True
                    break
        
                step *= backtrack_factor
        
                if step < min_step:
                    break
        
            if not accepted:
                raise RuntimeError(
                    "Newton line search failed to find "
                    "a sufficient decrease."
                )
        
            z = z_trial
        
        else:
            # Standard undamped Newton step
            z += delta
        
        if moore_penrose:
            tangent = tangent_vector(z, jacobian, tangent)
    
    # --------------------------------------------------------
    # Final convergence check
    # --------------------------------------------------------

    residual = residual_at(z, tangent)

    if np.linalg.norm(residual, ord=np.inf) < tol:

        if not moore_penrose:
            tangent = tangent_vector(z, jacobian, tangent)

        return z, tangent, max_iter

    raise RuntimeError(
        "Newton method did not converge within max_iter."
    )

# ============================================================
# Fold refinement
# ============================================================

def locate_fold(
    F,
    z_left,
    tangent_left,
    z_right,
    tangent_right,
    jacobian,
    tol=1e-10,
    max_iter=20,
    max_test_iters=10,
    test_tol=1e-8,
    var_tol=1e-8,
):
    """Locate a fold using interpolation and Newton correction."""
    z_left = np.asarray(z_left, dtype=float).copy()
    z_right = np.asarray(z_right, dtype=float).copy()

    tangent_left = np.asarray(tangent_left, dtype=float).copy()
    tangent_right = np.asarray(tangent_right, dtype=float).copy()

    # Fold test function
    phi_left = tangent_left[-1]
    phi_right = tangent_right[-1]

    if phi_left * phi_right >= 0:
        raise ValueError("The fold is not bracketed.")

    # Ensure consistent tangent orientation
    if np.dot(tangent_left, tangent_right) < 0:
        tangent_right = -tangent_right

    p = 1.0

    for i in range(1, max_test_iters + 1):

        # ----------------------------------------------------
        # 1. Interpolate within the bracket
        # ----------------------------------------------------

        denominator = phi_left - phi_right

        if abs(denominator) < 1e-14:
            alpha = 0.5
        else:
            alpha = abs(phi_left / denominator) ** p

        alpha = np.clip(alpha, 0.0, 1.0)

        z_guess = z_left + alpha * (z_right - z_left)

        tangent_guess = (
            (1.0 - alpha) * tangent_left
            + alpha * tangent_right
        )
        tangent_guess /= np.linalg.norm(tangent_guess)

        # ----------------------------------------------------
        # 2. Correct the interpolated point with Newton
        # ----------------------------------------------------

        try:
            z_new, tangent_new, _ = newton_system(
                z_guess,
                F=F,
                jacobian=jacobian,
                tangent=tangent_guess,
                z_pred=z_guess,
                line_search=False,
                moore_penrose=False,
                tol=tol,
                max_iter=max_iter,
            )

        except (RuntimeError, np.linalg.LinAlgError):
            return None, None, i

        # ----------------------------------------------------
        # 3. Evaluate the fold test function
        # ----------------------------------------------------

        phi_new = tangent_new[-1]

        if not np.isfinite(phi_new):
            return None, None, i

        dist_left = np.linalg.norm(z_new - z_left)
        dist_right = np.linalg.norm(z_new - z_right)
        bracket_width = np.linalg.norm(z_right - z_left)

        if (
            abs(phi_new) <= test_tol
            or bracket_width <= var_tol
            or min(dist_left, dist_right) <= var_tol
        ):
            return z_new, tangent_new, i

        # ----------------------------------------------------
        # 4. Update the bracket
        # ----------------------------------------------------

        if np.sign(phi_new) == np.sign(phi_right):
            z_right = z_new
            tangent_right = tangent_new
            phi_right = phi_new
            p = 1.02
        else:
            z_left = z_new
            tangent_left = tangent_new
            phi_left = phi_new
            p = 0.98

    return None, None, max_test_iters


def initialize_continuation(
    F,
    z_guess,
    DF=None,
    tangent0=None,
    admissibility=None,
    tol=1e-10,
    max_iter=20,
    h=1e-6,
    admissibility_tol=1e-8,
):
    """Correct the initial point and compute its continuation tangent.

    If tangent0 is not provided, try all coordinate unit vectors
    until a valid equilibrium and tangent are found.
    """

    z_guess = np.asarray(z_guess, dtype=float).copy()
    n = len(z_guess)

    jacobian = make_jacobian(F, DF, h)

    # --------------------------------------------------------
    # Candidate initial tangent directions
    # --------------------------------------------------------

    if tangent0 is None:
        tangent_candidates = np.eye(n)
    else:
        tangent_candidates = [
            np.asarray(tangent0, dtype=float).copy()
        ]

    errors = []

    # --------------------------------------------------------
    # Try each candidate direction
    # --------------------------------------------------------

    for tangent_init in tangent_candidates:

        if tangent_init.shape != z_guess.shape:
            raise ValueError("Invalid initial tangent dimension.")

        norm = np.linalg.norm(tangent_init)

        if not np.isfinite(norm) or norm < 1e-14:
            raise ValueError("Initial tangent must be nonzero.")

        tangent_init /= norm

        try:

            # ------------------------------------------------
            # Correct initial point using Newton's method
            # ------------------------------------------------

            z, tangent, _ = newton_system(
                z_guess,
                F=F,
                jacobian=jacobian,
                tangent=tangent_init,
                z_pred=z_guess,
                moore_penrose=False,
                line_search=False,
                tol=tol,
                max_iter=max_iter,
            )

            # ------------------------------------------------
            # Validate corrected solution
            # ------------------------------------------------

            residual_F = np.asarray(F(z)).reshape(-1)

            if (
                not np.all(np.isfinite(z))
                or not np.all(np.isfinite(residual_F))
                or np.linalg.norm(residual_F, ord=np.inf) > tol
            ):
                raise RuntimeError(
                    "Initial point does not satisfy F = 0."
                )

            # ------------------------------------------------
            # Check admissibility
            # ------------------------------------------------

            if admissibility is not None:

                margin = float(admissibility(z))

                if (
                    not np.isfinite(margin)
                    or margin < -admissibility_tol
                ):
                    raise ValueError(
                        f"Initial point is inadmissible: "
                        f"margin={margin:.3e}"
                    )

            # ------------------------------------------------
            # Successful initialization
            # ------------------------------------------------

            return z, tangent

        except Exception as exc:
            errors.append(str(exc))

    # --------------------------------------------------------
    # No candidate succeeded
    # --------------------------------------------------------

    raise RuntimeError(
        "Failed to initialize continuation using all "
        f"{len(tangent_candidates)} tangent candidates.\n"
        + "\n".join(errors)
    )
# ============================================================
# Pseudo-arclength continuation
# ============================================================


def pseudo_arclength(
    F,
    z0,
    DF=None,
    admissibility=None,
    tangent0=None,
    moore_penrose=True,
    ds=0.05,
    min_ds=1e-6,
    max_ds=0.05,
    n_steps=100,
    backwards=False,
    tol=1e-10,
    max_iter=20,
    h=1e-6,
    admissibility_tol=0.0,
    detect_closed=True,
    closure_tol=None,
    min_closure_steps=10,
    detect_folds=True,
    line_search=True,
    fold_tol=1e-8,
    min_tangent_alignment=0.9,
    ds_dec_fac=0.5,
    ds_inc_fac=1.25,
):
    """Trace F(z) = 0 using pseudo-arclength continuation.

    Refined limit points are inserted into the branch array.

    The continuation parameter is assumed to be the last
    component of z.

    Returns
    -------
    branch : ndarray
        Continuation points, including refined limit points.

    info : list of dict
        Records for the initial point, detected limit points,
        final point, and continuation status.

    tangent_branch : ndarray
        Tangents corresponding to the points in branch.
    """

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    z_guess = np.asarray(z0, dtype=float)

    if z_guess.ndim != 1 or not np.all(np.isfinite(z_guess)):
        raise ValueError("z0 must be a finite vector.")

    if ds <= 0 or min_ds <= 0 or min_ds > ds:
        raise ValueError("Invalid step sizes.")

    if max_ds < ds:
        raise ValueError("max_ds must be greater than or equal to ds.")

    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative.")

    if not 0 < ds_dec_fac < 1:
        raise ValueError("ds_dec_fac must lie between 0 and 1.")

    if ds_inc_fac <= 1:
        raise ValueError("ds_inc_fac must be greater than 1.")

    if closure_tol is None:
        closure_tol = ds

    if closure_tol <= 0 or min_closure_steps < 1:
        raise ValueError("Invalid closure parameters.")

    # --------------------------------------------------------
    # Initialize continuation
    # --------------------------------------------------------

    jacobian = make_jacobian(F, DF, h)

    z, tangent = initialize_continuation(
        F,
        z_guess,
        DF=DF,
        tangent0=tangent0,
        admissibility=admissibility,
        tol=tol,
        max_iter=max_iter,
        h=h,
        admissibility_tol=admissibility_tol,
    )

    if backwards:
        tangent = -tangent

    z_initial = z.copy()
    tangent_initial = tangent.copy()

    branch_points = [z.copy()]
    tangent_points = [tangent.copy()]

    info = [
        {
            "type": "initial",
            "index": 0,
            "z": z.copy(),
        }
    ]

    status = "completed"
    message = "Continuation completed successfully."

    failure_point = None
    failure_margin = None
    failure_ds = None
    fold_refinement_errors = []

    ds_current = ds

    # --------------------------------------------------------
    # Continuation loop
    # --------------------------------------------------------

    steps_completed = 0
    
    for k in range(n_steps):
        accepted = False
        last_point = None
        last_margin = None
        last_error = None

        # ----------------------------------------------------
        # Predictor-corrector with step-size adaptation
        # ----------------------------------------------------

        while ds_current >= min_ds:

            z_pred = z + ds_current * tangent

            try:
                z_new, tangent_new, num_iter = newton_system(
                    z_pred,
                    F=F,
                    jacobian=jacobian,
                    tangent=tangent,
                    z_pred=z_pred,
                    moore_penrose=moore_penrose,
                    line_search=line_search,
                    tol=tol,
                    max_iter=max_iter,
                )

            except (RuntimeError, np.linalg.LinAlgError) as err:
                last_error = str(err)
                ds_current *= ds_dec_fac
                continue

            # ------------------------------------------------
            # Check tangent orientation
            # ------------------------------------------------

            alignment = np.dot(tangent, tangent_new)

            if alignment < min_tangent_alignment:
                ds_current *= ds_dec_fac
                continue

            # ------------------------------------------------
            # Check admissibility
            # ------------------------------------------------

            if admissibility is not None:

                margin = float(admissibility(z_new))

                if margin < -admissibility_tol:
                    last_point = z_new.copy()
                    last_margin = margin
                    ds_current *= ds_dec_fac
                    continue

            accepted = True
            break

        # ----------------------------------------------------
        # Handle failed continuation step
        # ----------------------------------------------------

        if not accepted:

            if last_point is not None:
                status = "admissibility_boundary"
                message = "No admissible point found at min_ds."
            else:
                status = "corrector_failure"
                message = f"Newton corrector failed: {last_error}"

            failure_point = last_point
            failure_margin = last_margin
            failure_ds = ds_current

            break

        # ----------------------------------------------------
        # Store previous accepted point
        # ----------------------------------------------------

        z_previous = z.copy()
        tangent_previous = tangent.copy()

        z = z_new
        tangent = tangent_new
        
        steps_completed += 1
        
        # ----------------------------------------------------
        # Detect and refine folds
        # ----------------------------------------------------

        if detect_folds:

            phi_previous = tangent_previous[-1]
            phi_current = tangent[-1]

            if phi_previous * phi_current < 0:

                z_fold, tangent_fold, fold_iters = locate_fold(
                    F,
                    z_previous,
                    tangent_previous,
                    z,
                    tangent,
                    jacobian,
                    tol=tol,
                    max_iter=max_iter,
                    test_tol=fold_tol,
                )
                
                if z_fold is not None:

                    branch_points.append(z_fold.copy())
                    tangent_points.append(tangent_fold.copy())

                    info.append({
                        "type": "limit_point",
                        "index": len(branch_points) - 1,
                        "z": z_fold.copy(),
                        "iterations": fold_iters,
                    })

                else:

                    fold_refinement_errors.append({
                        "step": k + 1,
                        "iterations": fold_iters,
                        "message": "Fold refinement did not converge.",
                    })

        # ----------------------------------------------------
        # Append regular continuation point
        # ----------------------------------------------------

        branch_points.append(z.copy())
        tangent_points.append(tangent.copy())

        # ----------------------------------------------------
        # Adapt continuation step size
        # ----------------------------------------------------

        if num_iter <= 3:
            ds_current = min(
                max_ds,
                ds_current * ds_inc_fac,
            )

        # ----------------------------------------------------
        # Detect closed solution curve
        # ----------------------------------------------------

        if detect_closed and k + 1 >= min_closure_steps:

            distance = np.linalg.norm(z - z_initial)
            alignment = np.dot(tangent, tangent_initial)

            if (
                distance < closure_tol
                and alignment > min_tangent_alignment
            ):

                status = "closed"
                message = (
                    f"Closed solution curve detected "
                    f"after {k + 1} steps."
                )

                print(message)
                break

    # --------------------------------------------------------
    # Assemble output arrays
    # --------------------------------------------------------

    branch = np.asarray(branch_points)
    tangent_branch = np.asarray(tangent_points)

    # --------------------------------------------------------
    # Append final point record
    # --------------------------------------------------------

    info.append({
        "type": "final",
        "index": len(branch) - 1,
        "z": branch[-1].copy(),
    })

    # --------------------------------------------------------
    # Append continuation status
    # --------------------------------------------------------

    status_info = {
        "status": status,
        "message": message,
        "steps_completed": steps_completed,
        "ds": ds_current,
        "failure_point": failure_point,
        "failure_margin": failure_margin,
        "failure_ds": failure_ds,
        "fold_refinement_errors": fold_refinement_errors,
    }
    
    return branch, info, tangent_branch, status_info

# ============================================================
# Example: Fold in the solution branch
# ============================================================

def F(x, mu):
    """Evaluate the example equilibrium equation.
    
        The equation ``x**3 - x + mu = 0`` has a solution branch
        ``mu = x - x**3`` and two fold points where ``dF/dx = 0``.
    
        Parameters
        ----------
        x : float
            State variable.
        mu : float
            Continuation parameter.
    
        Returns
        -------
        float
            Equilibrium residual.
        """
    return x**3 - x + mu


def DF(x, mu):
    """Return the jacobian of the example equilibrium equation.
    
        The entries are ordered as derivatives with respect to ``x`` and
        ``mu``, matching the vector convention ``z = [x, mu]``.
    
        Parameters
        ----------
        x : float
            State variable.
        mu : float
            Continuation parameter.
    
        Returns
        -------
        ndarray
            Gradient ``[3*x**2 - 1, 1]``.
        """
    return np.array([3*x**2 - 1, 1])


def F_cont(z):
    """Evaluate the example equilibrium equation using a vector argument.
    
        Unpacks ``z = [x, mu]`` and calls the scalar-argument model function
        ``F(x, mu)``. This adapter matches the interface expected by the
        continuation algorithm.
    
        Parameters
        ----------
        z : array_like
            State and continuation parameter.
    
        Returns
        -------
        float
            Equilibrium residual.
        """
    x, mu = z
    return F(x, mu)


def DF_cont(z):
    """Evaluate the example Jacobian using a vector argument.
    
        Unpacks ``z = [x, mu]`` and calls ``DF(x, mu)``. This adapter matches
        the Jacobian interface expected by the continuation algorithm.
    
        Parameters
        ----------
        z : array_like
            State and continuation parameter.
    
        Returns
        -------
        ndarray
            Gradient of the equilibrium equation.
        """
    x, mu = z
    return DF(x, mu)


if __name__ == "__main__":

    # Initial solution
    z0 = np.array([-1.0, 0.0])

    # Run continuation
    branch, info, tangent_branch, _ = pseudo_arclength(
        F_cont,
        z0,
        DF=DF_cont,
        tangent0=None,  # Calculate tangent automatically
        ds=0.05,
        n_steps=60,
        backwards=False,
    )

    # Display results
    print("\nPSEUDO-ARCLENGTH CONTINUATION")
    print(f"{'k':>3} {'x':>12} {'mu':>12}")
    print("-" * 30)

    for k, (x, mu) in enumerate(branch):
        print(f"{k:3d} {x:12.6f} {mu:12.6f}")

    # Display continuation information
    print("\nCONTINUATION INFO")
    print(f"{'Type':<15} {'Index':>5} {'x':>12} {'mu':>12}")
    print("-" * 46)

    for item in info:
        x, mu = item["z"]
        print(
            f"{item['type']:<15} "
            f"{item['index']:5d} "
            f"{x:12.6f} "
            f"{mu:12.6f}"
        )

    # Exact solution branch
    x = branch[:, 0]
    mu = branch[:, 1]

    x_exact = np.linspace(x.min(), x.max(), 500)
    mu_exact = x_exact - x_exact**3

    # Exact fold points
    x_fold = np.array([-1, 1]) / np.sqrt(3)
    mu_fold = x_fold - x_fold**3

    # Computed limit points from info
    limit_points = np.array([
        item["z"]
        for item in info
        if item["type"] == "limit_point"
    ])

    # Plot solution branch
    plt.figure(figsize=(7, 5))

    plt.plot(
        mu, x, "o-",
        markersize=3,
        label="Computed branch",
    )

    plt.plot(
        mu_exact, x_exact, "--",
        label=r"Exact branch: $\mu=x-x^3$",
    )


    if len(limit_points) > 0:
        plt.plot(
            limit_points[:, 1],
            limit_points[:, 0],
            "ro",
            label="Computed limit points",
        )

    plt.xlabel(r"Parameter $\mu$")
    plt.ylabel(r"State $x$")
    plt.title("Pseudo-Arclength Continuation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()