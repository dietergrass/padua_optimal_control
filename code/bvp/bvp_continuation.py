
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import matplotlib.pyplot as plt

from newton_corrector import newton_corrector_bvp
from bvp_collocation import calcres_bvp4c, calcresjac_bvp4c
from mesh_adaptation import (
    mesh_adaptation_bvp4c,
    interpolate_continuation_tangent,
    estimate_mesh_error,
    transfer_solution_to_mesh,
    mesh_error_estimator,
)

def _unpack_coefficients(coeff, mesh, num_ode):
    """Split the coefficient vector into the solution and free parameters."""

    coeff = np.asarray(coeff, dtype=float)
    num_y = num_ode * mesh.num_points

    y = coeff[:num_y].reshape(
        (num_ode, mesh.num_points),
        order="F",
    )
    freepar = coeff[num_y:]

    return y, freepar


def _pack_coefficients(y, freepar):
    """Combine the solution and free parameters into one vector."""

    return np.concatenate([
        np.asarray(y, dtype=float).ravel(order="F"),
        np.atleast_1d(np.asarray(freepar, dtype=float)),
    ])


def _make_bvp_functions(mesh, problem, num_ode, fd_eps=1e-6):
    """
    Construct the BVP residual and Jacobian callbacks.

    The residual has n-1 components and the Jacobian has shape
    (n-1, n), where n is the coefficient-vector dimension.
    """

    def residual_bvp(coeff):
        y, freepar = _unpack_coefficients(coeff, mesh, num_ode)

        residual, _, _ = calcres_bvp4c(
            mesh,
            problem,
            y,
            freepar,
        )

        return residual

    def jacobian_bvp(coeff):
        y, freepar = _unpack_coefficients(coeff, mesh, num_ode)

        _, F, Fmid = calcres_bvp4c(
            mesh,
            problem,
            y,
            freepar,
        )

        return calcresjac_bvp4c(
            mesh,
            problem,
            y,
            freepar,
            F,
            Fmid,
            fd_eps=fd_eps,
        )

    return residual_bvp, jacobian_bvp


def _make_corrector_callbacks(
    residual_bvp,
    jacobian_bvp,
    predictor,
):
    """
    Add the pseudo-arclength equation to the BVP residual.

    The corrector replaces the final Jacobian row by the tangent.
    """

    def residual(coeff, tangent):
        phi = residual_bvp(coeff)

        arc_residual = np.dot(
            tangent,
            coeff - predictor,
        )

        return np.concatenate([phi, [arc_residual]])

    def jacobian(coeff, tangent):
        J = jacobian_bvp(coeff)

        # The Newton corrector replaces this last row by tangent.
        zero_row = sparse.csr_matrix((1, J.shape[1]))

        return sparse.vstack(
            [J, zero_row],
            format="csc",
        )

    return residual, jacobian


def _compute_tangent(J_bvp, reference):
    """
    Compute a normalized null vector of the BVP Jacobian.

    The reference vector determines the orientation.
    """

    n = J_bvp.shape[1]

    if J_bvp.shape[0] != n - 1:
        raise ValueError(
            "The BVP Jacobian must have one fewer row than columns."
        )

    reference = np.asarray(reference, dtype=float)

    if reference.shape != (n,):
        raise ValueError("Invalid reference tangent dimension.")

    J_aug = sparse.vstack(
        [
            J_bvp,
            sparse.csr_matrix(reference.reshape(1, -1)),
        ],
        format="csc",
    )

    rhs = np.zeros(n)
    rhs[-1] = 1.0

    tangent = splu(J_aug).solve(rhs)

    norm = np.linalg.norm(tangent)

    if not np.isfinite(norm) or norm == 0.0:
        raise RuntimeError("Cannot determine continuation tangent.")

    tangent /= norm

    if np.dot(tangent, reference) < 0.0:
        tangent = -tangent

    return tangent


def _is_admissible(problem, coeff, mesh, num_ode):
    """
    Evaluate the model-specific admissibility condition.

    The model callback receives a list of arc solutions,
    each having shape (num_ode, number_of_arc_points).
    """

    admissibility = getattr(problem, "admissibility", None)

    if admissibility is None:
        return True

    y, freepar = _unpack_coefficients(
        coeff,
        mesh,
        num_ode,
    )

    arc_solutions = [
        y[:, left:right + 1]
        for left, right in zip(
            mesh.left_idx,
            mesh.right_idx,
        )
    ]

    result = admissibility(
        arc_solutions,
        problem.modelpar,
    )

    if isinstance(result, dict):
        return bool(result.get("admissible", False))

    return bool(result)

def initialize_bvp_continuation(
    mesh,
    problem,
    coeff_guess,
    num_ode,
    *,
    continuation_index=-1,
    fd_eps=1e-6,
    tol=1e-8,
    max_iter=10,
    max_probes=5,
    
    admissibility_check_start_step=0,
):
    """
    Correct an initial BVP solution and compute its tangent.

    If no tangent is supplied, the selected coefficient coordinate
    is held fixed during the initial correction.
    """

    coeff_guess = np.asarray(coeff_guess, dtype=float).copy()

    residual_bvp, jacobian_bvp = _make_bvp_functions(
        mesh,
        problem,
        num_ode,
        fd_eps,
    )

    n = coeff_guess.size

    if not -n <= continuation_index < n:
        raise ValueError("Invalid continuation_index.")

    continuation_index %= n

    tangent0 = np.zeros(n)
    tangent0[continuation_index] = 1.0

    residual, jacobian = _make_corrector_callbacks(
        residual_bvp,
        jacobian_bvp,
        coeff_guess,
    )

    _, coeff, tangent, iterations = newton_corrector_bvp(
        mesh,
        coeff_guess,
        tangent0,
        residual,
        jacobian,
        max_newton_iter=max_iter,
        max_probes=max_probes,
        newton_rel_tol=tol,
        moore_penrose=False,
    )

    if coeff.size == 0:
        raise RuntimeError("Initial BVP correction failed.")

    if admissibility_check_start_step == 0:
        if not _is_admissible(problem, coeff, mesh, num_ode):
            raise ValueError("The initial BVP solution is inadmissible.")
    return coeff, tangent, iterations



def pseudo_arclength_bvp(
    mesh,
    problem,
    coeff0,
    num_ode,
    *,
    tangent0=None,
    continuation_index=-1,

    # Continuation parameters
    ds=0.05,
    min_ds=1e-6,
    max_ds=0.05,
    n_steps=100,
    backwards=False,

    # Newton corrector
    tol=1e-8,
    max_iter=10,
    max_probes=5,
    fd_eps=1e-6,

    # Step-size adaptation
    ds_dec_fac=0.5,
    ds_inc_fac=1.25,
    min_tangent_alignment=0.9,

    # Mesh adaptation
    adapt_mesh=False,
    mesh_rtol=1e-3,
    Nmax=1000,

    # Branch detection
    detect_closed=True,
    closure_tol=None,
    min_closure_steps=10,

    verbose=True,
    plot=False,

    exit_on_target=False,
    target_tol=1e-8,
    target_max_iters=20,
    
    admissibility_check_start_step=0,
    moore_penrose=True,
):
    """
    Trace a branch of BVP solutions using pseudo-arclength continuation.

    Mesh adaptation is performed after every accepted continuation
    point. The mesh is changed only if the maximum interval error
    exceeds mesh_rtol.

    The returned branch and tangent arrays are represented on the
    final mesh. Individual accepted points are internally stored
    together with their respective meshes.
    """

    # ============================================================
    # Validate input
    # ============================================================

    coeff0 = np.asarray(coeff0, dtype=float)

    if coeff0.ndim != 1 or not np.all(np.isfinite(coeff0)):
        raise ValueError(
            "coeff0 must be a finite one-dimensional vector."
        )

    if not (0.0 < min_ds <= ds <= max_ds):
        raise ValueError(
            "Require 0 < min_ds <= ds <= max_ds."
        )

    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative.")

    if not 0.0 < ds_dec_fac < 1.0:
        raise ValueError(
            "ds_dec_fac must lie between 0 and 1."
        )

    if ds_inc_fac <= 1.0:
        raise ValueError(
            "ds_inc_fac must be greater than 1."
        )

    if not -1.0 <= min_tangent_alignment <= 1.0:
        raise ValueError(
            "min_tangent_alignment must lie between -1 and 1."
        )

    if plot and problem.plot_solution is None:
        raise ValueError(
            "Plotting requested, but BVPProblem.plot_solution is not defined."
        )
        
    if adapt_mesh:
        if mesh_error_estimator is None:
            raise ValueError(
                "adapt_mesh=True requires mesh_error_estimator."
            )

        if mesh_rtol <= 0.0:
            raise ValueError("mesh_rtol must be positive.")

        if Nmax < mesh.num_points:
            raise ValueError(
                "Nmax cannot be smaller than the initial number "
                "of mesh points."
            )

    if closure_tol is None:
        closure_tol = ds

    # ============================================================
    # Initialize BVP functions
    # ============================================================

    residual_bvp, jacobian_bvp = _make_bvp_functions(
        mesh,
        problem,
        num_ode,
        fd_eps,
    )

    # ============================================================
    # Initialize the branch
    # ============================================================

    if tangent0 is None:

        coeff, tangent, initial_iterations = (
            initialize_bvp_continuation(
                mesh,
                problem,
                coeff0,
                num_ode,
                continuation_index=continuation_index,
                fd_eps=fd_eps,
                tol=tol,
                max_iter=max_iter,
                max_probes=max_probes,
                admissibility_check_start_step=admissibility_check_start_step,
            )
        )

    else:

        coeff = coeff0.copy()
        tangent = np.asarray(tangent0, dtype=float).copy()

        if tangent.shape != coeff.shape:
            raise ValueError(
                "Invalid initial tangent dimension."
            )

        norm = np.linalg.norm(tangent)

        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError(
                "Initial tangent must be nonzero."
            )

        tangent /= norm

        # Correct the initial point in the supplied tangent plane.
        residual, jacobian = _make_corrector_callbacks(
            residual_bvp,
            jacobian_bvp,
            coeff,
        )

        _, coeff, tangent, initial_iterations = (
            newton_corrector_bvp(
                mesh,
                coeff,
                tangent,
                residual,
                jacobian,
                max_newton_iter=max_iter,
                max_probes=max_probes,
                newton_rel_tol=tol,
                moore_penrose=moore_penrose,
            )
        )

        if coeff.size == 0:
            raise RuntimeError(
                "Initial BVP correction failed."
            )

    plot_state = None
    
    if plot:
        plt.close('all')
        N = mesh.num_points
        nstate = num_ode * N
    
        y_initial = coeff[:nstate].reshape(
            (num_ode, N),
            order="F",
        )
    
        freepar_initial = coeff[nstate:]
    
        plot_state = problem.plot_solution(
            mesh,
            y_initial,
            freepar_initial,
            modelpar=problem.modelpar,
            plot_state=None,
            step=0,
        )       
    if backwards:
        tangent = -tangent

    coeff_initial = coeff.copy()
    tangent_initial = tangent.copy()
    initial_mesh = mesh

    # Store points and their corresponding meshes.
    branch_points = [coeff.copy()]
    tangent_points = [tangent.copy()]
    branch_meshes = [mesh]

    info = [{
        "type": "initial",
        "index": 0,
        "coeff": coeff.copy(),
        "iterations": initial_iterations,
    }]

    # ============================================================
    # Continuation status
    # ============================================================

    status = "completed"
    message = "Continuation completed successfully."

    failure_point = None
    failure_ds = None

    steps_completed = 0
    ds_current = ds

    mesh_changes = 0
    mesh_adaptation_failures = []

    # ============================================================
    # Target initialization
    # ============================================================
    
    target_initially_reached = False
    
    if exit_on_target:
    
        if problem.target_function is None:
            raise ValueError(
                "exit_on_target=True requires problem.target_function."
            )
    
        if target_tol <= 0.0:
            raise ValueError("target_tol must be positive.")
    
        if target_max_iters < 1:
            raise ValueError("target_max_iters must be positive.")
    
        target_function = lambda c: float(
            problem.target_function(c, problem.modelpar)
        )
    
        # Use the corrected initial solution, not coeff0.
        target_left = target_function(coeff)
    
        if not np.isfinite(target_left):
            raise ValueError(
                "The target function is not finite at the initial solution."
            )
    
        if abs(target_left) <= target_tol:
    
            target_initially_reached = True
    
            status = "target_reached"
            message = "Initial solution already satisfies the target."
        
    # ============================================================
    # Continuation loop
    # ============================================================

    for k in range(0 if target_initially_reached else n_steps):

        accepted = False
        last_error = None
        inadmissible_point = False

        # Save the previous accepted solution.
        coeff_previous = coeff.copy()
        tangent_previous = tangent.copy()

 
        # --------------------------------------------------------
        # Predictor-corrector loop
        # --------------------------------------------------------

        while ds_current >= min_ds:

            # Predictor
            predictor = coeff + ds_current * tangent

            residual, jacobian = _make_corrector_callbacks(
                residual_bvp,
                jacobian_bvp,
                predictor,
            )

            try:

                _, coeff_new, tangent_new, num_iter = (
                    newton_corrector_bvp(
                        mesh,
                        predictor,
                        tangent,
                        residual,
                        jacobian,
                        max_newton_iter=max_iter,
                        max_probes=max_probes,
                        newton_rel_tol=tol,
                        moore_penrose=moore_penrose,
                    )
                )

                if coeff_new.size == 0:
                    raise RuntimeError(
                        "Newton corrector failed."
                    )

            except (
                RuntimeError,
                ValueError,
                np.linalg.LinAlgError,
            ) as err:

                last_error = str(err)
                ds_current *= ds_dec_fac
                continue

            # ----------------------------------------------------
            # Tangent orientation
            # ----------------------------------------------------

            alignment = np.dot(tangent, tangent_new)

            if alignment < min_tangent_alignment:

                last_error = (
                    "Tangent orientation changed too much."
                )

                ds_current *= ds_dec_fac
                continue

            # ----------------------------------------------------
            # Model-specific admissibility
            # ----------------------------------------------------

            if k >= admissibility_check_start_step:

                if not _is_admissible(
                    problem,
                    coeff_new,
                    mesh,
                    num_ode,
                ):

                    inadmissible_point = True
                    failure_point = coeff_new.copy()

                    if verbose:
                        print(
                            f"Step {k}: inadmissible solution detected. "
                            f"Reducing continuation step width: "
                            f"{ds_current:.3e} -> "
                            f"{ds_current * ds_dec_fac:.3e}"
                        )

                    ds_current *= ds_dec_fac
                    continue

            # Accept the corrected point if admissibility
            # checking is not yet active or if the point is admissible.
            accepted = True
            break

        # --------------------------------------------------------
        # No acceptable point found
        # --------------------------------------------------------

        if not accepted:

            if inadmissible_point:

                status = "admissibility_boundary"
                message = (
                    "No admissible corrected point found "
                    "at min_ds."
                )

            else:

                status = "corrector_failure"
                message = (
                    last_error or "Newton corrector failed."
                )

            failure_ds = ds_current
            break
        
        # ========================================================
        # Accept the corrected point
        # ========================================================

    
        # Save the accepted point on the current mesh.
        # These copies also provide a rollback if remeshing fails.
        coeff_accepted = coeff_new.copy()
        tangent_accepted = tangent_new.copy()

        # ============================================================
        # Target detection and refinement
        # ============================================================
        
        if exit_on_target:
        
            target_current = target_function(coeff_accepted)
        
            if not np.isfinite(target_current):
                raise ValueError(
                    "The target function returned a non-finite value."
                )
        
            # --------------------------------------------------------
            # Check whether the target is bracketed
            # --------------------------------------------------------
        
            if target_left * target_current <= 0.0:
        
                # ----------------------------------------------------
                # Refine the target intersection
                # ----------------------------------------------------
        
                if abs(target_left) <= target_tol:
        
                    coeff_target = coeff_previous.copy()
                    tangent_target = tangent_previous.copy()
                    target_iters = 0
        
                elif abs(target_current) <= target_tol:
        
                    coeff_target = coeff_accepted.copy()
                    tangent_target = tangent_accepted.copy()
                    target_iters = 0
        
                else:
        
                    coeff_target, tangent_target, target_iters = locate_test(
                        tmesh0=mesh,
                    
                        residual_bvp=residual_bvp,
                        jacobian_bvp=jacobian_bvp,
                    
                        z_left=coeff_previous,
                        tangent_left=tangent_previous,
                    
                        z_right=coeff_accepted,
                        tangent_right=tangent_accepted,
                    
                        test_function=target_function,
                    
                        tol=tol,
                        max_newton_iter=max_iter,
                        max_probes=max_probes,
                        max_test_iters=target_max_iters,
                        test_tol=target_tol,
                    )
        
                # ----------------------------------------------------
                # Accept the refined target solution
                # ----------------------------------------------------
        
                if coeff_target is not None:
        
                    coeff = coeff_target.copy()
                    tangent = tangent_target.copy()
        
                    target_residual = target_function(coeff)
        
                    if abs(target_residual) <= target_tol:
        
                        status = "target_reached"
                        message = (
                            "Continuation target located successfully."
                        )
        
                        branch_points.append(coeff.copy())
                        tangent_points.append(tangent.copy())
                        branch_meshes.append(mesh)
        
                        steps_completed += 1
        
                        info.append({
                            "type": "target",
                            "index": len(branch_points) - 1,
                            "coeff": coeff.copy(),
                            "target_residual": target_residual,
                            "target_iterations": target_iters,
                        })
        
                        if verbose:
                            print(
                                f"\n"
                                f"Continuation target reached\n"
                                f"  target residual : {target_residual:.3e}\n"
                                f"  target iters    : {target_iters}\n"
                                f"  mesh points     : {mesh.num_points}\n"
                                f"{'-' * 45}"
                            )
        
                        break
        
                # ----------------------------------------------------
                # Target refinement failed
                # ----------------------------------------------------
        
                status = "target_refinement_failed"
                message = (
                    "Target crossing detected, but target refinement failed."
                )
        
                break
        
            # --------------------------------------------------------
            # Advance the left endpoint for the next step
            # --------------------------------------------------------
        
            target_left = target_current

        # ---------------------------------------------------------
        # Output after successful continuation step
        # ---------------------------------------------------------
        
        N = mesh.num_points
        nstate = num_ode * N
        
        y_current = coeff_accepted[:nstate].reshape(
            (num_ode, N),
            order="F",
        )
        
        freepar_current = coeff_accepted[nstate:]
        
        
        # Verbose output
        if verbose:
            print(
                f"\n"
                f"Continuation step : {k:4d}\n"
                f"  ds              : {ds_current:.3e}\n"
                f"  freepar         : {np.array2string(freepar_current, precision=6)}\n"
                f"  mesh points     : {N}\n"
                f"  Newton iters    : {num_iter}\n"
                f"{'-' * 45}"
            )        
        
        # --------------------------------------------------------
        # Update plot
        # --------------------------------------------------------
        
        if plot:
            plot_state = problem.plot_solution(
                mesh,
                y_current,
                freepar_current,
                modelpar=problem.modelpar,
                plot_state=plot_state,
                step=k,
            )
        # --------------------------------------------------------
        # Mesh adaptation
        # --------------------------------------------------------

        if adapt_mesh:

            try:

                (
                    mesh_new,
                    coeff_new,
                    tangent_new,
                    residual_new,
                    jacobian_new,
                    changed,
                ) = adapt_continuation_mesh(
                    mesh=mesh,
                    coeff=coeff_accepted,
                    tangent=tangent_accepted,
                    problem=problem,
                    num_ode=num_ode,
                    mesh_error_estimator=mesh_error_estimator,
                    mesh_rtol=mesh_rtol,
                    Nmax=Nmax,
                    fd_eps=fd_eps,
                )
                    
                if changed:

                    # Check admissibility on the adapted mesh.
                    if not _is_admissible(
                        problem,
                        coeff_new,
                        mesh_new,
                        num_ode,
                    ):
                        raise RuntimeError(
                            "Remeshed solution is inadmissible."
                        )

                    # Update the mesh and BVP functions together.
                    mesh = mesh_new
                    residual_bvp = residual_new
                    jacobian_bvp = jacobian_new

                    mesh_changes += 1

            except (
                RuntimeError,
                ValueError,
                np.linalg.LinAlgError,
                FloatingPointError,
            ) as err:

                # Remeshing is optional. Retain the already accepted
                # point on the original mesh if adaptation fails.
                coeff_new = coeff_accepted.copy()
                tangent_new = tangent_accepted.copy()

                mesh_adaptation_failures.append({
                    "step": k + 1,
                    "message": str(err),
                })
 
        
        
        # ========================================================
        # Store the accepted point
        # ========================================================

        coeff = coeff_new
        tangent = tangent_new

        branch_points.append(coeff.copy())
        tangent_points.append(tangent.copy())
        branch_meshes.append(mesh)

        steps_completed += 1

 
        # ========================================================
        # Adapt continuation step size
        # ========================================================

        if num_iter <= 3:

            ds_current = min(
                max_ds,
                ds_current * ds_inc_fac,
            )

        # ========================================================
        # Closed-branch detection
        # ========================================================

        if detect_closed and k + 1 >= min_closure_steps:

            # Compare the initial point on the current mesh.
            coeff_initial_current = transfer_solution_to_mesh(
                mesh,
                initial_mesh,
                coeff_initial,
                num_ode,
            )

            tangent_initial_current = (
                interpolate_continuation_tangent(
                    mesh,
                    initial_mesh,
                    tangent_initial,
                    num_ode,
                )
            )

            distance = np.linalg.norm(
                coeff - coeff_initial_current
            )

            alignment = np.dot(
                tangent,
                tangent_initial_current,
            )

            if (
                distance < closure_tol
                and alignment > min_tangent_alignment
            ):

                status = "closed"

                message = (
                    f"Closed solution branch detected "
                    f"after {k + 1} steps."
                )

                break

    
    # ============================================================
    # Information and status
    # ============================================================
    
    info.append({
        "type": "final",
        "index": len(branch_points) - 1,
        "coeff": branch_points[-1].copy(),
    })
    
    status_info = {
        "status": status,
        "message": message,
        "steps_completed": steps_completed,
        "ds": ds_current,
        "failure_point": failure_point,
        "failure_ds": failure_ds,
    
        # Mesh adaptation information
        "mesh_changes": mesh_changes,
        "mesh_adaptation_failures": mesh_adaptation_failures,
        "initial_num_points": initial_mesh.num_points,
        "final_num_points": mesh.num_points,
        "final_mesh": mesh,
        "mesh_history": branch_meshes,
    
        # Target information
        "target_enabled": exit_on_target,
        "target_reached": status == "target_reached",
        "target_residual": (
            target_function(branch_points[-1])
            if exit_on_target and status == "target_reached"
            else None
        ),
    }
    
    return branch_points, tangent_points, info, status_info

def adapt_continuation_mesh(
    mesh,
    coeff,
    tangent,
    problem,
    num_ode,
    *,
    mesh_error_estimator,
    mesh_rtol,
    Nmax,
    fd_eps=1e-6,
):
    """
    Adapt the mesh at an accepted continuation point.

    The mesh adaptation routine performs refinement/coarsening
    and interpolation. The continuation routine then transfers
    the tangent and rebuilds the BVP callbacks.

    Returns
    -------
    mesh_new, coeff_new, tangent_new,
    residual_new, jacobian_new, changed
    """

    # --------------------------------------------------
    # 1. Unpack the continuation coefficients
    # --------------------------------------------------

    nstate = num_ode * mesh.num_points

    y = coeff[:nstate].reshape(
        (num_ode, mesh.num_points),
        order="F",
    )

    freepar = coeff[nstate:].copy()

    # --------------------------------------------------
    # 2. Estimate interval errors
    # --------------------------------------------------

    interval_residual, F = estimate_mesh_error(
        mesh,
        y,
        problem,
        freepar,
        mesh_error_estimator,
    )

    # --------------------------------------------------
    # 3. Adapt mesh and interpolate solution
    # --------------------------------------------------

    mesh_new, y_new = mesh_adaptation_bvp4c(
        mesh,
        y,
        F,
        interval_residual,
        rtol=mesh_rtol,
        Nmax=Nmax,
    )

    # --------------------------------------------------
    # 4. Check whether mesh changed
    # --------------------------------------------------

    changed = (
        mesh_new.num_points != mesh.num_points
        or not np.array_equal(mesh_new.x, mesh.x)
    )

    if not changed:

        residual_bvp, jacobian_bvp = _make_bvp_functions(
            mesh,
            problem,
            num_ode,
            fd_eps,
        )

        return (
            mesh,
            coeff,
            tangent,
            residual_bvp,
            jacobian_bvp,
            False,
        )

    # --------------------------------------------------
    # 6. Reconstruct continuation coefficients
    # --------------------------------------------------

    coeff_new = np.concatenate([
        y_new.ravel(order="F"),
        freepar,
    ])

    # --------------------------------------------------
    # 7. Transfer continuation tangent
    # --------------------------------------------------

    tangent_new = interpolate_continuation_tangent(
        mesh_new,
        mesh,
        tangent,
        num_ode,
    )

    # --------------------------------------------------
    # 8. Rebuild BVP callbacks
    # --------------------------------------------------

    residual_new, jacobian_new = _make_bvp_functions(
        mesh_new,
        problem,
        num_ode,
        fd_eps,
    )

    # --------------------------------------------------
    # 9. Return adapted continuation point
    # --------------------------------------------------

    return (
        mesh_new,
        coeff_new,
        tangent_new,
        residual_new,
        jacobian_new,
        True,
    )

def evaluate_target(problem, coeff):
    if problem.target_function is None:
        return None

    if problem.target_value is None:
        raise ValueError(
            "target_value must be specified when target_function is provided."
        )

    value = problem.target_function(coeff, problem.modelpar)

    return float(value - problem.target_value)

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
                moore_penrose=False,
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