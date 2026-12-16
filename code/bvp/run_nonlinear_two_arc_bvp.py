
import numpy as np
import matplotlib.pyplot as plt

from mesh import MultiArcMesh
from nonlinear_two_arc_bvp import create_problem, initial_guess
from bvp_collocation import (
    calcres_bvp4c,
    calcresjac_bvp4c,
)
from bvp_continuation import pseudo_arclength_bvp
from mesh_adaptation import mesh_error_estimator, estimate_mesh_error
from scipy.sparse import issparse

# ============================================================
# Coefficient-vector utilities
# ============================================================

def pack_coefficients(y, freepar):
    """Pack the state and free parameters into one vector."""
    return np.concatenate((
        np.asarray(y, dtype=float).ravel(order="F"),
        np.asarray(freepar, dtype=float).ravel(),
    ))


def unpack_coefficients(coeff, num_ode, num_points):
    """Recover the state array and free parameters."""
    coeff = np.asarray(coeff, dtype=float)

    nstate = num_ode * num_points

    y = coeff[:nstate].reshape(
        (num_ode, num_points),
        order="F",
    )

    freepar = coeff[nstate:]

    return y, freepar


# ============================================================
# Mesh construction
# ============================================================

def create_two_arc_mesh(num_intervals_per_arc):
    """
    Construct a two-arc mesh.

    Arc 1: [0, 1]
    Arc 2: [1, 2]

    The interface point is duplicated.
    """
    n = num_intervals_per_arc

    if n < 1:
        raise ValueError("Each arc must contain at least one interval.")

    x1 = np.linspace(0.0, 1.0, n + 1)
    x2 = np.linspace(1.0, 2.0, n + 1)

    x = np.concatenate((x1, x2))

    return MultiArcMesh(
        x=x,
        left_idx=np.array([0, n + 1]),
        right_idx=np.array([n, 2 * n + 1]),
    )


# ============================================================
# Residual evaluation
# ============================================================

def evaluate_bvp_residual(mesh, problem, coeff, num_ode):
    """
    Evaluate the global BVP residual for a packed coefficient vector.

    Returns
    -------
    res : ndarray
        Global BVP residual.

    F : ndarray
        ODE values at mesh points.

    Fmid : ndarray
        ODE values at collocation midpoints.
    """
    y, freepar = unpack_coefficients(
        coeff,
        num_ode,
        mesh.num_points,
    )

    return calcres_bvp4c(
        mesh,
        problem,
        y,
        freepar,
    )


def residual_function(mesh, problem, num_ode):
    """Return a function mapping packed coefficients to the residual."""

    def residual(coeff):
        res, _, _ = evaluate_bvp_residual(
            mesh,
            problem,
            coeff,
            num_ode,
        )
        return res

    return residual


# ============================================================
# Numerical Jacobian
# ============================================================

def numerical_jacobian(F, z, h=1e-6):
    """
    Compute a central finite-difference Jacobian.

    J[:, j] = (F(z + h*e_j) - F(z - h*e_j)) / (2*h)
    """
    z = np.asarray(z, dtype=float)
    f0 = np.asarray(F(z), dtype=float)

    J = np.empty((f0.size, z.size), dtype=float)

    for j in range(z.size):
        dz = np.zeros_like(z)
        dz[j] = h

        fp = np.asarray(F(z + dz), dtype=float)
        fm = np.asarray(F(z - dz), dtype=float)

        if fp.shape != f0.shape or fm.shape != f0.shape:
            raise ValueError(
                "Residual dimension changed during finite differences."
            )

        J[:, j] = (fp - fm) / (2.0 * h)

    return J


# ============================================================
# Jacobian comparison
# ============================================================

def compare_jacobians(J_solver, J_numerical):
    """Compare the solver Jacobian with its numerical approximation."""

    if issparse(J_solver):
        J_solver = J_solver.toarray()
    else:
        J_solver = np.asarray(J_solver, dtype=float)

    J_numerical = np.asarray(J_numerical, dtype=float)

    if J_solver.shape != J_numerical.shape:
        raise ValueError(
            "Jacobian dimensions do not agree: "
            f"solver={J_solver.shape}, "
            f"numerical={J_numerical.shape}"
        )

    difference = J_solver - J_numerical

    absolute_error = np.abs(difference)

    relative_error = (
        np.linalg.norm(difference)
        / max(
            np.linalg.norm(J_numerical),
            np.finfo(float).eps,
        )
    )

    column_errors = np.linalg.norm(difference, axis=0)

    column_scales = np.maximum(
        np.linalg.norm(J_numerical, axis=0),
        np.finfo(float).eps,
    )

    relative_column_errors = column_errors / column_scales

    print()
    print("Jacobian comparison")
    print("-------------------")
    print(f"Jacobian shape                : {J_solver.shape}")
    print(f"Relative Frobenius error      : {relative_error:.6e}")
    print(f"Maximum absolute error        : {np.max(absolute_error):.6e}")
    print(
        "Maximum relative column error: "
        f"{np.max(relative_column_errors):.6e}"
    )

    return {
        "J_solver": J_solver,
        "J_numerical": J_numerical,
        "difference": difference,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
        "relative_column_errors": relative_column_errors,
    }

# ============================================================
# Initial BVP diagnostics
# ============================================================

def report_initial_solution(mesh, y0, freepar0, residual0):
    """Print information about the initial approximation."""

    print("Initial approximate solution")
    print("----------------------------")
    print(f"Number of arcs       : {mesh.num_arc}")
    print(f"Number of mesh points: {mesh.num_points}")
    print(f"Initial parameter p  : {freepar0[0]:.8f}")
    print(f"Maximum |y0|         : {np.max(np.abs(y0)):.6e}")

    print()
    print("Initial BVP residual")
    print("--------------------")
    print(f"Residual dimension   : {residual0.size}")
    print(f"Maximum |residual|   : {np.max(np.abs(residual0)):.6e}")


# ============================================================
# Solution plotting
# ============================================================

def plot_continuation_solutions(
    first_mesh,
    y_first,
    final_mesh,
    y_final,
):
    """Plot the first and final continuation solutions arc by arc."""

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True,
    )

    for arc in range(first_mesh.num_arc):
        idx = first_mesh.arc_indices(arc)

        label = "First point" if arc == 0 else None

        axes[0].plot(
            first_mesh.x[idx],
            y_first[0, idx],
            "o--",
            markersize=3,
            label=label,
        )

        axes[1].plot(
            first_mesh.x[idx],
            y_first[1, idx],
            "o--",
            markersize=3,
            label=label,
        )

    for arc in range(final_mesh.num_arc):
        idx = final_mesh.arc_indices(arc)

        label = "Final point" if arc == 0 else None

        axes[0].plot(
            final_mesh.x[idx],
            y_final[0, idx],
            "o-",
            markersize=3,
            label=label,
        )

        axes[1].plot(
            final_mesh.x[idx],
            y_final[1, idx],
            "o-",
            markersize=3,
            label=label,
        )

    axes[0].set_ylabel(r"$y_1(t)$")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlabel(r"$t$")
    axes[1].set_ylabel(r"$y_2(t)$")
    axes[1].grid(True)
    axes[1].legend()

    fig.suptitle("Two-arc nonlinear BVP: continuation solutions")
    fig.tight_layout()
    plt.show()


# ============================================================
# Main test
# ============================================================

def test_two_arc_nonlinear_bvp(
    *,
    num_intervals_per_arc=40,
    amplitude=0.5,
    run_continuation=True,
    compare_jacobian=True,
    jacobian_step=1e-6,
    solver_jacobian=None,
):
    """
    Test the two-arc nonlinear BVP.

    Parameters
    ----------
    num_intervals_per_arc : int
        Number of collocation intervals on each arc.

    amplitude : float
        Amplitude used to construct the initial guess.

    run_continuation : bool
        Whether to run pseudo-arclength continuation.

    compare_jacobian : bool
        Whether to compute the numerical BVP Jacobian.

    jacobian_step : float
        Finite-difference step size.

    solver_jacobian : callable or None
        Optional function returning the solver's assembled Jacobian.

        Expected signature:
            solver_jacobian(mesh, problem, coeff, num_ode)
    """

    # --------------------------------------------------------
    # 1. Construct mesh and problem
    # --------------------------------------------------------

    mesh = create_two_arc_mesh(num_intervals_per_arc)
    problem = create_problem()

    # --------------------------------------------------------
    # 2. Initial approximation
    # --------------------------------------------------------

    y0, freepar0 = initial_guess(
        mesh,
        amplitude=amplitude,
    )

    num_ode = y0.shape[0]
    p0 = freepar0[0]

    coeff0 = pack_coefficients(y0, freepar0)

    # --------------------------------------------------------
    # 3. Initial residual
    # --------------------------------------------------------

    residual0, F0, Fmid0 = calcres_bvp4c(
        mesh,
        problem,
        y0,
        freepar0,
    )

    report_initial_solution(
        mesh,
        y0,
        freepar0,
        residual0,
    )

    # --------------------------------------------------------
    # 4. Jacobian comparison
    # --------------------------------------------------------
    
    jacobian_comparison = None
    J_solver = None
    J_numerical = None
    
    if compare_jacobian:
    
        print()
        print("Computing numerical BVP Jacobian...")
    
        residual = residual_function(
            mesh,
            problem,
            num_ode,
        )
    
        J_numerical = numerical_jacobian(
            residual,
            coeff0,
            h=jacobian_step,
        )
    
        print(f"Numerical Jacobian shape: {J_numerical.shape}")
    
        print("Assembling solver BVP Jacobian...")
    
        J_solver = solver_bvp_jacobian(
            mesh,
            problem,
            coeff0,
            num_ode,
            fd_eps=jacobian_step,
        )
    
        print(f"Solver Jacobian shape   : {J_solver.shape}")
        print(f"Solver Jacobian nonzeros: {J_solver.nnz}")
    
        jacobian_comparison = compare_jacobians(
            J_solver,
            J_numerical,
        )
    # --------------------------------------------------------
    # 5. Return if continuation is disabled
    # --------------------------------------------------------

    if not run_continuation:
        return {
            "mesh": mesh,
            "problem": problem,
            "coeff0": coeff0,
            "residual0": residual0,
            "F0": F0,
            "Fmid0": Fmid0,
            "J_numerical": J_numerical,
            "jacobian_comparison": jacobian_comparison,
        }

    # --------------------------------------------------------
    # 6. Pseudo-arclength continuation
    # --------------------------------------------------------

    branch, tangent_branch, info, status = pseudo_arclength_bvp(
        mesh=mesh,
        problem=problem,
        coeff0=coeff0,
        num_ode=num_ode,

        continuation_index=-1,

        ds=0.01,
        min_ds=1e-5,
        max_ds=0.2,
        n_steps=100,

        tol=1e-8,
        max_iter=15,

        ds_dec_fac=0.5,
        ds_inc_fac=1.25,

        adapt_mesh=True,
        mesh_rtol=1e-5,
        Nmax=1000,

        detect_closed=False,
        plot=True,
    )

    if len(branch) == 0:
        raise RuntimeError(
            "Continuation did not produce any solution points."
        )

    # --------------------------------------------------------
    # 7. Extract first and final solutions
    # --------------------------------------------------------

    first_mesh = status["mesh_history"][0]
    final_mesh = status["final_mesh"]

    coeff_first = branch[0]
    coeff_final = branch[-1]

    y_first, freepar_first = unpack_coefficients(
        coeff_first,
        num_ode,
        first_mesh.num_points,
    )

    y_final, freepar_final = unpack_coefficients(
        coeff_final,
        num_ode,
        final_mesh.num_points,
    )

    # --------------------------------------------------------
    # 8. Final mesh error estimate
    # --------------------------------------------------------

    interval_residual, F_final = estimate_mesh_error(
        final_mesh,
        y_final,
        problem,
        freepar_final,
        mesh_error_estimator,
    )

    # --------------------------------------------------------
    # 9. Report continuation results
    # --------------------------------------------------------

    print()
    print("Pseudo-arclength continuation")
    print("-----------------------------")
    print(f"Status             : {status['status']}")
    print(f"Message            : {status['message']}")
    print(f"Accepted steps     : {status['steps_completed']}")
    print(f"Initial parameter  : {p0:.8f}")
    print(f"Final parameter    : {freepar_final[0]:.8f}")

    print()
    print("Mesh adaptation")
    print("---------------")
    print(f"Initial points     : {status['initial_num_points']}")
    print(f"Final points       : {status['final_num_points']}")
    print(f"Mesh changes       : {status['mesh_changes']}")
    print(f"Maximum residual   : {np.max(interval_residual):.6e}")
    print(f"Mesh tolerance     : {1e-5:.6e}")

    print()
    print("Final solution")
    print("--------------")
    print(f"Maximum |y|        : {np.max(np.abs(y_final)):.6e}")
    print(f"Maximum |F|        : {np.max(np.abs(F_final)):.6e}")

    print()
    print("Continuation parameter comparison")
    print("----------------------------------")
    print(f"Initial guess parameter : {p0:.8f}")
    print(f"First branch parameter  : {freepar_first[0]:.8f}")
    print(f"Final branch parameter  : {freepar_final[0]:.8f}")

    # --------------------------------------------------------
    # 10. Plot solutions
    # --------------------------------------------------------

    plot_continuation_solutions(
        first_mesh,
        y_first,
        final_mesh,
        y_final,
    )

    return {
        "mesh": mesh,
        "problem": problem,
        "branch": branch,
        "tangent_branch": tangent_branch,
        "info": info,
        "status": status,
        "first_solution": (
            first_mesh,
            y_first,
            freepar_first,
        ),
        "final_solution": (
            final_mesh,
            y_final,
            freepar_final,
        ),
        "mesh_error": interval_residual,
        "final_residual": F_final,
        "J_numerical": J_numerical,
        "jacobian_comparison": jacobian_comparison,
        "J_solver": J_solver,
    }

def solver_bvp_jacobian(
    mesh,
    problem,
    coeff,
    num_ode,
    fd_eps=1e-6,
):
    """
    Assemble the BVP Jacobian using the solver's
    Lobatto IIIa Jacobian routine.

    The coefficient ordering is

        coeff = [y(:); freepar].

    Returns
    -------
    Jac : sparse CSC matrix
        Jacobian of the global BVP residual.
    """

    y, freepar = unpack_coefficients(
        coeff,
        num_ode,
        mesh.num_points,
    )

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
# ============================================================
# Run test
# ============================================================

if __name__ == "__main__":

    results = test_two_arc_nonlinear_bvp(
        num_intervals_per_arc=40,
        amplitude=0.5,
        run_continuation=True,
        compare_jacobian=True,
        jacobian_step=1e-6,
    )
