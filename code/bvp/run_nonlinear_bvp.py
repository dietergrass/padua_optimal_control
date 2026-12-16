
import numpy as np
import matplotlib.pyplot as plt

from mesh import MultiArcMesh
from nonlinear_bvp import create_problem, initial_guess
from bvp_continuation import pseudo_arclength_bvp
from mesh_adaptation import mesh_error_estimator, estimate_mesh_error


# ============================================================
# 1. Mesh
# ============================================================

num_intervals = 40

t = np.linspace(0.0, 1.0, num_intervals + 1)

mesh = MultiArcMesh(
    x=t,
    left_idx=np.array([0]),
    right_idx=np.array([num_intervals]),
)


# ============================================================
# 2. Problem and approximate initial solution
# ============================================================

problem = create_problem()

y0, freepar0 = initial_guess(
    mesh,
    amplitude=0.5,
)

num_ode = y0.shape[0]
p0 = freepar0[0]

print("Initial approximate solution")
print("----------------------------")
print(f"Initial parameter p : {p0:.8f}")
print(f"Number of mesh points: {mesh.num_points}")
print(f"Maximum |y0|         : {np.max(np.abs(y0)):.6e}")


# ============================================================
# 3. Pack initial continuation coefficients
# ============================================================

# State coefficients followed by free parameters.
coeff0 = np.concatenate([
    y0.ravel(order="F"),
    freepar0,
])


# ============================================================
# 4. Pseudo-arclength continuation
# ============================================================

branch, tangent_branch, info, status = pseudo_arclength_bvp(
    mesh=mesh,
    problem=problem,
    coeff0=coeff0,
    num_ode=num_ode,

    # Initial tangent
    continuation_index=-1,

    # Continuation parameters
    ds=0.01,
    min_ds=1e-5,
    max_ds=0.2,
    n_steps=100,

    # Newton corrector
    tol=1e-8,
    max_iter=15,

    # Step-size adaptation
    ds_dec_fac=0.5,
    ds_inc_fac=1.25,

    # Mesh adaptation
    adapt_mesh=True,
    mesh_rtol=1e-5,
    Nmax=1000,

    # Branch detection
    detect_closed=False,
    
    plot=True,
)

# ============================================================
# Extract first continuation solution
# ============================================================

first_mesh = status["mesh_history"][0]

coeff_first = branch[0]

N_first = first_mesh.num_points
nstate_first = num_ode * N_first

y_first = coeff_first[:nstate_first].reshape(
    (num_ode, N_first),
    order="F",
)

freepar_first = coeff_first[nstate_first:]

# ============================================================
# 5. Extract final continuation solution
# ============================================================

if len(branch) == 0:
    raise RuntimeError("Continuation did not produce any solution points.")

final_mesh = status["final_mesh"]

coeff_final = branch[-1]

N_final = final_mesh.num_points
nstate_final = num_ode * N_final

y_final = coeff_final[:nstate_final].reshape(
    (num_ode, N_final),
    order="F",
)

freepar_final = coeff_final[nstate_final:]


# ============================================================
# 6. Evaluate final mesh error indicators
# ============================================================

interval_residual, F = estimate_mesh_error(
    final_mesh,
    y_final,
    problem,
    freepar_final,
    mesh_error_estimator,
)


# ============================================================
# 7. Report continuation results
# ============================================================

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
print("----------------")
print(f"Initial points     : {status['initial_num_points']}")
print(f"Final points       : {status['final_num_points']}")
print(f"Mesh changes       : {status['mesh_changes']}")
print(f"Maximum residual   : {np.max(interval_residual):.6e}")
print(f"Mesh tolerance     : {1e-5:.6e}")

print()
print("Final solution")
print("--------------")
print(f"Maximum |y|        : {np.max(np.abs(y_final)):.6e}")
print(f"Maximum |F|        : {np.max(np.abs(F)):.6e}")

print()
print("Continuation parameter comparison")
print("----------------------------------")
print(f"Initial guess parameter : {p0:.8f}")
print(f"First branch parameter  : {freepar_first[0]:.8f}")
print(f"Final branch parameter  : {freepar_final[0]:.8f}")

# ============================================================
# 8. Plot first and final continuation solutions
# ============================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 7),
    sharex=True,
)

# ------------------------------------------------------------
# First continuation solution
# ------------------------------------------------------------

axes[0].plot(
    mesh.x,
    y_first[0],
    "o--",
    markersize=4,
    label=rf"First point, $p={freepar_first[0]:.6f}$",
)

axes[1].plot(
    mesh.x,
    y_first[1],
    "o--",
    markersize=4,
    label=rf"First point, $p={freepar_first[0]:.6f}$",
)


# ------------------------------------------------------------
# Final continuation solution
# ------------------------------------------------------------

axes[0].plot(
    final_mesh.x,
    y_final[0],
    "o-",
    markersize=4,
    label=rf"Final point, $p={freepar_final[0]:.6f}$",
)

axes[1].plot(
    final_mesh.x,
    y_final[1],
    "o-",
    markersize=4,
    label=rf"Final point, $p={freepar_final[0]:.6f}$",
)


# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

axes[0].set_ylabel(r"$y_1(t)$")
axes[0].grid(True)
axes[0].legend()

axes[1].set_xlabel(r"$t$")
axes[1].set_ylabel(r"$y_2(t)$")
axes[1].grid(True)
axes[1].legend()

fig.suptitle("First and final continuation solutions")

fig.tight_layout()
plt.show()