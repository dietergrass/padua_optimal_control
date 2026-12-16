
import numpy as np
import os
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from ocp_ex2_model import (
    create_ocp_problem,
    redefinearc_initial,
    INTERIOR,
    UPPER,
    LOWER,
)

from mesh import MultiArcMesh
from bvp_continuation import pseudo_arclength_bvp
from bvp_collocation import compare_two_arc_jacobian

def initialize_two_arc_tangent(
    mesh_two,
    problem_two,
    coeff_two,
    mesh_one,
    tangent_one,
    *,
    num_ode=2,
    fd_eps=1e-6,
):
    """
    Construct a two-arc tangent from the analytic Jacobian.

    The one-arc tangent is transferred to the two-arc
    coefficient layout and used to orient the null vector.

    The returned tangent satisfies the two-arc linearized BVP.
    """

    from bvp_collocation import (
        calcres_bvp4c,
        calcresjac_bvp4c,
    )

    coeff_two = np.asarray(coeff_two, dtype=float)
    tangent_one = np.asarray(tangent_one, dtype=float)

    n_two = mesh_two.num_points
    n_one = mesh_one.num_points

    nstate_two = num_ode * n_two
    nstate_one = num_ode * n_one

    if coeff_two.size != nstate_two + 2:
        raise ValueError("Unexpected two-arc coefficient size.")

    if tangent_one.size != nstate_one + 1:
        raise ValueError("Unexpected one-arc tangent size.")

    # --------------------------------------------------------
    # Transfer the one-arc tangent to the two-arc layout
    # --------------------------------------------------------

    tangent_y_one = tangent_one[:nstate_one].reshape(
        (num_ode, n_one),
        order="F",
    )

    tangent_reference_y = np.empty(
        (num_ode, n_two),
        dtype=float,
    )

    # First arc: repeat the sensitivity at the initial point.
    n_upper = mesh_two.left_idx[1]

    tangent_reference_y[:, :n_upper] = (
        tangent_y_one[:, [0]]
    )

    # Second arc: retain the one-arc tangent.
    tangent_reference_y[:, n_upper:] = tangent_y_one

    # Free parameters: [ts, T].
    # Initially use dts = 0 as a reference orientation only.
    tangent_reference = np.concatenate((
        tangent_reference_y.ravel(order="F"),
        [0.0, tangent_one[-1]],
    ))

    # --------------------------------------------------------
    # Evaluate the two-arc analytic Jacobian
    # --------------------------------------------------------

    y_two = coeff_two[:nstate_two].reshape(
        (num_ode, n_two),
        order="F",
    )

    freepar_two = coeff_two[nstate_two:]

    res, F, Fmid = calcres_bvp4c(
        mesh_two,
        problem_two,
        y_two,
        freepar_two,
    )

    J = calcresjac_bvp4c(
        mesh_two,
        problem_two,
        y_two,
        freepar_two,
        F,
        Fmid,
        fd_eps=fd_eps,
    )

    if hasattr(J, "toarray"):
        J = J.toarray()
    else:
        J = np.asarray(J, dtype=float)

    # --------------------------------------------------------
    # Compute the right null vector using SVD
    # --------------------------------------------------------

    _, singular_values, Vh = np.linalg.svd(
        J,
        full_matrices=True,
    )

    tangent_two = Vh[-1, :].copy()

    # --------------------------------------------------------
    # Orient the tangent using the one-arc tangent
    # --------------------------------------------------------

    if np.dot(tangent_two, tangent_reference) < 0.0:
        tangent_two *= -1.0

    tangent_two /= np.linalg.norm(tangent_two)

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print("\nTwo-arc tangent initialization")
    print("--------------------------------")
    print("Jacobian shape:", J.shape)
    print("Smallest singular values:", singular_values[-3:])
    print("Tangent norm:", np.linalg.norm(tangent_two))
    print("Linearized residual norm:", np.linalg.norm(J @ tangent_two))
    print("Switching-time tangent:", tangent_two[-2])
    print("Terminal-time tangent:", tangent_two[-1])

    return tangent_two

# ============================================================
# Common parameters
# ============================================================

x0 = 0.0
umax = 0.5

num_ode = 2
num_intervals = 40


# ============================================================
# Stage 1: Interior-only continuation
# ============================================================

mesh = MultiArcMesh(
    x=np.linspace(0.0, 1.0, num_intervals + 1),
    left_idx=np.array([0]),
    right_idx=np.array([num_intervals]),
)

problem = create_ocp_problem(
    x0=x0,
    umax=umax,
    arc_identifiers=(INTERIOR,),
)

N = mesh.num_points

# ------------------------------------------------------------
# Initial solution at T = 0
# ------------------------------------------------------------

y0 = np.zeros((num_ode, N))
y0[0, :] = x0
y0[1, :] = 0.0

# One-arc physical free parameters:
#     freepar = [T]
freepar0 = np.array([0.0])

coeff0 = np.concatenate((
    y0.ravel(order="F"),
    freepar0,
))

# ------------------------------------------------------------
# Initial continuation tangent
# ------------------------------------------------------------

tau = mesh.x

dy_dT = np.vstack((
    -x0 * tau,
    1.0 - tau,
))

tangent0 = np.concatenate((
    dy_dT.ravel(order="F"),
    np.array([1.0]),
))

tangent0 /= np.linalg.norm(tangent0)


# ------------------------------------------------------------
# Continue the interior-only solution branch
# ------------------------------------------------------------

(
    branch_points,
    tangent_points,
    info,
    status_info,
) = pseudo_arclength_bvp(
    mesh=mesh,
    problem=problem,
    coeff0=coeff0,
    num_ode=num_ode,

    tangent0=None,
    continuation_index=-1,  # T is the last free parameter

    ds=0.01,
    min_ds=1e-6,
    max_ds=0.01,

    n_steps=300,
    backwards=False,

    tol=1e-9,
    max_iter=10,
    mesh_rtol=1e-7,

    adapt_mesh=True,
    exit_on_target=False,
    plot=True,
    verbose=True,
)

if not branch_points:
    raise RuntimeError(
        "First continuation produced no accepted solutions."
    )


# ============================================================
# Extract last accepted one-arc solution
# ============================================================

coeff_transition = branch_points[-1].copy()
tangent_transition = tangent_points[-1].copy()

# The adapted mesh must correspond to the last accepted solution.
mesh_transition = status_info["mesh_history"][-1]

T_transition = float(coeff_transition[-1])

print("\nFirst continuation finished.")
print("Last accepted solution:")
print("T =", T_transition)
print("Mesh points =", mesh_transition.num_points)
print("Coefficient size =", coeff_transition.size)


# ============================================================
# Stage 2: Initialize UPPER, INTERIOR two-arc problem
# ============================================================

# Physical switching time seed, not a normalized fraction.
switch_time_seed = 0.0


# ------------------------------------------------------------
# Transfer solution and introduce the new arc
# ------------------------------------------------------------

mesh_two, coeff_two, modelpar_two = redefinearc_initial(
    mesh_transition,
    coeff_transition,
    problem.modelpar,
    num_ode=num_ode,
    switch_time=switch_time_seed,
)
# ------------------------------------------------------------
# Construct the two-arc model
# ------------------------------------------------------------

problem_two = create_ocp_problem(
    x0=x0,
    umax=umax,
    arc_identifiers=(UPPER, INTERIOR),
)

# Two-arc physical parameter layout:
#
#     freepar = [ts, T]
#
# Therefore:
#     ts = coeff_two[-2]
#     T  = coeff_two[-1]

ts_two = float(coeff_two[-2])
T_two = float(coeff_two[-1])

tau_switch_two = ts_two / T_two

print("\nTwo-arc initialization:")
print("Arc identifiers:", problem_two.modelpar.arc_identifiers)
print("Physical free parameters [ts, T]:", coeff_two[-2:])
print("Normalized switching coordinate:", tau_switch_two)
print("Mesh points:", mesh_two.num_points)
print("Coefficient size:", coeff_two.size)

# ============================================================
# Optional two-arc Jacobian verification
# ============================================================

check_two_arc_jacobian = True

if check_two_arc_jacobian:

    jacobian_comparison = compare_two_arc_jacobian(
        mesh_two,
        problem_two,
        coeff_two,
        num_ode=num_ode,
        fd_eps=1e-6,
    )
    
# ============================================================
# Initial tangent for the two-arc continuation
# ============================================================

tangent_two = initialize_two_arc_tangent(
    mesh_two=mesh_two,
    problem_two=problem_two,
    coeff_two=coeff_two,
    mesh_one=mesh_transition,
    tangent_one=tangent_transition,
    num_ode=num_ode,
)
    
# ============================================================
# Stage 3: Continue the two-arc solution branch
# ============================================================

continuation_options = {
    "ds": 1e-2,
    "min_ds": 1e-7,
    "max_ds": 0.01,

    "n_steps": 300,
    "backwards": False,

    "tol": 1e-9,
    "max_iter": 15,
    "mesh_rtol": 1e-7,

    "adapt_mesh": True,
    "exit_on_target": True,

    "plot": True,
    "verbose": True,
    "admissibility_check_start_step":10,
}

(
    branch_points_two,
    tangent_points_two,
    info_two,
    status_info_two,
) = pseudo_arclength_bvp(
    mesh=mesh_two,
    problem=problem_two,
    coeff0=coeff_two,
    num_ode=num_ode,

    tangent0=None,

    # T is always the final free parameter.
    continuation_index=-1,

    **continuation_options,
)


# ============================================================
# Animation of the complete continuation process
# ============================================================




# ============================================================
# 1. Retrieve the mesh histories
# ============================================================

meshes_one = status_info["mesh_history"]
meshes_two = status_info_two["mesh_history"]

if len(meshes_one) != len(branch_points):
    raise RuntimeError(
        "One-arc mesh history does not match the branch."
    )

if len(meshes_two) != len(branch_points_two):
    raise RuntimeError(
        "Two-arc mesh history does not match the branch."
    )


# ============================================================
# 2. Reconstruct physical profiles
# ============================================================

def get_physical_profiles(coeff, mesh, modelpar, num_ode=2):
    """
    Reconstruct physical time, state and control profiles.

    Works for both one-arc and multi-arc solutions.

    Coefficient layout:
        [vec(y), switching_times..., T]
    """

    coeff = np.asarray(coeff, dtype=float)

    N = mesh.num_points
    nstate = num_ode * N

    y = coeff[:nstate].reshape(
        (num_ode, N),
        order="F",
    )

    freepar = coeff[nstate:]

    num_arcs = mesh.num_arc
    identifiers = modelpar.arc_identifiers

    if len(freepar) != num_arcs:
        raise ValueError(
            f"Expected {num_arcs} free parameters, "
            f"got {len(freepar)}."
        )

    # Physical arc boundaries:
    # [0, switching times..., T]
    boundaries = np.concatenate((
        [0.0],
        freepar,
    ))

    t_parts = []
    x_parts = []
    u_parts = []

    for arc in range(num_arcs):

        idx = mesh.arc_indices(arc)
        tau = mesh.x[idx]

        # Map normalized arc coordinates to physical time.
        t_arc = (
            boundaries[arc]
            + (tau - arc)
            * (boundaries[arc + 1] - boundaries[arc])
        )

        x_arc = y[0, idx]

        identifier = identifiers[arc]

        if identifier == INTERIOR:

            # Interior control is determined by the costate.
            u_arc = y[1, idx]

        elif identifier == LOWER:

            u_arc = np.zeros(len(idx))

        elif identifier == UPPER:

            u_arc = np.full(
                len(idx),
                modelpar.umax,
            )

        else:
            raise ValueError(
                f"Unknown arc identifier: {identifier}"
            )

        t_parts.append(t_arc)
        x_parts.append(x_arc)
        u_parts.append(u_arc)

    return (
        np.concatenate(t_parts),
        np.concatenate(x_parts),
        np.concatenate(u_parts),
    )


# ============================================================
# 3. Construct the complete sequence of profiles
# ============================================================

profiles_one = [
    get_physical_profiles(
        coeff,
        mesh,
        problem.modelpar,
        num_ode,
    )
    for coeff, mesh in zip(
        branch_points,
        meshes_one,
    )
]

profiles_two = [
    get_physical_profiles(
        coeff,
        mesh,
        problem_two.modelpar,
        num_ode,
    )
    for coeff, mesh in zip(
        branch_points_two,
        meshes_two,
    )
]

# Concatenate both continuation stages.
profiles = profiles_one + profiles_two

# Corresponding continuation coefficients.
branch_animation = (
    list(branch_points)
    + list(branch_points_two)
)

# Stage identifier for each frame.
stage_animation = (
    ["One arc"] * len(branch_points)
    + ["Two arcs"] * len(branch_points_two)
)

print("\nAnimation sequence:")
print("One-arc frames:", len(profiles_one))
print("Two-arc frames:", len(profiles_two))
print("Total frames:", len(profiles))

# ============================================================
# Create figure
# ============================================================

fig, (ax_state, ax_control) = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True
)

fig.subplots_adjust(hspace=0.25, top=0.88)

# Interior arc: blue
state_interior, = ax_state.plot([], [], "b-", linewidth=2)
control_interior, = ax_control.plot([], [], "b-", linewidth=2)

# Upper-bound arc: red
state_upper, = ax_state.plot([], [], "r-", linewidth=2)
control_upper, = ax_control.plot([], [], "r-", linewidth=2)

ax_state.set_ylabel(r"State $x(t)$")
ax_control.set_ylabel(r"Control $u(t)$")
ax_control.set_xlabel(r"Physical time $t$")

ax_state.grid(True)
ax_control.grid(True)

ax_state.set_xlim(0.0, 1.0)

all_x = np.concatenate([p[1] for p in profiles])

ax_state.set_ylim(
    np.min(all_x) - 0.05,
    np.max(all_x) + 0.05,
)

ax_control.set_ylim(
    -0.05,
    problem_two.modelpar.umax + 0.05,
)

title = fig.suptitle("")

# ============================================================
# Animation update
# ============================================================

def update(frame):

    coeff = branch_animation[frame]
    mesh_current = (
        meshes_one[frame]
        if frame < len(branch_points)
        else meshes_two[frame - len(branch_points)]
    )

    stage = stage_animation[frame]

    N = mesh_current.num_points
    nstate = num_ode * N

    y = coeff[:nstate].reshape(
        (num_ode, N),
        order="F",
    )

    T = float(coeff[-1])

    if stage == "One arc":

        t, x, u = profiles[frame]

        state_interior.set_data(t, x)
        control_interior.set_data(t, u)

        state_upper.set_data([], [])
        control_upper.set_data([], [])

        parameter_text = rf"$T={T:.5f}$"

    else:

        ts = float(coeff[-2])

        t, x, u = profiles[frame]

        # Each arc has its own mesh indices.
        idx_upper = mesh_current.arc_indices(0)
        idx_interior = mesh_current.arc_indices(1)

        # Upper-bound arc: red
        state_upper.set_data(t[idx_upper], x[idx_upper])
        control_upper.set_data(t[idx_upper], u[idx_upper])

        # Interior arc: blue
        state_interior.set_data(t[idx_interior], x[idx_interior])
        control_interior.set_data(t[idx_interior], u[idx_interior])

        parameter_text = (
            rf"$t_s={ts:.5f}$, "
            rf"$T={T:.5f}$"
        )

    title.set_text(
        f"{stage} continuation: "
        f"step {frame + 1}/{len(profiles)}   "
        f"{parameter_text}"
    )

    return (
        state_interior,
        control_interior,
        state_upper,
        control_upper,
        title,
    )

# ============================================================
# 6. Save initial frame
# ============================================================

output_fig_directory = "fig"
os.makedirs(output_fig_directory, exist_ok=True)

initial_frame_path = os.path.join(
    output_fig_directory,
    "complete_example_continuation_initial.png",
)

update(0)

fig.savefig(
    initial_frame_path,
    dpi=300,
    bbox_inches="tight",
)

print(f"Initial frame saved to: {initial_frame_path}")


# ============================================================
# 7. Create animation
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    frames=range(len(profiles)),
    interval=30,
    blit=False,
    repeat=False,
    cache_frame_data=False,
)


# ============================================================
# 8. Save animation
# ============================================================

output_directory = "animation"
os.makedirs(output_directory, exist_ok=True)

output_path = os.path.join(
    output_directory,
    "complete_example_continuation.gif",
)

animation.save(
    output_path,
    writer=PillowWriter(fps=30),
)

print(f"\nAnimation saved to: {output_path}")

plt.show()
# ============================================================
# Report second continuation
# ============================================================

if not branch_points_two:
    raise RuntimeError(
        "Second continuation produced no accepted solutions."
    )

# Free parameters are the last two entries:
#     [ts, T]

ts_values = np.array([
    coeff[-2]
    for coeff in branch_points_two
])

T_values = np.array([
    coeff[-1]
    for coeff in branch_points_two
])

tau_values = ts_values / T_values

print("\nSecond continuation results:")
print("First T:", T_values[0])
print("Last T:", T_values[-1])

print("First physical switching time:", ts_values[0])
print("Last physical switching time:", ts_values[-1])

print("First normalized switching coordinate:", tau_values[0])
print("Last normalized switching coordinate:", tau_values[-1])

