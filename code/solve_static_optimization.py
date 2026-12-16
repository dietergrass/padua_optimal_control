
# ============================================================
# Imports
# ============================================================

import numpy as np
import os
import matplotlib.pyplot as plt

from scipy.optimize import root
from matplotlib.animation import FuncAnimation

from pseudo_arclength import pseudo_arclength

from static_optimization import (
    F,
    DF,
    admissibility,
    objective,
    lagrange_multiplier,
    X_MIN,
)

# ============================================================
# Continuation options
# ============================================================

continuation_options = dict(
    ds=0.02,
    n_steps=500,
    tol=1e-10,
    max_iter=20,
    min_ds=1e-5,
    max_ds=0.02,
    admissibility_tol=1e-8,
    backwards=True,
)


continuation_options2 = dict(
    ds=0.02,
    n_steps=500,
    tol=1e-10,
    max_iter=20,
    min_ds=1e-5,
    max_ds=0.02,
    admissibility_tol=1e-8,
    backwards=False,
)

# ============================================================
# Bind active-set identifier
# ============================================================

def bind_identifier(function, identifier):
    """Bind the active-set identifier to a model function."""
    return lambda z: function(z, identifier)


# ============================================================
# Locate switching point
# ============================================================

def locate_switch(z_guess, identifier):
    """Refine a switching point by solving F = 0 and admissibility = 0."""

    def equations(z):
        return np.array([
            F(z, identifier),
            admissibility(z, identifier),
        ])

    result = root(
        equations,
        z_guess,
        tol=1e-10,
    )

    residual = np.linalg.norm(
        equations(result.x),
        ord=np.inf,
    )

    if not result.success or residual > 1e-8:
        raise RuntimeError(
            "Switching point refinement failed:\n"
            f"  residual = {residual:.3e}\n"
            f"  message  = {result.message}"
        )

    return result.x


# ============================================================
# Extract switching point from continuation result
# ============================================================


def extract_switch(status_info, identifier):
    """Extract and refine a switching point from continuation status."""

    if status_info["status"] != "admissibility_boundary":
        raise RuntimeError(
            "Continuation did not terminate at an admissibility "
            f"boundary. Status: {status_info['status']}\n"
            f"Message: {status_info['message']}"
        )

    return locate_switch(
        status_info["failure_point"],
        identifier,
    )

# ============================================================
# Model functions for each active set
# ============================================================

F_interior = bind_identifier(F, 0)
DF_interior = bind_identifier(DF, 0)
admissibility_interior = bind_identifier(admissibility, 0)

F_boundary = bind_identifier(F, 1)
DF_boundary = bind_identifier(DF, 1)
admissibility_boundary = bind_identifier(admissibility, 1)


# ============================================================
# 1. Interior branch
# ============================================================

branch1, info1, tangent_branch1, status_info1 = pseudo_arclength(
    F_interior,
    np.array([1.18, -2.0]),
    DF=DF_interior,
    moore_penrose=True,
    admissibility=admissibility_interior,
    **continuation_options,
)

z_switch1 = extract_switch(status_info1, identifier=0)


# ============================================================
# 2. Active-boundary branch
# ============================================================

branch2, info2, tangent_branch2, status_info2 = pseudo_arclength(
    F_boundary,
    z_switch1,
    DF=DF_boundary,
    moore_penrose=True,
    admissibility=admissibility_boundary,
    **continuation_options2,
)

z_switch2 = extract_switch(status_info2, identifier=1)


# ============================================================
# 3. Interior branch again
# ============================================================

branch3, info3, tangent_branch3, status_info3 = pseudo_arclength(
    F_interior,
    z_switch2,
    DF=DF_interior,
    moore_penrose=True,
    admissibility=admissibility_interior,
    **continuation_options2,
)


# ============================================================
# Continuation diagnostics
# ============================================================

status_infos = [status_info1, status_info2, status_info3]
branch_infos = [info1, info2, info3]

for i, (status_info, info) in enumerate(
    zip(status_infos, branch_infos),
    start=1,
):
    print(f"\nBranch {i}: {status_info['status']}")
    print(f"  {status_info['message']}")
    print(f"  Accepted steps: {status_info['steps_completed']}")

    limit_records = [
        item for item in info
        if item["type"] == "limit_point"
    ]

    for item in limit_records:
        print(
            f"  Limit point at branch index {item['index']}: "
            f"z = {item['z']}"
        )

    if status_info["fold_refinement_errors"]:
        print("  Fold refinement errors:")
        for error in status_info["fold_refinement_errors"]:
            print(f"    {error}")
            
print("\nSwitching points:")
print("First switch: ", z_switch1)
print("Second switch:", z_switch2)

# ============================================================
# Restrict parameter range and preserve branch identities
# ============================================================

branches = [branch1, branch2, branch3]

branches = [
    branch[branch[:, 1] <= 2.0]
    for branch in branches
]

# Remove empty branches if the parameter restriction excludes them.
branches = [branch for branch in branches if len(branch) > 0]

if not branches:
    raise RuntimeError("No continuation points remain in the parameter range.")

# Concatenate the filtered branches.
x = np.vstack(branches)

# Indices at which the active set changes.
switchidx = np.cumsum([len(branch) for branch in branches])[:-1]

# Branch limits, with exclusive upper indices.
branch_limits = []
start = 0

for branch in branches:
    stop = start + len(branch)
    branch_limits.append((start, stop))
    start = stop


# ============================================================
# Calculate objective values and Lagrange multipliers
# ============================================================

mu = x[:, 1]

oopt = np.array([
    objective(xi, mui)
    for xi, mui in x
])

lm = np.array([
    lagrange_multiplier(xi, mui)
    for xi, mui in x
])


# ============================================================
# Grid for plotting the objective function
# ============================================================

n = 301
x_grid = np.linspace(-2.0, 2.0, n)


# ============================================================
# Animation settings
# ============================================================

frame_indices = np.arange(0, len(mu), 2)

if len(mu) > 0 and frame_indices[-1] != len(mu) - 1:
    frame_indices = np.append(frame_indices, len(mu) - 1)


# ============================================================
# Initialize figure
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.4))

ax1, ax2 = axes[0]
ax3, ax4 = axes[1]

fig.tight_layout(pad=3.0)

branch_colors = ["tab:blue", "tab:red", "tab:blue"]


# ------------------------------------------------------------
# Panel 1: Objective function
# ------------------------------------------------------------

ax1.set_xlim(-2, 2)
ax1.set_ylim(-4, 2.5)

ax1.set_ylabel("Objective Value, $V$")
ax1.set_xlabel("State, $x$")

ax1.axvline(
    X_MIN,
    color="black",
    linewidth=0.5,
)

objective_line, = ax1.plot([], [], color="tab:blue")
objective_point, = ax1.plot([], [], "o", color="black")


# ------------------------------------------------------------
# Panel 2: Extremal value
# ------------------------------------------------------------

ax2.set_xlim(-2, 2)
ax2.set_ylim(-1.5, 2)
ax2.set_ylabel("Extremal Value, $V^\\ast$")
ax2.set_xlabel("Parameter, $\\mu$")

value_lines = []

for color in branch_colors:
    line, = ax2.plot([], [], color=color)
    value_lines.append(line)


# ------------------------------------------------------------
# Panel 3: Optimal state
# ------------------------------------------------------------

ax3.set_xlim(-2, 2)
ax3.set_ylim(-2, 2)
ax3.set_ylabel("Extremal State, $x^\\ast$")
ax3.set_xlabel("Parameter, $\\mu$")

state_lines = []

for color in branch_colors:
    line, = ax3.plot([], [], color=color)
    state_lines.append(line)


# ------------------------------------------------------------
# Panel 4: Lagrange multiplier
# ------------------------------------------------------------

ax4.set_xlim(-2, 2)
ax4.set_ylim(-0.01, 2)

ax4.set_ylabel("Lagrange Multiplier, $\\lambda$")
ax4.set_xlabel("Parameter, $\\mu$")

multiplier_lines = []

for color in branch_colors:
    line, = ax4.plot([], [], color=color)
    multiplier_lines.append(line)


# ============================================================
# Animation update
# ============================================================

def update(frame):

    # --------------------------------------------------------
    # Current continuation point
    # --------------------------------------------------------

    xi = x[frame, 0]
    mui = x[frame, 1]
    Ji = oopt[frame]

    # --------------------------------------------------------
    # Panel 1: Objective function at current parameter
    # --------------------------------------------------------

    objective_values = np.array([
        objective(xj, mui)
        for xj in x_grid
    ])

    objective_line.set_data(
        x_grid,
        objective_values,
    )

    objective_point.set_data(
        [xi],
        [Ji],
    )

    ax1.set_title(f"$\\mu = {mui:.4f}$")

    # --------------------------------------------------------
    # Panels 2, 3 and 4: Continuation history
    # --------------------------------------------------------

    for j, (start, stop) in enumerate(branch_limits):

        end = min(frame + 1, stop)

        if end <= start:
            value_lines[j].set_data([], [])
            state_lines[j].set_data([], [])
            multiplier_lines[j].set_data([], [])
            continue

        value_lines[j].set_data(
            mu[start:end],
            oopt[start:end],
        )

        state_lines[j].set_data(
            mu[start:end],
            x[start:end, 0],
        )

        multiplier_lines[j].set_data(
            mu[start:end],
            lm[start:end],
        )

    return (
        objective_line,
        objective_point,
        *value_lines,
        *state_lines,
        *multiplier_lines,
    )


# ============================================================
# Create animation
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    frames=frame_indices,
    interval=50,
    blit=False,
    repeat=False,
    cache_frame_data=False,
)

# --------------------------------------------------------
# Save initial frame as PNG
# --------------------------------------------------------

output_fig_directory = "fig"
os.makedirs(output_fig_directory, exist_ok=True)

initial_frame_path = os.path.join(
    output_fig_directory,
    "static_optimization_initial.png",
)

fig.savefig(
    initial_frame_path,
    dpi=300,
    bbox_inches="tight",
)

print(f"Initial frame saved to {initial_frame_path}")

# ============================================================
# Save animation
# ============================================================
output_directory = "animation"
filename = "static_optimization.gif"
os.makedirs(output_directory, exist_ok=True)

output_path = os.path.join(
    output_directory,
    filename,
)

animation.save(
    output_path,
    writer="pillow",
    fps=20,
)

print("Animation saved as static_optimization.gif")

plt.show()