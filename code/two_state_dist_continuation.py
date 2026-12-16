
import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from pseudo_arclength import pseudo_arclength


# ============================================================
# 1. Problem definition
# ============================================================

ALPHA = 0.4
FOLDSIZE = 7

def F_test(z):
    """
    Nonlinear system F(x1, x2, mu) = 0.

    x1**2 + mu - 1 = 0
    x2 - x1**2 - alpha*x1**3 = 0
    """
    x1, x2, mu = z

    return np.array([
        x1**2 + mu - 1.0,
        x2 - x1**2 - ALPHA*x1**3,
    ])


def DF_test(z):
    """Analytical Jacobian with respect to (x1, x2, mu)."""
    x1, x2, mu = z

    return np.array([
        [2.0*x1, 0.0, 1.0],
        [-2.0*x1 - 3.0*ALPHA*x1**2, 1.0, 0.0],
    ])


def exact_branch(x1):
    """Exact solution parameterized by x1."""
    return np.array([
        x1,
        x1**2 + ALPHA*x1**3,
        1.0 - x1**2,
    ])


def exact_tangent(x1):
    """Normalized tangent with respect to x1."""
    tangent = np.array([
        1.0,
        2.0*x1 + 3.0*ALPHA*x1**2,
        -2.0*x1,
    ])

    return tangent / np.linalg.norm(tangent)


# ============================================================
# 2. Initial condition and continuation
# ============================================================

x1_initial = -1.25

z0 = exact_branch(x1_initial)
tangent0 = exact_tangent(x1_initial)

branch, info, tangent_branch, status_info = pseudo_arclength(
    F_test,
    z0,
    DF=DF_test,
    tangent0=tangent0,
    ds=0.035,
    min_ds=1e-6,
    max_ds=0.035,
    n_steps=150,
    tol=1e-11,
    max_iter=20,
    moore_penrose=True,
    detect_folds=True,
    fold_tol=1e-8,
    min_tangent_alignment=0.85,
    detect_closed=False,
)

z_fold_exact = np.array([0.0, 0.0, 1.0])

# Extract limit-point records from the point information.
limit_point_records = [
    item for item in info
    if item["type"] == "limit_point"
]

# The limit points are already part of branch.
limit_points = np.array([
    item["z"] for item in limit_point_records
]).reshape(-1, branch.shape[1])

# Their indices refer directly to branch and tangent_branch.
fold_indices = np.array([
    item["index"] for item in limit_point_records
], dtype=int)

# ============================================================
# 3. Numerical results
# ============================================================

print("Continuation status:", status_info["status"])
print("Message:", status_info["message"])
print("Accepted continuation steps:", status_info["steps_completed"])
print("Number of branch points:", len(branch))

print("\nComputed folds:")
for item in limit_point_records:
    print(
        f"  Branch index {item['index']}: "
        f"z = {item['z']}"
    )

print("\nExact fold:", z_fold_exact)

if len(limit_points):
    fold_errors = np.linalg.norm(
        limit_points - z_fold_exact,
        axis=1,
    )

    for i, error in enumerate(fold_errors):
        print(f"Fold error {i + 1}: {error:.6e}")
else:
    print("No limit points detected.")

if status_info["fold_refinement_errors"]:
    print("\nFold refinement errors:")
    for error in status_info["fold_refinement_errors"]:
        print(" ", error)
        

# ============================================================
# 4. Exact solution curve for plotting
# ============================================================

x_grid = np.linspace(-1.45, 1.45, 400)

exact_curve = np.array([
    exact_branch(x1) for x1 in x_grid
])

x1_exact = exact_curve[:, 0]
x2_exact = exact_curve[:, 1]
mu_exact = exact_curve[:, 2]


# ============================================================
# 5. Figure and axes
# ============================================================

fig = plt.figure(
    figsize=(13, 9),
    constrained_layout=True,
)

ax1 = fig.add_subplot(221, projection="3d")
ax2 = fig.add_subplot(222)
ax3 = fig.add_subplot(223)
ax4 = fig.add_subplot(224)


# ============================================================
# Panel 1: Full solution curve in R^3
# ============================================================

ax1.plot(
    mu_exact,
    x1_exact,
    x2_exact,
    "--",
    color="0.5",
    label="Exact solution",
)

line3d, = ax1.plot(
    [], [], [],
    color="tab:blue",
    linewidth=2,
    label="Computed branch",
)

point3d, = ax1.plot(
    [], [], [],
    "o",
    color="tab:red",
    markersize=7,
)

ax1.scatter(
    [z_fold_exact[2]],
    [z_fold_exact[0]],
    [z_fold_exact[1]],
    color="black",
    marker="o",
    label="Exact fold",
)

ax1.set(
    xlabel=r"$\mu$",
    ylabel=r"$x_1$",
    zlabel=r"$x_2$",
    title="Solution curve in $R^3$",
)

ax1.view_init(elev=25, azim=-55)
ax1.legend()


# ============================================================
# Panel 2: Projection (mu, x1)
# ============================================================

ax2.plot(
    mu_exact,
    x1_exact,
    "--",
    color="0.5",
    label="Exact solution",
)

line21, = ax2.plot(
    [], [],
    color="tab:blue",
    linewidth=2,
    label="Computed branch",
)

point21, = ax2.plot(
    [], [],
    "o",
    color="tab:red",
    markersize=7,
)

ax2.plot(
    z_fold_exact[2],
    z_fold_exact[0],
    "o",
    color="black",
    markersize=FOLDSIZE,
    linestyle="None",
    label="Exact fold",
)

ax2.set(
    xlabel=r"$\mu$",
    ylabel=r"$x_1$",
    title=r"Projection $(\mu,x_1)$",
    xlim=(-0.55, 1.15),
    ylim=(-1.5, 1.5),
)

ax2.grid(True)
ax2.legend()


# Tangent arrow in the (mu, x1)-plane.
tangent_arrow_2 = ax2.quiver(
    branch[0, 2],
    branch[0, 0],
    0.0,
    0.0,
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:red",
    width=0.006,
)


# ============================================================
# Panel 3: Projection (mu, x2)
# ============================================================

ax3.plot(
    mu_exact,
    x2_exact,
    "--",
    color="0.5",
    label="Exact solution",
)

line31, = ax3.plot(
    [], [],
    color="tab:blue",
    linewidth=2,
    label="Computed branch",
)

point31, = ax3.plot(
    [], [],
    "o",
    color="tab:red",
    markersize=7,
)


ax3.plot(
    z_fold_exact[2],
    z_fold_exact[1],
    marker="o",
    color="black",
    markersize=FOLDSIZE,
    linestyle="None",
    label="Exact fold",
)

ax3.set(
    xlabel=r"$\mu$",
    ylabel=r"$x_2$",
    title=r"Projection $(\mu,x_2)$",
    xlim=(-0.55, 1.15),
)

ax3.grid(True)
ax3.legend()


# Tangent arrow in the (mu, x1)-plane.
tangent_arrow_3 = ax3.quiver(
    branch[0, 2],
    branch[0, 1],
    0.0,
    0.0,
    angles="xy",
    scale_units="xy",
    scale=1,
    color="tab:red",
    width=0.006,
)


# Set y-limits based on exact and computed curves.
x2_min = min(np.min(x2_exact), np.min(branch[:, 1]))
x2_max = max(np.max(x2_exact), np.max(branch[:, 1]))

x2_margin = 0.08*(x2_max - x2_min)

ax3.set_ylim(
    x2_min - x2_margin,
    x2_max + x2_margin,
)


# ============================================================
# Panel 4: Fold test function
# ============================================================

ax4.axhline(
    0.0,
    color="black",
    linestyle="--",
    label=r"$t_\mu=0$",
)

line4, = ax4.plot(
    [], [],
    color="tab:purple",
    linewidth=2,
    label=r"$t_\mu$",
)

point4, = ax4.plot(
    [], [],
    "o",
    color="tab:red",
    markersize=7,
)

t_mu = tangent_branch[:, -1]

t_mu_max = np.max(np.abs(t_mu))
t_mu_limit = 1.1*t_mu_max if t_mu_max > 0 else 1.0

ax4.set(
    xlabel="Continuation step",
    ylabel=r"$t_\mu$",
    title="Fold test function",
    xlim=(0, len(branch) - 1),
    ylim=(-t_mu_limit, t_mu_limit),
)

ax4.grid(True)
ax4.legend()


# ============================================================
# 6. Animation update
# ============================================================

def update(frame):
    """Update all four panels at continuation step frame."""

    # Accumulated numerical branch
    b = branch[:frame + 1]

    # --------------------------------------------------------
    # Panel 1: Three-dimensional solution curve
    # --------------------------------------------------------

    line3d.set_data_3d(
        b[:, 2],
        b[:, 0],
        b[:, 1],
    )

    point3d.set_data_3d(
        [branch[frame, 2]],
        [branch[frame, 0]],
        [branch[frame, 1]],
    )

    # --------------------------------------------------------
    # Panel 2: Projection (mu, x1)
    # --------------------------------------------------------

    line21.set_data(
        b[:, 2],
        b[:, 0],
    )

    point21.set_data(
        [branch[frame, 2]],
        [branch[frame, 0]],
    )

    # --------------------------------------------------------
    # Tangent arrow in the (mu, x1)-plane
    # --------------------------------------------------------
    
    # Projected tangent in data coordinates
    tangent_data = np.array([
        tangent_branch[frame, 2],
        tangent_branch[frame, 0],
    ])
    
    # Transform tangent into display coordinates
    origin = np.array([
        branch[frame, 2],
        branch[frame, 0],
    ])
    
    origin_display = ax2.transData.transform(origin)
    tip_display = ax2.transData.transform(origin + tangent_data)
    
    tangent_display = tip_display - origin_display
    
    # Normalize in display coordinates
    norm = np.linalg.norm(tangent_display)
    
    if norm > 1e-14:
    
        tangent_display /= norm
    
        # Desired arrow length in pixels
        arrow_length = 70.0
    
        # Construct arrow tip in display coordinates
        tip_display = origin_display + arrow_length*tangent_display
    
        # Transform back into data coordinates
        tip_data = ax2.transData.inverted().transform(tip_display)
    
        arrow_data = tip_data - origin
    
        tangent_arrow_2.set_offsets([origin])
        tangent_arrow_2.set_UVC(
            arrow_data[0],
            arrow_data[1],
        )

    # --------------------------------------------------------
    # Panel 3: Projection (mu, x2)
    # --------------------------------------------------------

    line31.set_data(
        b[:, 2],
        b[:, 1],
    )

    point31.set_data(
        [branch[frame, 2]],
        [branch[frame, 1]],
    )


    # --------------------------------------------------------
    # Tangent arrow in the (mu, x2)-plane
    # --------------------------------------------------------
    # Projected tangent in data coordinates
    tangent_data = np.array([
        tangent_branch[frame, 2],
        tangent_branch[frame, 1],
    ])
    
    # Transform tangent into display coordinates
    origin = np.array([
        branch[frame, 2],
        branch[frame, 1],
    ])
    
    origin_display = ax3.transData.transform(origin)
    tip_display = ax3.transData.transform(origin + tangent_data)
    
    tangent_display = tip_display - origin_display
    
    # Normalize in display coordinates
    norm = np.linalg.norm(tangent_display)
    
    if norm > 1e-14:
    
        tangent_display /= norm
    
        # Desired arrow length in pixels
        arrow_length = 70.0
    
        # Construct arrow tip in display coordinates
        tip_display = origin_display + arrow_length*tangent_display
    
        # Transform back into data coordinates
        tip_data = ax3.transData.inverted().transform(tip_display)
    
        arrow_data = tip_data - origin
    
        tangent_arrow_3.set_offsets([origin])
        tangent_arrow_3.set_UVC(
            arrow_data[0],
            arrow_data[1],
        )

    # --------------------------------------------------------
    # Panel 4: Fold test function
    # --------------------------------------------------------
    
    # Adjusted step numbers for all visible points
    steps = np.arange(frame + 1)
    
    for fold_index in fold_indices:
        steps[fold_index:] -= 1
    
    line4.set_data(
        steps,
        tangent_branch[:frame + 1, -1],
    )
    
    point4.set_data(
        [steps[-1]],
        [tangent_branch[frame, -1]],
    )
    return (
        line3d, point3d,
        line21, point21, tangent_arrow_2,
        line31, point31,
        line4, point4,
    )


# ============================================================
# 7. Save initial frame
# ============================================================

output_fig_directory = "fig"
os.makedirs(output_fig_directory, exist_ok=True)

initial_frame_path = os.path.join(
    output_fig_directory,
    "two_state_dist_continuation_initial.png",
)

# Explicitly initialize the artists at the first point.
update(0)

fig.savefig(
    initial_frame_path,
    dpi=300,
    bbox_inches="tight",
)

print(f"Initial frame saved to: {initial_frame_path}")


# ============================================================
# 8. Create animation
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    frames=range(len(branch)),
    interval=30,
    blit=False,
    repeat=False,
    cache_frame_data=False,
)


# ============================================================
# 9. Save animation
# ============================================================

output_directory = "animation"
os.makedirs(output_directory, exist_ok=True)

filename = "two_state_dist_continuation.gif"

output_path = os.path.join(
    output_directory,
    filename,
)

animation.save(
    output_path,
    writer="pillow",
    fps=30,
)

print(f"Animation saved to: {output_path}")

plt.show()
