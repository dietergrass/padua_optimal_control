
import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from pseudo_arclength import pseudo_arclength


# ============================================================
# 1. Problem definition
# ============================================================

FOLDSIZE = 7


def F_test(z):
    """
    Nonlinear system F(x1, x2, mu) = 0.

    x1**2 + mu - 1 = 0
    x2 - x1**2 = 0
    """
    x1, x2, mu = z

    return np.array([
        x1**2 + mu - 1.0,
        x2 - x1**2,
    ])


def DF_test(z):
    """Analytical Jacobian with respect to (x1, x2, mu)."""
    x1, x2, mu = z

    return np.array([
        [2.0*x1, 0.0, 1.0],
        [-2.0*x1, 1.0, 0.0],
    ])


def exact_branch(x1):
    """Exact solution parameterized by x1."""
    return np.array([
        x1,
        x1**2,
        1.0 - x1**2,
    ])


# ============================================================
# 2. Run continuation
# ============================================================

z0 = exact_branch(-1.25)

branch, info, tangent_branch, status_info = pseudo_arclength(
    F_test,
    z0,
    DF=DF_test,
    ds=0.035,
    min_ds=1e-6,
    max_ds=0.035,
    n_steps=110,
    tol=1e-11,
    max_iter=20,
    moore_penrose=True,
    detect_folds=True,
    fold_tol=1e-8,
    min_tangent_alignment=0.85,
    detect_closed=False,
)

z_fold_exact = np.array([0.0, 0.0, 1.0])

# Extract refined limit points from the point records.
limit_point_records = [
    item for item in info
    if item["type"] == "limit_point"
]

limit_points = np.array([
    item["z"] for item in limit_point_records
]).reshape(-1, branch.shape[1])

# Exact indices in branch and tangent_branch.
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
# 4. Exact solution curve
# ============================================================

x_grid = np.linspace(-1.45, 1.45, 400)

x2_exact = x_grid**2
mu_exact = 1.0 - x_grid**2


# ============================================================
# 5. Figure layout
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
    x_grid,
    x2_exact,
    "--",
    color="0.5",
    label="Exact solution",
)

ax1.plot(
    branch[:, 2],
    branch[:, 0],
    branch[:, 1],
    color="tab:blue",
    alpha=0.3,
    label="Computed branch",
)

ax1.scatter(
    [z_fold_exact[2]],
    [z_fold_exact[0]],
    [z_fold_exact[1]],
    color="black",
    marker="o",
    label="Exact fold",
)

line3d, = ax1.plot(
    [], [], [],
    color="tab:blue",
    linewidth=2,
)

point3d, = ax1.plot(
    [], [], [],
    "o",
    color="tab:red",
    markersize=7,
)

fold3d, = ax1.plot(
    [], [], [],
    "D",
    color="tab:green",
    linestyle="None",
    markersize=FOLDSIZE,
    label="Computed folds",
)

ax1.set(
    xlabel=r"$\mu$",
    ylabel=r"$x_1$",
    zlabel=r"$x_2$",
    title="Solution curve in $R^3$",
)

ax1.legend()


# ============================================================
# Panel 2: Projection (mu, x1)
# ============================================================

ax2.plot(
    mu_exact,
    x_grid,
    "--",
    color="0.5",
    label="Exact solution",
)

line21, = ax2.plot(
    [], [],
    color="tab:blue",
    linewidth=2,
)

point21, = ax2.plot(
    [], [],
    "o",
    color="tab:red",
)

fold21, = ax2.plot(
    [], [],
    "D",
    color="tab:green",
    markersize=FOLDSIZE,
    linestyle="None",
    label="Computed folds",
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
)

point31, = ax3.plot(
    [], [],
    "o",
    color="tab:red",
)

ax3.plot(
    z_fold_exact[2],
    z_fold_exact[1],
    "o",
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
    ylim=(-0.1, 2.2),
)

ax3.grid(True)
ax3.legend()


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
    """Update all panels at continuation point frame."""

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

    # Show folds reached so far.
    visible_folds = fold_indices[fold_indices <= frame]

    fold3d.set_data_3d(
        branch[visible_folds, 2],
        branch[visible_folds, 0],
        branch[visible_folds, 1],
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

    fold21.set_data(
        branch[visible_folds, 2],
        branch[visible_folds, 0],
    )

    # --------------------------------------------------------
    # Tangent arrow in the (mu, x1)-plane
    # --------------------------------------------------------

    tangent_data = np.array([
        tangent_branch[frame, 2],
        tangent_branch[frame, 0],
    ])

    origin = np.array([
        branch[frame, 2],
        branch[frame, 0],
    ])

    origin_display = ax2.transData.transform(origin)
    tip_display = ax2.transData.transform(origin + tangent_data)

    tangent_display = tip_display - origin_display
    norm = np.linalg.norm(tangent_display)

    if norm > 1e-14:
        tangent_display /= norm

        arrow_length = 70.0
        tip_display = origin_display + arrow_length*tangent_display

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
    # Panel 4: Fold test function
    # --------------------------------------------------------

    line4.set_data(
        np.arange(frame + 1),
        tangent_branch[:frame + 1, -1],
    )

    point4.set_data(
        [frame],
        [tangent_branch[frame, -1]],
    )

    return (
        line3d, point3d, fold3d,
        line21, point21, fold21, tangent_arrow_2,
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
    "two_state_continuation_initial.png",
)

# Initialize all artists at the first continuation point.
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

filename = "two_state_continuation.gif"
output_path = os.path.join(output_directory, filename)

animation.save(
    output_path,
    writer="pillow",
    fps=30,
)

print(f"\nAnimation saved to: {output_path}")

plt.show()
