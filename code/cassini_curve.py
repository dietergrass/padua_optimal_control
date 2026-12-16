# cassini_curve.py

import numpy as np
import matplotlib.pyplot as plt
import os

from matplotlib.animation import FuncAnimation
from pseudo_arclength import pseudo_arclength


# ============================================================
# Disturbed Cassini curve
# ============================================================

# Fixed parameter specifications
a = 1.1
b = -5.0
c = 1.0
d = 0.1
e = 1.0
f = 0.1


def F(z):
    """
    Implicit curve F(x, mu) = 0.

    Parameters
    ----------
    z : array_like
        State and continuation parameter [x, mu].
    """
    x, mu = z

    return (
        (x**2 + mu**2)**2
        - 2*c**2*(x**2 - mu**2)
        - (a**4 - c**4)
        - b*(d + mu)**3
        - e*(f + x)**3
    )


def F_grid(x, mu):
    """
    Vectorized evaluation of the implicit curve
    on a meshgrid.
    """
    return (
        (x**2 + mu**2)**2
        - 2*c**2*(x**2 - mu**2)
        - (a**4 - c**4)
        - b*(d + mu)**3
        - e*(f + x)**3
    )

def DF(z):
    """
    Jacobian of the scalar equation F(x, mu) = 0.

    Returns
    -------
    ndarray, shape (1, 2)
    """
    x, mu = z

    Fx = (
        4.0 * x * (x**2 + mu**2)
        - 4.0 * c**2 * x
        - 3.0 * e * (f + x)**2
    )

    Fmu = (
        4.0 * mu * (x**2 + mu**2)
        + 4.0 * c**2 * mu
        - 3.0 * b * (d + mu)**2
    )

    return np.array([[Fx, Fmu]])

# ============================================================
# Main program
# ============================================================


# ============================================================
# Main program
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Initial solution
    # --------------------------------------------------------

    z0 = np.array([2.0, 0.0])

    # --------------------------------------------------------
    # Run pseudo-arclength continuation
    # --------------------------------------------------------

    branch, info, tangent_branch, status_info = pseudo_arclength(
        F,
        z0,
        DF=DF,
        admissibility=None,
        tangent0=None,
        moore_penrose=True,
        ds=0.02,
        max_ds=0.02,
        n_steps=1200,
        detect_closed=True,
        closure_tol=0.02,
        min_closure_steps=20,
        detect_folds=True,
        line_search=True,
    )

    x = branch[:, 0]
    mu = branch[:, 1]

    # --------------------------------------------------------
    # Extract limit points and their branch indices
    # --------------------------------------------------------

    limit_point_records = [
        item for item in info
        if item["type"] == "limit_point"
    ]

    fold_indices = np.array([
        item["index"]
        for item in limit_point_records
    ], dtype=int)

    limit_points = np.array([
        item["z"]
        for item in limit_point_records
    ]).reshape(-1, branch.shape[1])

    # --------------------------------------------------------
    # Display continuation results
    # --------------------------------------------------------

    print("\nPSEUDO-ARCLENGTH CONTINUATION")
    print(f"{'k':>4} {'x':>12} {'mu':>12}")
    print("-" * 32)

    for k, (xi, mui) in enumerate(branch):
        print(f"{k:4d} {xi:12.6f} {mui:12.6f}")

    # --------------------------------------------------------
    # Display continuation information
    # --------------------------------------------------------

    print("\nCONTINUATION INFO")
    print(f"{'Type':<15} {'Index':>5} {'x':>16} {'mu':>16}")
    print("-" * 58)

    for item in info:

        xi, mui = item["z"]

        print(
            f"{item['type']:<15} "
            f"{item['index']:5d} "
            f"{xi:16.10f} "
            f"{mui:16.10f}"
        )

    # --------------------------------------------------------
    # Display computed limit points
    # --------------------------------------------------------

    print("\nCOMPUTED LIMIT POINTS")
    print(f"{'Branch index':>12} {'x':>16} {'mu':>16}")
    print("-" * 48)

    for index, (x_fold, mu_fold) in zip(
        fold_indices,
        limit_points,
    ):
        print(
            f"{index:12d} "
            f"{x_fold:16.10f} "
            f"{mu_fold:16.10f}"
        )

    # --------------------------------------------------------
    # Display continuation status
    # --------------------------------------------------------

    print("\nCONTINUATION STATUS")
    print(f"Status:  {status_info['status']}")
    print(f"Message: {status_info['message']}")
    print(f"Accepted steps: {status_info['steps_completed']}")

    # --------------------------------------------------------
    # Construct grid for implicit curve
    # --------------------------------------------------------

    margin_x = 0.15
    margin_mu = 0.15

    x_grid = np.linspace(
        np.min(x) - margin_x,
        np.max(x) + margin_x,
        500,
    )

    mu_grid = np.linspace(
        np.min(mu) - margin_mu,
        np.max(mu) + margin_mu,
        500,
    )

    MU, X = np.meshgrid(mu_grid, x_grid)

    F_grid_values = F_grid(X, MU)

    # --------------------------------------------------------
    # Animation settings
    # --------------------------------------------------------

    frame_indices = np.arange(0, len(branch), 2)

    if frame_indices[-1] != len(branch) - 1:
        frame_indices = np.append(
            frame_indices,
            len(branch) - 1,
        )

    # --------------------------------------------------------
    # Initialize figure
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.set_xlim(mu_grid[0], mu_grid[-1])
    ax.set_ylim(x_grid[0], x_grid[-1])

    ax.set_xlabel(r"Parameter $\mu$")
    ax.set_ylabel(r"State $x$")
    ax.set_title("Pseudo-arclength continuation")

    ax.grid(True, alpha=0.2)

    # --------------------------------------------------------
    # Plot complete implicit curve
    # --------------------------------------------------------

    ax.contour(
        MU,
        X,
        F_grid_values,
        levels=[0],
        colors="lightgray",
        linewidths=1.5,
    )

    # --------------------------------------------------------
    # Continuation branch
    # --------------------------------------------------------

    branch_line, = ax.plot(
        [],
        [],
        color="tab:blue",
        linewidth=1.8,
        label="Computed continuation",
    )

    current_point, = ax.plot(
        [],
        [],
        "o",
        color="tab:blue",
        markersize=6,
    )

    # --------------------------------------------------------
    # Refined limit points
    # --------------------------------------------------------

    limit_point_markers, = ax.plot(
        [],
        [],
        "o",
        color="red",
        markersize=7,
        label="Computed limit points",
    )

    ax.legend(loc="upper left")

    # --------------------------------------------------------
    # Animation update
    # --------------------------------------------------------

    def update(frame):

        # Continuation branch
        branch_line.set_data(
            mu[:frame + 1],
            x[:frame + 1],
        )

        current_point.set_data(
            [mu[frame]],
            [x[frame]],
        )

        # Refined limit points
        reached = fold_indices <= frame

        visible_points = limit_points[reached]

        limit_point_markers.set_data(
            visible_points[:, 1],
            visible_points[:, 0],
        )

        ax.set_title(
            "Pseudo-arclength continuation "
            f"(step {frame + 1}/{len(branch)})"
        )

        return (
            branch_line,
            current_point,
            limit_point_markers,
        )

    # --------------------------------------------------------
    # Save initial frame as PNG
    # --------------------------------------------------------

    output_fig_directory = "fig"
    os.makedirs(output_fig_directory, exist_ok=True)

    initial_frame_path = os.path.join(
        output_fig_directory,
        "disturbed_cassini_initial.png",
    )

    legend = ax.get_legend()
    
    if legend is not None:
        legend.set_visible(False)
    
    fig.savefig(
        initial_frame_path,
        dpi=300,
        bbox_inches="tight",
    )
    
    print(f"Initial frame saved to {initial_frame_path}")
    
    if legend is not None:
        legend.set_visible(True)
        

    # --------------------------------------------------------
    # Create animation
    # --------------------------------------------------------

    animation = FuncAnimation(
        fig,
        update,
        frames=frame_indices,
        interval=30,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )

    # --------------------------------------------------------
    # Save animation
    # --------------------------------------------------------

    output_directory = "animation"
    filename = "disturbed_cassini.gif"

    os.makedirs(output_directory, exist_ok=True)

    output_path = os.path.join(
        output_directory,
        filename,
    )

    animation.save(
        output_path,
        writer="pillow",
        fps=30,
    )

    print(f"\nAnimation saved to: {output_path}")

    # --------------------------------------------------------
    # Display animation
    # --------------------------------------------------------

    plt.tight_layout()
    plt.show()
