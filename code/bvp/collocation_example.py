import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation

from hermite_approximation import (
    HermiteApproximation,
    animate_coefficients,
)


# ============================================================
# Function to approximate
# ============================================================

def f(x):
    return np.sin(2.0 * x) + 0.2 * x**2


def df(x):
    return 2.0 * np.cos(2.0 * x) + 0.4 * x


# ============================================================
# Plot exact function and Hermite approximation
# ============================================================

def plot_approximation(approx, f, n_points=500):

    x_plot = np.linspace(
        approx.grid[0],
        approx.grid[-1],
        n_points,
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        x_plot,
        f(x_plot),
        label="Exact function",
    )

    plt.plot(
        x_plot,
        approx(x_plot),
        "--",
        label="Hermite approximation",
    )

    plt.plot(
        approx.grid,
        approx.values,
        "o",
        label="Interpolation points",
    )

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Cubic Hermite approximation")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ============================================================
# Plot local polynomial coefficients
# ============================================================

def plot_coefficients(approx):

    coefficients = approx.coefficients

    interval_centers = 0.5 * (
        approx.grid[:-1] + approx.grid[1:]
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(10, 7),
    )

    for j, ax in enumerate(axes.flat):

        ax.plot(
            interval_centers,
            coefficients[:, j],
            "o-",
        )

        ax.set_title(f"Coefficient $a_{j}$")
        ax.set_xlabel("Interval center")
        ax.set_ylabel(f"$a_{j}$")
        ax.grid(True)

    fig.suptitle("Local cubic Hermite coefficients")
    fig.tight_layout()
    plt.show()


# ============================================================
# Animate improvement through grid refinement
# ============================================================

def save_refinement_animation(
    f,
    df,
    grid,
    interval=1000,
    output_directory="animation",
    filename="hermite_refinement_animation.gif",
):

    if len(grid) < 3:
        raise ValueError(
            "The grid must contain at least three points."
        )

    os.makedirs(output_directory, exist_ok=True)

    # --------------------------------------------------------
    # Evaluation grid and exact solution
    # --------------------------------------------------------

    x_plot = np.linspace(
        grid[0],
        grid[-1],
        1000,
    )

    y_exact = f(x_plot)

    # --------------------------------------------------------
    # Initial approximation: three grid points
    # --------------------------------------------------------

    approx_initial = HermiteApproximation(
        f,
        df,
        np.linspace(grid[0], grid[-1], 3),
    )

    y_initial = approx_initial(x_plot)

    initial_error = np.abs(y_exact - y_initial)
    error_limit = 1.05 * np.max(initial_error)

    if error_limit == 0:
        error_limit = 1.0

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(10, 8),
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # Approximation plot
    ax1.plot(
        x_plot,
        y_exact,
        label="Exact function",
        linewidth=2,
    )

    line_approx, = ax1.plot(
        x_plot,
        y_initial,
        "--",
        label="Hermite approximation",
        linewidth=2,
    )

    points, = ax1.plot(
        approx_initial.grid,
        approx_initial.values,
        "o",
        label="Interpolation points",
        markersize=6,
    )

    ax1.set_xlabel("$t$")
    ax1.set_ylabel("$f(t)$")
    ax1.legend()
    ax1.grid(True)

    # Error plot
    line_error, = ax2.plot(
        x_plot,
        initial_error,
        linewidth=2,
    )

    ax2.set_xlabel("t")
    ax2.set_ylabel("Absolute error")
    ax2.set_ylim(0, error_limit)
    ax2.grid(True)

    title = fig.suptitle(
        "Hermite approximation: 3 grid points"
    )

    fig.tight_layout()

    # --------------------------------------------------------
    # Animation update
    # --------------------------------------------------------

    def update(n_grid_points):

        current_grid = np.linspace(
            grid[0],
            grid[-1],
            n_grid_points,
        )

        approx = HermiteApproximation(
            f,
            df,
            current_grid,
        )

        y_approx = approx(x_plot)
        error = np.abs(y_exact - y_approx)

        line_approx.set_ydata(y_approx)

        points.set_data(
            approx.grid,
            approx.values,
        )

        line_error.set_ydata(error)

        max_error = np.max(error)

        title.set_text(
            "Hermite approximation: "
            f"{n_grid_points} grid points "
            f"(maximum error: {max_error:.3e})"
        )

        return line_approx, points, line_error, title

    # --------------------------------------------------------
    # Create and save animation
    # --------------------------------------------------------

    animation = FuncAnimation(
        fig,
        update,
        frames=range(3, len(grid) + 1),
        interval=interval,
        blit=False,
        repeat=False,
    )

    # --------------------------------------------------------
    # Save initial frame as PNG
    # --------------------------------------------------------

    output_fig_directory = "fig"
    os.makedirs(output_fig_directory, exist_ok=True)

    initial_frame_path = os.path.join(
        output_fig_directory,
        f"{os.path.splitext(filename)[0]}_initial.png",
        )

    fig.savefig(
        initial_frame_path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Initial frame saved to {initial_frame_path}")


    output_path = os.path.join(
        output_directory,
        filename,
    )

    animation.save(
        output_path,
        writer="pillow",
        fps=2,
    )

    print(f"Refinement animation saved to: {output_path}")

    return animation


# ============================================================
# Save coefficient animation
# ============================================================

def save_coefficient_animation(
    approx,
    interval=3,
    frames_per_transition=60,
    output_directory="animation",
    filename="hermite_coefficient_animation.gif",
):

    output_fig_directory = "fig"
    os.makedirs(output_fig_directory, exist_ok=True)
    os.makedirs(output_directory, exist_ok=True)

    animation = animate_coefficients(
        approx,
        interval=interval,
        frames_per_transition=frames_per_transition,
    )

    initial_frame_path = os.path.join(
        output_fig_directory,
        f"{os.path.splitext(filename)[0]}_initial.png",
    )

    animation._fig.savefig(
        initial_frame_path,
        dpi=300,
        bbox_inches="tight",
    )
    
    output_path = os.path.join(
        output_directory,
        filename,
    )

    animation.save(
        output_path,
        writer="pillow",
        fps=25,
    )

    print(f"Coefficient animation saved to: {output_path}")

    return animation


# ============================================================
# Main program
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Construct final Hermite approximation
    # --------------------------------------------------------

    grid = np.linspace(0.0, 5.0, 11)

    approx = HermiteApproximation(
        f,
        df,
        grid,
    )

    # --------------------------------------------------------
    # 2. Visualize final approximation
    # --------------------------------------------------------

    plot_approximation(approx, f)

    # --------------------------------------------------------
    # 3. Visualize local polynomial coefficients
    # --------------------------------------------------------

    plot_coefficients(approx)

    # --------------------------------------------------------
    # 4. Animate grid refinement
    # --------------------------------------------------------

    refinement_animation = save_refinement_animation(
        f,
        df,
        grid,
    )

    # --------------------------------------------------------
    # 5. Animate coefficient changes
    # --------------------------------------------------------

    coefficient_animation = save_coefficient_animation(
        approx,
        interval=3,
        frames_per_transition=60,
    )

    return (
        approx,
        refinement_animation,
        coefficient_animation,
    )


if __name__ == "__main__":

    (
        approx,
        refinement_animation,
        coefficient_animation,
    ) = main()