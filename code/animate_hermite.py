
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from matplotlib.animation import FuncAnimation, PillowWriter


def animate_hermite_collocation(
    f,
    t_nodes,
    y_start,
    y_end,
    name="hermite_collocation",
    n_frames=100,
    interval_ms=40,
    tangent_length=0.15,
    fps=25,
):
    """
    Animate cubic Hermite collocation polynomials on
    an arbitrary number of adjacent, nonuniform intervals.

    Saves:
        animation/<name>.gif
        fig/<name>_initial.png
    """

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    os.makedirs("animation", exist_ok=True)
    os.makedirs("fig", exist_ok=True)

    gif_path = os.path.join("animation", name + ".gif")
    png_path = os.path.join("fig", name + "_initial.png")

    # --------------------------------------------------------
    # Input data
    # --------------------------------------------------------

    t_nodes = np.asarray(t_nodes, dtype=float)
    y_start = np.asarray(y_start, dtype=float)
    y_end = np.asarray(y_end, dtype=float)

    n_nodes = len(t_nodes)
    n_intervals = n_nodes - 1

    if n_nodes < 2:
        raise ValueError("At least two nodes are required.")

    if y_start.shape != (n_nodes,) or y_end.shape != (n_nodes,):
        raise ValueError("y_start and y_end must match the number of nodes.")

    if not np.all(np.diff(t_nodes) > 0):
        raise ValueError("Time nodes must be strictly increasing.")

    if n_frames < 2:
        raise ValueError("n_frames must be at least 2.")

    if tangent_length < 0:
        raise ValueError("tangent_length must be nonnegative.")

    
    # --------------------------------------------------------
    # Precompute nodal configurations and dynamics
    # --------------------------------------------------------
    
    animation_parameters = np.linspace(0.0, 1.0, n_frames)
    
    nodal_values = np.empty((n_frames, n_nodes))
    dynamics_values = np.empty((n_frames, n_nodes))
    
    for k, s in enumerate(animation_parameters):
    
        alpha = 3*s**2 - 2*s**3
    
        y = (1-alpha)*y_start + alpha*y_end
    
        nodal_values[k, :] = y
    
        dynamics_values[k, :] = np.array([
            f(t_nodes[j], y[j])
            for j in range(n_nodes)
        ])
    
    # Fixed dynamics limits over the complete animation
    f_min = np.min(dynamics_values)
    f_max = np.max(dynamics_values)
    
    f_range = max(f_max - f_min, 1.0)
    
    f_ylim = (
        f_min - 0.3*f_range,
        f_max + 0.4*f_range
    )
    
    # --------------------------------------------------------
    # Cubic Hermite polynomial
    # --------------------------------------------------------

    def hermite_polynomial(t, ta, tb, ya, yb, fa, fb):

        h = tb - ta
        tau = (t - ta) / h

        H00 = 2*tau**3 - 3*tau**2 + 1
        H10 = tau**3 - 2*tau**2 + tau
        H01 = -2*tau**3 + 3*tau**2
        H11 = tau**3 - tau**2

        return (
            H00 * ya
            + H10 * h * fa
            + H01 * yb
            + H11 * h * fb
        )

    def hermite_derivative(t, ta, tb, ya, yb, fa, fb):
        """
        Derivative of the cubic Hermite interpolating polynomial.
        """
    
        h = tb - ta
        tau = (t - ta) / h
    
        dH00 = 6*tau**2 - 6*tau
        dH10 = 3*tau**2 - 4*tau + 1
        dH01 = -6*tau**2 + 6*tau
        dH11 = 3*tau**2 - 2*tau
    
        return (
            dH00 * ya
            + dH10 * h * fa
            + dH01 * yb
            + dH11 * h * fb
        ) / h

    # --------------------------------------------------------
    # Plotting grid for each interval
    # --------------------------------------------------------

    t_plot = [
        np.linspace(t_nodes[j], t_nodes[j+1], 100)
        for j in range(n_intervals)
    ]

    # --------------------------------------------------------
    # Figure layout
    # --------------------------------------------------------
    
    fig, (ax_poly, ax_dynamics, ax_nodes) = plt.subplots(
        3, 1,
        figsize=(11, 9),
        gridspec_kw={"height_ratios": [3, 1.2, 1.2]}
    )
    
    fig.subplots_adjust(hspace=0.45)
    
    y_min = min(np.min(y_start), np.min(y_end))
    y_max = max(np.max(y_start), np.max(y_end))
    y_range = max(y_max - y_min, 1.0)
    
    # --------------------------------------------------------
    # Upper panel: Hermite polynomials
    # --------------------------------------------------------
    
    ax_poly.set_xlim(t_nodes[0], t_nodes[-1])
    ax_poly.set_ylim(
        y_min - 0.5*y_range,
        y_max + 0.5*y_range
    )
    
    ax_poly.set_xlabel("Time $t$")
    ax_poly.set_ylabel("$x(t)$")
    ax_poly.set_title("Piecewise cubic Hermite interpolation")
    ax_poly.grid(True)
    
    for tj in t_nodes:
        ax_poly.axvline(
            tj, linestyle=":", color="gray",
            linewidth=0.8, alpha=0.6
        )
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_intervals))
    
    polynomial_lines = []
    
    for j in range(n_intervals):
        line, = ax_poly.plot(
            [], [],
            linewidth=2,
            color=colors[j],
            label=rf"$[t_{j},t_{j+1}]$"
        )
        polynomial_lines.append(line)
    
    endpoint_points, = ax_poly.plot(
        [], [], "ko", markersize=6, label="Nodal values"
    )
    
    tangent_lines = []
    
    for j in range(n_intervals):
        for side in range(2):
            line, = ax_poly.plot(
                [], [], "--",
                color=colors[j],
                linewidth=1.2
            )
            tangent_lines.append(line)
    
    # Midpoint tangent comparisons
    midpoint_tangent_lines = []
    
    for j in range(n_intervals):
        line1, = ax_poly.plot([], [], "-", color="black", linewidth=2)
        line2, = ax_poly.plot([], [], "--", color="red", linewidth=2)
    
        midpoint_tangent_lines.extend([line1, line2])
    
    legend_handles = [
        Line2D([0], [0], color=colors[j], linewidth=2,
               label=rf"$[t_{j},t_{j+1}]$")
        for j in range(n_intervals)
    ]
    
    legend_handles += [
        Line2D([0], [0], color="black", linewidth=2,
               label="Hermite polynomial tangent"),
        Line2D([0], [0], color="red", linestyle="--", linewidth=2,
               label="ODE tangent at midpoint"),
        Line2D([0], [0], color="black", marker="o", linestyle="None",
               label="Nodal values")
    ]
    
    ax_poly.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98)
    )
    
    # --------------------------------------------------------
    # Middle panel: dynamics at the nodes
    # --------------------------------------------------------
    
    node_indices = np.arange(n_nodes)
    
    ax_dynamics.set_xlim(-0.5, n_nodes - 0.5)
    ax_dynamics.set_ylim(*f_ylim)
    
    ax_dynamics.set_xticks(node_indices)
    ax_dynamics.set_xticklabels([
        rf"$x_{j}$" for j in range(n_nodes)
    ])
    
    ax_dynamics.set_ylabel(r"$f(x)$")
    ax_dynamics.set_title("Dynamics at the collocation nodes")
    ax_dynamics.grid(True)
    
    dynamics_line, = ax_dynamics.plot(
        [], [], "o-", linewidth=2, markersize=8
    )
    
    dynamics_labels = [
        ax_dynamics.text(0, 0, "", ha="center", va="bottom")
        for _ in range(n_nodes)
    ]
    
    # --------------------------------------------------------
    # Bottom panel: nodal values
    # --------------------------------------------------------
    
    ax_nodes.set_xlim(-0.5, n_nodes - 0.5)
    ax_nodes.set_ylim(
        y_min - 0.5*y_range,
        y_max + 0.5*y_range
    )
    
    ax_nodes.set_xticks(node_indices)
    ax_nodes.set_xticklabels([
        rf"$x_{j}$" for j in range(n_nodes)
    ])
    
    ax_nodes.set_ylabel("Nodal value")
    ax_nodes.set_title("Evolution of the nodal values")
    ax_nodes.grid(True)
    
    node_line, = ax_nodes.plot(
        [], [], "o-", linewidth=2, markersize=8
    )
    
    value_labels = [
        ax_nodes.text(0, 0, "", ha="center", va="bottom")
        for _ in range(n_nodes)
    ]    
    
    # --------------------------------------------------------
    # Animation update
    # --------------------------------------------------------
    
    def update(frame):
    
        y = nodal_values[frame]
        f_values = dynamics_values[frame]
    
        s = animation_parameters[frame]
    
        # ----------------------------------------------------
        # Update Hermite polynomials and endpoint tangents
        # ----------------------------------------------------
    
        for j in range(n_intervals):
    
            ta = t_nodes[j]
            tb = t_nodes[j+1]
    
            ya = y[j]
            yb = y[j+1]
    
            fa = f_values[j]
            fb = f_values[j+1]
    
            p = hermite_polynomial(
                t_plot[j], ta, tb, ya, yb, fa, fb
            )
    
            polynomial_lines[j].set_data(t_plot[j], p)
    
            h = tb - ta
            dt = tangent_length * h
    
            # Left endpoint tangent
            tt = np.array([ta, ta + dt])
            yy = ya + fa*(tt - ta)
    
            tangent_lines[2*j].set_data(tt, yy)
    
            # Right endpoint tangent
            tt = np.array([tb - dt, tb])
            yy = yb + fb*(tt - tb)
    
            tangent_lines[2*j+1].set_data(tt, yy)

            # ----------------------------------------------------
            # Midpoint tangent comparison
            # ----------------------------------------------------
            
            tm = 0.5 * (ta + tb)
            
            # Hermite polynomial at midpoint
            xm = hermite_polynomial(
                tm, ta, tb, ya, yb, fa, fb
            )
            
            # Derivative of Hermite polynomial at midpoint
            slope_hermite = hermite_derivative(
                tm, ta, tb, ya, yb, fa, fb
            )
            
            # ODE derivative evaluated at midpoint state
            slope_ode = f(tm, xm)
            
            # Draw short tangent segments
            dt_mid = 0.15 * (tb - ta)
            
            tt = np.array([tm - dt_mid, tm + dt_mid])
            
            # Tangent of cubic Hermite polynomial
            yy_hermite = xm + slope_hermite * (tt - tm)
            
            # Tangent prescribed by the ODE
            yy_ode = xm + slope_ode * (tt - tm)
            
            midpoint_tangent_lines[2*j].set_data(
                tt, yy_hermite
            )
            
            midpoint_tangent_lines[2*j+1].set_data(
                tt, yy_ode
            )
    
        # ----------------------------------------------------
        # Update nodal values
        # ----------------------------------------------------
    
        endpoint_points.set_data(t_nodes, y)
        node_line.set_data(node_indices, y)
    
        for j in range(n_nodes):
            value_labels[j].set_position(
                (node_indices[j], y[j] + 0.04*y_range)
            )
            value_labels[j].set_text(f"{y[j]:.3f}")
    
        # ----------------------------------------------------
        # Update dynamics panel
        # ----------------------------------------------------
    
        dynamics_line.set_data(node_indices, f_values)
    
        for j in range(n_nodes):
            dynamics_labels[j].set_position(
                (node_indices[j], f_values[j] + 0.04*f_range)
            )
            dynamics_labels[j].set_text(f"{f_values[j]:.3f}")
    
        ax_poly.set_title(
            "Piecewise cubic Hermite interpolation "
            f"(animation parameter = {s:.2f})"
        )
    
        return (
            *polynomial_lines,
            *tangent_lines,
            *midpoint_tangent_lines,
            endpoint_points,
            node_line,
            dynamics_line,
            *value_labels,
            *dynamics_labels
        )
    # --------------------------------------------------------
    # Save initial configuration
    # --------------------------------------------------------
    
    update(0)
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    
    # --------------------------------------------------------
    # Create animation
    # --------------------------------------------------------
    
    animation = FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=interval_ms,
        blit=False,
        repeat=True
    )
    
    # --------------------------------------------------------
    # Save GIF
    # --------------------------------------------------------
    
    animation.save(
        gif_path,
        writer=PillowWriter(fps=fps)
    )
    
    print(f"Initial frame saved to: {png_path}")
    print(f"Animation saved to:     {gif_path}")
    
    plt.show()
    
    return animation

# ============================================================
# Example
# ============================================================

if __name__ == "__main__":

    def f(t, y):
        return y - y**2 + 0.2*np.sin(t)

    animation = animate_hermite_collocation(
        f,
        t_nodes=[0.0, 0.5, 1.1, 2.0],
        y_start=[0.8, 0.4, 1.35, 0.5],
        y_end=[0.4, 0.6, 0.8, 1],
        name="hermite_collocation",
        n_frames=120,
        interval_ms=40,
        fps=25,
        tangent_length=0.3
    )
