
import numpy as np

from bvp_collocation import BVPProblem


# ============================================================
# ODE
# ============================================================

def ode(t, y, arc, freepar, modelpar):
    """
    Two-dimensional nonlinear BVP.

        y1' = y2
        y2' = -p*y1 - y1**3
    """

    p = freepar[0]

    y1, y2 = y

    return np.array([
        y2,
        -p * y1 - y1**3,
    ])


# ============================================================
# ODE Jacobian with respect to the state variables
# ============================================================

def ode_jac(t, y, arc, freepar, modelpar):
    p = freepar[0]
    y1 = y[0]

    dfdy = np.array([
        [0.0, 1.0],
        [-p - 3.0 * y1**2, 0.0],
    ])

    dfdpar = np.array([
        [0.0],
        [-y1],
    ])

    return dfdy, dfdpar
# ============================================================
# Boundary conditions
# ============================================================

def bc(y_left, y_right, freepar, modelpar):
    """
    y1(0) = 0
    y1(1) = 0
    """

    return np.array([
        y_left[0],
        y_right[0],
    ])

# ============================================================
# Plotting function
# ============================================================

def plot_solution(
    mesh,
    y,
    freepar,
    *,
    modelpar,
    plot_state=None,
    step=0,
):
    """
    Plot the first state variable during continuation.

    The figure is created on the first call and updated
    on subsequent calls.
    """

    import matplotlib.pyplot as plt

    p = freepar[0]

    if plot_state is None:

        plt.ion()

        fig, ax = plt.subplots()

        line, = ax.plot(
            mesh.x,
            y[0, :],
            linewidth=2,
            label=r"$y_1(t)$",
        )

        ax.set_xlabel(r"$t$")
        ax.set_ylabel(r"$y_1(t)$")
        ax.grid(True)
        ax.legend()

        plot_state = {
            "fig": fig,
            "ax": ax,
            "line": line,
        }

    else:

        fig = plot_state["fig"]
        ax = plot_state["ax"]
        line = plot_state["line"]

        line.set_data(
            mesh.x,
            y[0, :],
        )

        ax.relim()
        ax.autoscale_view()

    ax.set_title(
        f"Continuation step {step}: p = {p:.6f}"
    )

    plot_state["fig"].canvas.draw_idle()
    plt.pause(0.05)

    return plot_state

# ============================================================
# Problem factory
# ============================================================

def create_problem():
    return BVPProblem(
        ode=ode,
        bc=bc,
        modelpar=None,
        ode_jac=ode_jac,
        plot_solution=plot_solution,
    )

# ============================================================
# Initial guess
# ============================================================

def initial_guess(mesh, amplitude=0.5):
    """
    Construct an approximate nontrivial solution.

    The approximation is based on

        y1(t) = A*sin(pi*t)
        y2(t) = A*pi*cos(pi*t)

    and the first-order parameter approximation

        p = pi**2 - 3/4*A**2.
    """

    t = mesh.x

    p0 = np.pi**2 - 0.75 * amplitude**2

    y0 = np.vstack([
        amplitude * np.sin(np.pi * t),
        amplitude * np.pi * np.cos(np.pi * t),
    ])

    freepar0 = np.array([p0])

    return y0, freepar0
