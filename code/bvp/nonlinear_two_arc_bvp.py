
import numpy as np

from bvp_collocation import BVPProblem
from mesh import MultiArcMesh


# ============================================================
# Model parameters
# ============================================================

def create_modelpar():
    return {
        "arc_shift": np.array([0.0, 0.1]),
        "num_arcs": 2,
    }


# ============================================================
# ODE
# ============================================================

def ode(t, y, arc, freepar, modelpar):
    """
    Two-arc nonlinear BVP.

    Arc 1: t in [0, 1]
    Arc 2: t in [1, 2]

        y1' = y2
        y2' = -(p + delta_arc)*y1 - y1**3
    """

    p = float(freepar[0])

    arc_index = arc - 1

    if arc_index < 0 or arc_index >= modelpar["num_arcs"]:
        raise ValueError(f"Invalid arc number: {arc}")

    q = p + modelpar["arc_shift"][arc_index]

    y1 = y[0]
    y2 = y[1]

    return np.array([
        y2,
        -q * y1 - y1**3,
    ])


# ============================================================
# ODE Jacobian
# ============================================================

def ode_jac(t, y, arc, freepar, modelpar):

    p = float(freepar[0])

    arc_index = arc - 1
    q = p + modelpar["arc_shift"][arc_index]

    y1 = y[0]

    dfdy = np.array([
        [0.0, 1.0],
        [-q - 3.0 * y1**2, 0.0],
    ])

    dfdpar = np.array([
        [0.0],
        [-y1],
    ])

    return dfdy, dfdpar


# ============================================================
# Boundary and interface conditions
# ============================================================

def bc(y_left, y_right, freepar, modelpar):
    """
    Two external boundary conditions:

        y1(0) = 0
        y1(2) = 0

    Two interface conditions:

        y1(1-) = y1(1+)
        y2(1-) = y2(1+)

    Expected endpoint array layout:

        y_left[:, 0]  = left endpoint of arc 1
        y_left[:, 1]  = left endpoint of arc 2

        y_right[:, 0] = right endpoint of arc 1
        y_right[:, 1] = right endpoint of arc 2
    """

    if y_left.shape != (2, 2):
        raise ValueError(
            f"Expected y_left shape (2, 2), got {y_left.shape}."
        )

    if y_right.shape != (2, 2):
        raise ValueError(
            f"Expected y_right shape (2, 2), got {y_right.shape}."
        )

    # External boundary conditions.
    bc_left = y_left[0, 0]
    bc_right = y_right[0, 1]

    # Continuity at the switching point.
    interface = (
        y_right[:, 0] - y_left[:, 1]
    )

    return np.concatenate((
        [bc_left, bc_right],
        interface,
    ))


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

    import matplotlib.pyplot as plt

    p = float(freepar[0])

    if plot_state is None:

        plt.ion()

        fig, ax = plt.subplots()

        line, = ax.plot(
            mesh.x,
            y[0, :],
            linewidth=2,
            label=r"$y_1(t)$",
        )

        ax.axvline(
            1.0,
            linestyle="--",
            color="black",
            alpha=0.5,
            label="Arc interface",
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
        modelpar=create_modelpar(),
        ode_jac=ode_jac,
        plot_solution=plot_solution,
    )


# ============================================================
# Initial mesh
# ============================================================

def create_initial_mesh(
    num_intervals_per_arc=20,
):
    """
    Create a two-arc mesh.

    The switching point t=1 is represented twice:
    once as the right endpoint of arc 1 and once
    as the left endpoint of arc 2.
    """

    n = num_intervals_per_arc + 1

    x1 = np.linspace(0.0, 1.0, n)
    x2 = np.linspace(1.0, 2.0, n)

    x = np.concatenate((
        x1,
        x2,
    ))

    return MultiArcMesh(
        x=x,
        left_idx=np.array([0, n]),
        right_idx=np.array([n - 1, 2*n - 1]),
    )


# ============================================================
# Initial guess
# ============================================================

def initial_guess(mesh, amplitude=0.5):
    """
    Approximate the fundamental nontrivial solution.

    The total interval has length 2, so the first
    approximation is

        y1(t) = A*sin(pi*t/2)

        y2(t) = A*pi/2*cos(pi*t/2)

    The initial parameter is adjusted for the average
    arc coefficient.
    """

    t = mesh.x

    shifts = create_modelpar()["arc_shift"]
    mean_shift = np.mean(shifts)

    p0 = (
        (np.pi / 2.0)**2
        - 0.75 * amplitude**2
        - mean_shift
    )

    y0 = np.vstack([
        amplitude * np.sin(np.pi * t / 2.0),
        amplitude * np.pi / 2.0 * np.cos(np.pi * t / 2.0),
    ])

    freepar0 = np.array([p0])

    return y0, freepar0
