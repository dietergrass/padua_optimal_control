
import numpy as np

from dataclasses import dataclass
from bvp_collocation import BVPProblem
from mesh import MultiArcMesh

# ============================================================
# Control identifiers
# ============================================================

INTERIOR = 0
LOWER = 1
UPPER = 2


# ============================================================
# Model parameters
# ============================================================

@dataclass
class OCPModelParameters:

    # Fixed initial state
    x0: float = 0.0

    # Upper control bound
    umax: float = 1.0

    # Control regime on each arc, in chronological order
    arc_identifiers: tuple = (INTERIOR,)

    def __post_init__(self):

        if not np.isfinite(self.umax) or self.umax <= 0.0:
            raise ValueError(
                "umax must be finite and strictly positive."
            )

        self.arc_identifiers = tuple(self.arc_identifiers)

        valid_identifiers = (INTERIOR, LOWER, UPPER)

        if not self.arc_identifiers:
            raise ValueError(
                "At least one control arc is required."
            )

        if any(
            identifier not in valid_identifiers
            for identifier in self.arc_identifiers
        ):
            raise ValueError(
                "Unknown control identifier in arc_identifiers."
            )

    @property
    def num_arcs(self):
        return len(self.arc_identifiers)


# ============================================================
# Parameter handling
# ============================================================

def get_switching_points(freepar, modelpar):

    freepar = np.asarray(freepar, dtype=float)

    K = modelpar.num_arcs

    if freepar.size != K:
        raise ValueError(
            f"Expected {K} free parameters, "
            f"received {freepar.size}."
        )

    switches = freepar[:-1]

    bounds = np.concatenate((
        [0.0],
        switches,
        [1.0],
    ))

    if np.any(np.diff(bounds) < 0.0):
        raise ValueError(
            "Switching fractions must be strictly increasing "
            "and lie between zero and one."
        )

    return bounds



# ============================================================
# Physical-time parameter handling
# ============================================================

def get_arc_times(freepar, modelpar):
    """
    Return physical arc boundaries.

    Free parameter convention:
        freepar = [ts_1, ..., ts_(K-1), T]

    Returned boundaries:
        [0, ts_1, ..., ts_(K-1), T]

    Arc numbering internally is zero-based.
    """
    freepar = np.asarray(freepar, dtype=float)
    K = modelpar.num_arcs

    if freepar.size != K:
        raise ValueError(
            f"Expected {K} free parameters, received {freepar.size}."
        )

    if not np.all(np.isfinite(freepar)):
        raise ValueError("Free parameters must be finite.")

    T = freepar[-1]
    switch_times = freepar[:-1]

    boundaries = np.concatenate(([0.0], switch_times, [T]))

    # if T < 0.0:
    #     raise ValueError("Terminal time must be positive.")

    # if np.any(np.diff(boundaries) < 0.0):
    #     raise ValueError(
    #         "Physical arc times must be strictly increasing: "
    #         "0 < ts_1 < ... < ts_(K-1) < T."
    #     )
    return boundaries



# ============================================================
# Optimal control
# ============================================================

def optimal_control(
    t,
    depvar,
    freepar,
    modelpar,
    identifier,
):

    x, lam = depvar

    if identifier == INTERIOR:
        return lam

    elif identifier == LOWER:
        return 0.0

    elif identifier == UPPER:
        return modelpar.umax

    raise ValueError(
        f"Unknown control identifier: {identifier}"
    )


# ============================================================
# Optimal control derivatives
# ============================================================

def optimal_control_jac(
    t,
    depvar,
    freepar,
    modelpar,
    identifier,
):

    if identifier == INTERIOR:
        return np.array([0.0, 1.0])

    elif identifier in (LOWER, UPPER):
        return np.array([0.0, 0.0])

    raise ValueError(
        f"Unknown control identifier: {identifier}"
    )


# ============================================================
# Lagrange multipliers
# ============================================================

def control_multipliers(
    t,
    depvar,
    freepar,
    modelpar,
    identifier,
):

    x, lam = depvar

    if identifier == INTERIOR:

        mu_lower = 0.0
        mu_upper = 0.0

    elif identifier == LOWER:

        mu_lower = -lam
        mu_upper = 0.0

    elif identifier == UPPER:

        mu_lower = 0.0
        mu_upper = lam - modelpar.umax

    else:

        raise ValueError(
            f"Unknown control identifier: {identifier}"
        )

    return mu_lower, mu_upper


# ============================================================
# Hamiltonian
# ============================================================

def hamiltonian(
    t,
    depvar,
    freepar,
    modelpar,
    identifier,
):

    x, lam = depvar

    u = optimal_control(
        t,
        depvar,
        freepar,
        modelpar,
        identifier,
    )

    return (
        x
        - 0.5 * u**2
        + lam * (u - x)
    )


# ============================================================
# Hamiltonian derivatives
# ============================================================

def hamiltonian_derivatives(
    t,
    depvar,
    freepar,
    modelpar,
    identifier,
):

    x, lam = depvar

    u = optimal_control(
        t,
        depvar,
        freepar,
        modelpar,
        identifier,
    )

    H_x = 1.0 - lam
    H_lam = u - x
    H_u = lam - u

    return H_x, H_lam, H_u


# ============================================================
# ODE
# ============================================================

def ode(tau, depvar, arc, freepar, modelpar):
    """
    ODE on a globally normalized mesh tau in [0, 1].

    The collocation solver supplies one-based arc numbers.

    Physical time:
        t = T * tau

    Physical arc duration:
        dt_arc = t_right - t_left

    Transformed ODE:
        dy/ds = dt_arc * f(t, y, u)
    """
    arc_index = arc - 1

    if not 0 <= arc_index < modelpar.num_arcs:
        raise ValueError(
            f"Invalid arc number {arc}. "
            f"Expected 1,...,{modelpar.num_arcs}."
        )

    identifier = modelpar.arc_identifiers[arc_index]

    boundaries = get_arc_times(freepar, modelpar)
    scale = boundaries[arc_index + 1] - boundaries[arc_index]

    t_physical = physical_time(tau, freepar, arc-1)

    u = optimal_control(
        t_physical,
        depvar,
        freepar,
        modelpar,
        identifier,
    )

    x, lam = depvar

    return scale * np.array([
        u - x,
        lam - 1.0,
    ])


def physical_time(tau, freepar, arc):
    """
    Convert normalized mesh coordinates on a given arc
    to physical time.

    Normalized arc coordinates:
        tau in [arc, arc + 1]

    Free parameter convention:
        freepar = [ts_1, ..., ts_(K-1), T]

    Arc identifiers are zero-based.
    """
    freepar = np.asarray(freepar, dtype=float)

    switching_times = np.concatenate((
        [0.0],
        freepar,
    ))

    t_left = switching_times[arc]
    t_right = switching_times[arc + 1]

    tau = np.asarray(tau, dtype=float)

    return (
        t_left
        + (tau - arc) * (t_right - t_left)
    )

# ============================================================
# ODE Jacobian
# ============================================================

def ode_jac(tau, depvar, arc, freepar, modelpar):
    """
    Jacobians of the transformed ODE.

    Free parameter convention:
        [ts_1, ..., ts_(K-1), T]

    This implementation is for the current autonomous model.
    """
    arc_index = arc - 1
    K = modelpar.num_arcs

    if not 0 <= arc_index < K:
        raise ValueError(
            f"Invalid arc number {arc}. Expected 1,...,{K}."
        )

    identifier = modelpar.arc_identifiers[arc_index]
    x, lam = depvar

    if identifier == INTERIOR:
        F_base = np.array([lam - x, lam - 1.0])
        J_y_base = np.array([
            [-1.0, 1.0],
            [ 0.0, 1.0],
        ])

    elif identifier == LOWER:
        F_base = np.array([-x, lam - 1.0])
        J_y_base = np.array([
            [-1.0, 0.0],
            [ 0.0, 1.0],
        ])

    elif identifier == UPPER:
        F_base = np.array([modelpar.umax - x, lam - 1.0])
        J_y_base = np.array([
            [-1.0, 0.0],
            [ 0.0, 1.0],
        ])

    else:
        raise ValueError(f"Unknown control identifier: {identifier}")

    boundaries = get_arc_times(freepar, modelpar)
    scale = boundaries[arc_index + 1] - boundaries[arc_index]

    J_y = scale * J_y_base

    # Derivative of the arc duration with respect to free parameters.
    dscale_dp = np.zeros(K)

    # For arc j:
    #   duration = boundary[j+1] - boundary[j]
    #
    # Switching-time coordinates are freepar[0:K-1].
    # Terminal time is freepar[K-1].
    if arc_index > 0:
        dscale_dp[arc_index - 1] -= 1.0

    if arc_index < K - 1:
        dscale_dp[arc_index] += 1.0
    else:
        dscale_dp[K - 1] += 1.0

    J_p = np.outer(F_base, dscale_dp)

    return J_y, J_p


# ============================================================
# Switching conditions
# ============================================================

def switching_level(
    identifier_left,
    identifier_right,
    modelpar,
):

    pair = {
        identifier_left,
        identifier_right,
    }

    if pair == {INTERIOR, LOWER}:
        return 0.0

    elif pair == {INTERIOR, UPPER}:
        return modelpar.umax

    raise ValueError(
        "Invalid adjacent control regimes: "
        f"{identifier_left} -> {identifier_right}"
    )


# ============================================================
# Boundary conditions
# ============================================================

def bc(y_left, y_right, freepar, modelpar):

    """
    Multi-arc boundary conditions.

    Expected shapes:
        y_left:  (2, num_arcs)
        y_right: (2, num_arcs)

    Columns correspond to arcs in chronological order.
    """

    K = modelpar.num_arcs

    residual = []

    # Initial condition
    residual.append(
        y_left[0, 0] - modelpar.x0
    )

    # Terminal transversality condition
    residual.append(
        y_right[1, K - 1]
    )

    # Interface and switching conditions
    for j in range(K - 1):

        # Continuity of state
        residual.append(
            y_right[0, j] - y_left[0, j + 1]
        )

        # Continuity of costate
        residual.append(
            y_right[1, j] - y_left[1, j + 1]
        )

        # Switching condition
        level = switching_level(
            modelpar.arc_identifiers[j],
            modelpar.arc_identifiers[j + 1],
            modelpar,
        )

        residual.append(
            y_right[1, j] - level
        )
    return np.asarray(residual, dtype=float)


# ============================================================
# Model admissibility
# ============================================================

def check_admissibility(
    arc_solutions,
    modelpar,
    *,
    tol=1e-8,
):

    if len(arc_solutions) != modelpar.num_arcs:
        raise ValueError(
            "Incorrect number of arc solutions."
        )

    arc_results = []

    for y, identifier in zip(
        arc_solutions,
        modelpar.arc_identifiers,
    ):

        y = np.asarray(y)

        if y.ndim != 2 or y.shape[0] != 2:
            raise ValueError(
                "Each arc solution must have shape (2, N)."
            )

        lam = y[1, :]

        if identifier == INTERIOR:

            violation = (
                (lam < -tol)
                | (lam > modelpar.umax + tol)
            )

        elif identifier == LOWER:

            violation = lam > tol

        elif identifier == UPPER:

            violation = lam < modelpar.umax - tol

        else:

            raise ValueError(
                f"Unknown control identifier: {identifier}"
            )

        arc_results.append({
            "admissible": not np.any(violation),
            "violation": violation,
        })

    return {
        "admissible": all(
            result["admissible"]
            for result in arc_results
        ),
        "arc_results": arc_results,
    }



# ============================================================
# Target function
# ============================================================

def target_function(coeff, modelpar):
    """
    Target condition: T = 1.

    The final K entries of coeff contain:
        [ts_1, ..., ts_(K-1), T]
    """
    T = float(coeff[-1])

    return 1.0 - T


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
    Plot state and optimal control against physical time.

    The computational mesh consists of normalized arcs:
        [0, 1], [1, 2], ..., [K-1, K].

    Physical time is calculated separately on each arc.
    """

    import matplotlib.pyplot as plt
    import numpy as np

    T = float(freepar[-1])

    # --------------------------------------------------------
    # Convert normalized mesh coordinates to physical time
    # --------------------------------------------------------

    t_physical = np.empty(mesh.num_points)

    for k in range(mesh.num_arc):

        left = mesh.left_idx[k]
        right = mesh.right_idx[k]

        t_physical[left:right + 1] = physical_time(
            mesh.x[left:right + 1],
            freepar,
            k,
        )

    # --------------------------------------------------------
    # Evaluate optimal control on each arc
    # --------------------------------------------------------

    u = np.empty(mesh.num_points)

    for k, identifier in enumerate(modelpar.arc_identifiers):

        left = mesh.left_idx[k]
        right = mesh.right_idx[k]

        for j in range(left, right + 1):

            u[j] = optimal_control(
                t_physical[j],
                y[:, j],
                freepar,
                modelpar,
                identifier,
            )

    # --------------------------------------------------------
    # Initialize plot
    # --------------------------------------------------------

    if plot_state is None:

        plt.ion()

        fig, (ax_x, ax_u) = plt.subplots(
            2,
            1,
            figsize=(8, 6),
            sharex=True,
        )

        line_x, = ax_x.plot(
            t_physical,
            y[0, :],
            linewidth=2,
            label=r"$x(t)$",
        )

        ax_x.set_ylabel(r"$x(t)$")
        ax_x.grid(True)
        ax_x.legend()

        line_u, = ax_u.plot(
            t_physical,
            u,
            linewidth=2,
            label=r"$u(t)$",
        )

        ax_u.set_xlabel(r"Physical time $t$")
        ax_u.set_ylabel(r"$u(t)$")
        ax_u.grid(True)
        ax_u.legend()

        fig.tight_layout()

        plot_state = {
            "fig": fig,
            "ax_x": ax_x,
            "ax_u": ax_u,
            "line_x": line_x,
            "line_u": line_u,
        }

    # --------------------------------------------------------
    # Update existing plot
    # --------------------------------------------------------

    else:

        ax_x = plot_state["ax_x"]
        ax_u = plot_state["ax_u"]

        line_x = plot_state["line_x"]
        line_u = plot_state["line_u"]

        line_x.set_data(t_physical, y[0, :])
        line_u.set_data(t_physical, u)

        ax_x.relim()
        ax_x.autoscale_view()

        ax_u.relim()
        ax_u.autoscale_view()

    # --------------------------------------------------------
    # Update figure
    # --------------------------------------------------------

    plot_state["fig"].suptitle(
        f"Continuation step {step}: T = {T:.6f}"
    )

    plot_state["fig"].canvas.draw_idle()
    plt.pause(0.05)

    return plot_state
# ============================================================
# Arc addition: INTERIOR -> UPPER, INTERIOR
# ============================================================


def redefinearc_initial(
    mesh,
    coeff,
    modelpar,
    *,
    switch_time=0.0,
    terminal_time=None,
    trivial_arc_mesh_num=5,
    num_ode=2,
):
    """
    Transfer a one-arc INTERIOR solution to a two-arc initial guess.

    Physical intervals:
        UPPER:    [0, ts], with ts = 0 initially
        INTERIOR: [ts, T]

    Computational intervals:
        UPPER:    [0, 1]
        INTERIOR: [1, 2]

    The first arc has zero physical duration. Its state and
    costate are therefore constant and equal to the old solution
    at the switching point.

    The switching time must coincide with an old physical
    grid point.
    """

    # --------------------------------------------------------
    # Unpack old solution
    # --------------------------------------------------------

    n_old = mesh.num_points
    nstate_old = num_ode * n_old

    coeff = np.asarray(coeff, dtype=float)

    if coeff.size != nstate_old + 1:
        raise ValueError(
            "Expected a one-arc coefficient vector containing "
            "the state values and one free parameter T."
        )

    y_old = coeff[:nstate_old].reshape(
        (num_ode, n_old),
        order="F",
    )

    T_old = float(coeff[nstate_old])

    ts = float(switch_time)
    T = T_old if terminal_time is None else float(terminal_time)
    if not (0.0 <= ts < T):
        raise ValueError(
            f"Require 0 <= ts < T, received ts={ts}, T={T}."
        )

    if not np.isclose(T, T_old):
        raise ValueError(
            "terminal_time must equal the original terminal time."
        )

    if trivial_arc_mesh_num < 2:
        raise ValueError(
            "trivial_arc_mesh_num must be at least 2."
        )

    # --------------------------------------------------------
    # Original normalized and physical grid
    # --------------------------------------------------------

    x_old = np.asarray(mesh.x, dtype=float)

    if not np.isclose(x_old[0], 0.0):
        raise ValueError("Old mesh must start at zero.")

    if not np.isclose(x_old[-1], 1.0):
        raise ValueError("Old mesh must end at one.")

    if np.any(np.diff(x_old) <= 0.0):
        raise ValueError(
            "Old mesh coordinates must be strictly increasing."
        )

    t_old = T * x_old

    # --------------------------------------------------------
    # Locate switching point on old physical grid
    # --------------------------------------------------------

    switch_indices = np.flatnonzero(
        np.isclose(
            t_old,
            ts,
            rtol=1e-10,
            atol=1e-12,
        )
    )

    if switch_indices.size != 1:
        raise ValueError(
            f"Switching time {ts} must coincide with exactly "
            "one point of the old physical grid."
        )

    switch_idx = int(switch_indices[0])

    # --------------------------------------------------------
    # First arc: zero physical duration
    # --------------------------------------------------------

    x_upper = np.linspace(
        0.0,
        1.0,
        trivial_arc_mesh_num,
    )

    # All points represent the same physical time ts.
    # Therefore, state and costate are repeated.
    y_switch = y_old[:, switch_idx]

    y_upper = np.repeat(
        y_switch[:, None],
        trivial_arc_mesh_num,
        axis=1,
    )

    # --------------------------------------------------------
    # Second arc: retain original solution
    # --------------------------------------------------------

    t_regular = t_old[switch_idx:]

    x_regular = (
        1.0 + (t_regular - ts) / (T - ts)
    )

    # Enforce exact computational endpoints.
    x_regular[0] = 1.0
    x_regular[-1] = 2.0

    y_regular = y_old[:, switch_idx:].copy()

    # --------------------------------------------------------
    # Assemble multi-arc mesh
    # --------------------------------------------------------

    n_upper = x_upper.size
    n_regular = x_regular.size

    x_new = np.concatenate((
        x_upper,
        x_regular,
    ))

    mesh_new = MultiArcMesh(
        x=x_new,
        left_idx=np.array(
            [0, n_upper],
            dtype=int,
        ),
        right_idx=np.array(
            [
                n_upper - 1,
                n_upper + n_regular - 1,
            ],
            dtype=int,
        ),
    )

    # --------------------------------------------------------
    # Assemble state and costate values
    # --------------------------------------------------------

    y_new = np.concatenate(
        (y_upper, y_regular),
        axis=1,
    )

    # --------------------------------------------------------
    # New free parameters
    # --------------------------------------------------------

    freepar_new = np.array(
        [ts, T],
        dtype=float,
    )

    coeff_new = np.concatenate((
        y_new.ravel(order="F"),
        freepar_new,
    ))

    # --------------------------------------------------------
    # New model parameters
    # --------------------------------------------------------

    modelpar_new = OCPModelParameters(
        x0=modelpar.x0,
        umax=modelpar.umax,
        arc_identifiers=(UPPER, INTERIOR),
    )

    return mesh_new, coeff_new, modelpar_new

# ============================================================
# Problem factory
# ============================================================

def create_ocp_problem(
    *,
    x0=0.0,
    umax=0.5,
    arc_identifiers=(INTERIOR,),
):

    modelpar = OCPModelParameters(
        x0=x0,
        umax=umax,
        arc_identifiers=tuple(arc_identifiers),
    )

    problem = BVPProblem(
        ode=ode,
        bc=bc,
        modelpar=modelpar,
        ode_jac=ode_jac,
        admissibility=check_admissibility,
        plot_solution=plot_solution,
        target_function=target_function,
    )

    return problem
