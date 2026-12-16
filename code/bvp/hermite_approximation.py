
import numpy as np


class HermiteApproximation:
    """
    Piecewise cubic Hermite approximation.

    On every interval, the polynomial interpolates both
    the function and its derivative at the two endpoints.

    The resulting approximation is C1 continuous.
    """

    def __init__(self, f, df, grid):
        self.f = f
        self.df = df
        self.grid = np.asarray(grid, dtype=float)

        if self.grid.ndim != 1 or len(self.grid) < 2:
            raise ValueError("Grid must contain at least two points.")

        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("Grid must be strictly increasing.")

        self.values = np.asarray(
            [self.f(x) for x in self.grid],
            dtype=float
        )

        self.derivatives = np.asarray(
            [self.df(x) for x in self.grid],
            dtype=float
        )

        if self.values.ndim != 1 or self.derivatives.ndim != 1:
            raise ValueError("This implementation expects scalar functions.")

        self.coefficients = []
        self._construct()

    def _construct(self):
        for i in range(len(self.grid) - 1):
            x_left = self.grid[i]
            x_right = self.grid[i + 1]
            h = x_right - x_left

            y_left = self.values[i]
            y_right = self.values[i + 1]

            dy_left = self.derivatives[i]
            dy_right = self.derivatives[i + 1]

            a0 = y_left
            a1 = h * dy_left

            a2 = (
                3.0 * (y_right - y_left)
                - h * (2.0 * dy_left + dy_right)
            )

            a3 = (
                2.0 * (y_left - y_right)
                + h * (dy_left + dy_right)
            )

            self.coefficients.append(
                np.array([a0, a1, a2, a3])
            )

        self.coefficients = np.asarray(self.coefficients)

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        scalar_input = x.ndim == 0
        x_flat = np.atleast_1d(x)

        if np.any(x_flat < self.grid[0]) or np.any(x_flat > self.grid[-1]):
            raise ValueError("Evaluation outside the grid.")

        result = np.empty_like(x_flat)

        for k, value in enumerate(x_flat):
            i = np.searchsorted(
                self.grid, value, side="right"
            ) - 1

            i = min(i, len(self.grid) - 2)

            x_left = self.grid[i]
            h = self.grid[i + 1] - x_left
            tau = (value - x_left) / h

            a0, a1, a2, a3 = self.coefficients[i]

            result[k] = (
                a0 + a1*tau + a2*tau**2 + a3*tau**3
            )

        return result[0] if scalar_input else result

    def derivative(self, x):
        """Evaluate the derivative of the Hermite approximation."""

        x = np.asarray(x, dtype=float)
        scalar_input = x.ndim == 0
        x_flat = np.atleast_1d(x)

        if np.any(x_flat < self.grid[0]) or np.any(x_flat > self.grid[-1]):
            raise ValueError("Evaluation outside the grid.")

        result = np.empty_like(x_flat)

        for k, value in enumerate(x_flat):
            i = np.searchsorted(
                self.grid, value, side="right"
            ) - 1

            i = min(i, len(self.grid) - 2)

            x_left = self.grid[i]
            h = self.grid[i + 1] - x_left
            tau = (value - x_left) / h

            _, a1, a2, a3 = self.coefficients[i]

            result[k] = (
                a1 + 2.0*a2*tau + 3.0*a3*tau**2
            ) / h

        return result[0] if scalar_input else result

    def plot_coefficients(self):
        import matplotlib.pyplot as plt

        interval_centers = 0.5 * (
            self.grid[:-1] + self.grid[1:]
        )

        fig, axes = plt.subplots(2, 2, figsize=(10, 6))

        for j, ax in enumerate(axes.flat):
            ax.plot(
                interval_centers,
                self.coefficients[:, j],
                "o-"
            )
            ax.set_title(f"$a_{j}$")
            ax.set_xlabel("Interval center")
            ax.grid(True)

        fig.suptitle("Local Hermite polynomial coefficients")
        fig.tight_layout()
        plt.show()


def animate_coefficients(
    approx,
    interval=0,
    frames_per_transition=40
):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    coefficients = approx.coefficients
    n_intervals = len(coefficients)

    if interval < 0 or interval >= n_intervals - 1:
        raise ValueError(
            "interval must identify an interval with a successor."
        )

    a_start = coefficients[interval]
    a_end = coefficients[interval + 1]

    tau = np.linspace(0, 1, 200)

    def polynomial(a):
        return (
            a[0] + a[1]*tau
            + a[2]*tau**2 + a[3]*tau**3
        )

    fig, (ax_poly, ax_coeff) = plt.subplots(
        2, 1, figsize=(9, 7)
    )

    line_poly, = ax_poly.plot([], [], linewidth=2)
    ax_poly.set_xlim(0, 1)

    y_values = np.concatenate([
        polynomial(a_start),
        polynomial(a_end)
    ])

    margin = 0.1 * max(1.0, np.ptp(y_values))
    ax_poly.set_ylim(
        np.min(y_values) - margin,
        np.max(y_values) + margin
    )

    ax_poly.set_xlabel("Local coordinate $\\tau$")
    ax_poly.set_ylabel("Polynomial value")
    ax_poly.set_title("Changing cubic Hermite polynomial")
    ax_poly.grid(True)

    names = [r"$a_0$", r"$a_1$", r"$a_2$", r"$a_3$"]
    x_positions = np.arange(4)

    bars = ax_coeff.bar(
        x_positions, a_start, width=0.6
    )

    coeff_min = min(np.min(coefficients), 0.0)
    coeff_max = max(np.max(coefficients), 0.0)
    coeff_margin = 0.1 * max(1.0, coeff_max - coeff_min)

    ax_coeff.set_ylim(
        coeff_min - coeff_margin,
        coeff_max + coeff_margin
    )

    ax_coeff.set_xticks(x_positions, names)
    ax_coeff.set_ylabel("Coefficient value")
    ax_coeff.set_title("Coefficient interpolation")
    ax_coeff.grid(True, axis="y")

    title = fig.suptitle("")

    def update(frame):
        s = frame / (frames_per_transition - 1)

        # Smooth interpolation parameter
        smooth_s = 3*s**2 - 2*s**3

        a = (
            (1 - smooth_s)*a_start
            + smooth_s*a_end
        )

        line_poly.set_data(tau, polynomial(a))

        for j, bar in enumerate(bars):
            bar.set_height(a[j])

        title.set_text(
            f"Transition from interval {interval} "
            f"to interval {interval + 1}"
        )

        return [line_poly, *bars, title]

    animation = FuncAnimation(
        fig,
        update,
        frames=frames_per_transition,
        interval=40,
        blit=False,
        repeat=True
    )

    update(0)  # Initialize the figure with the first animation frame

    plt.tight_layout()
    plt.show()

    return animation
