
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter


def animate_local_vs_global_maximum(
    filename="local_vs_global_maximum.gif",
    n_frames=75,
    hold_frames=25,
    interval=40,
    save=True,
):
    """
    Animate the transition from a local view around x=0
    to a global view revealing a much higher maximum at x=5.
    """

    # --------------------------------------------------------
    # Objective function
    # --------------------------------------------------------

    def bump(z):
        """Smooth compact-support bump with maximum 1 at z=0."""
        result = np.zeros_like(z, dtype=float)
        mask = np.abs(z) < 1.0
        result[mask] = np.exp(
            1.0 - 1.0 / (1.0 - z[mask]**2)
        )
        return result

    def f(x):
        local_peak = 2.0 * bump(x / 1.5)
        global_peak = 100.0 * bump(x - 5.0)
        return local_peak + global_peak

    # --------------------------------------------------------
    # Plot setup
    # --------------------------------------------------------

    x = np.linspace(-2.0, 7.0, 1500)
    y = f(x)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    line, = ax.plot(x, y, linewidth=2.5)

    local_marker, = ax.plot(
        [0], [2], "o", color="tab:orange",
        markersize=8, zorder=5
    )

    global_marker, = ax.plot(
        [5], [100], "o", color="tab:red",
        markersize=8, zorder=5
    )

    local_text = ax.annotate(
        "Local maximum",
        xy=(0, 2),
        xytext=(0.35, 2.25),
        fontsize=11,
        arrowprops=dict(arrowstyle="->"),
    )

    global_text = ax.annotate(
        "Global maximum",
        xy=(5, 100),
        xytext=(3.7, 105),
        fontsize=11,
        arrowprops=dict(arrowstyle="->"),
        color="tab:red",
        alpha=0.0,
    )

    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel("$g(x)$", fontsize=12)
    ax.set_title("Local versus global maximum", fontsize=14)

    ax.grid(True, alpha=0.3)

    # --------------------------------------------------------
    # Initial view: neighborhood of the local maximum
    # --------------------------------------------------------

    initial_xlim = (-2.0, 2.0)
    initial_ylim = (-0.3, 2.5)

    final_xlim = (-2.0, 7.0)
    final_ylim = (-5.0, 110.0)

    ax.set_xlim(initial_xlim)
    ax.set_ylim(initial_ylim)

    # --------------------------------------------------------
    # Animation
    # --------------------------------------------------------

    total_frames = hold_frames + n_frames

    def update(frame):

        if frame < hold_frames:
            progress = 0.0
        else:
            progress = (
                frame - hold_frames
            ) / max(n_frames - 1, 1)

        # Smooth transition
        s = progress**2 * (3.0 - 2.0 * progress)

        # Gradually expand the viewing window
        xmin = (
            initial_xlim[0] * (1 - s)
            + final_xlim[0] * s
        )
        xmax = (
            initial_xlim[1] * (1 - s)
            + final_xlim[1] * s
        )

        ymin = (
            initial_ylim[0] * (1 - s)
            + final_ylim[0] * s
        )
        ymax = (
            initial_ylim[1] * (1 - s)
            + final_ylim[1] * s
        )

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        # Reveal the global maximum annotation
        global_text.set_alpha(s)

        return (
            line,
            local_marker,
            global_marker,
            local_text,
            global_text,
        )

    anim = FuncAnimation(
        fig,
        update,
        frames=total_frames,
        interval=interval,
        blit=False,
        repeat=False,
    )

    fig.tight_layout()

    if save:
        import os

        os.makedirs("animation", exist_ok=True)
        os.makedirs("fig", exist_ok=True)

        # Extract filename without extension
        basename = os.path.splitext(
            os.path.basename(filename)
        )[0]

        # Save animation
        animation_path = os.path.join(
            "animation", basename + ".gif"
        )

        anim.save(
            animation_path,
            writer=PillowWriter(fps=1000 // interval),
        )

        # Save initial frame
        initial_path = os.path.join(
            "fig", basename + "_initial.png"
        )

        update(0)

        fig.savefig(
            initial_path,
            dpi=200,
            bbox_inches="tight",
        )

        print(f"Animation saved to: {animation_path}")
        print(f"Initial frame saved to: {initial_path}")

    return anim, fig


if __name__ == "__main__":
    anim, fig = animate_local_vs_global_maximum()
    plt.show()
