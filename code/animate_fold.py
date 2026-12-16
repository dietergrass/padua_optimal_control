
import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation


# ============================================================
# 1. Parameters
# ============================================================

T_MAX = 1.5
N_POINTS = 300

N_HOLD = 30
N_ROTATION = 100

INTERVAL = 30
FPS = 30

OUTPUT_FIG_DIRECTORY = "fig"
OUTPUT_ANIMATION_DIRECTORY = "animation"

INITIAL_FRAME_FILENAME = "animate_fold_lift_initial.png"
ANIMATION_FILENAME = "animate_fold_lift.gif"


# ============================================================
# 2. Construct the solution curve
# ============================================================

t = np.linspace(-T_MAX, T_MAX, N_POINTS)

x = t
mu = t**2

# Exact arclength measured from the fold.
# Arclength measured from the left endpoint.
s = (
    0.5 * t * np.sqrt(1.0 + 4.0 * t**2)
    + 0.25 * np.arcsinh(2.0 * t)
)

s -= s[0]


# ============================================================
# 3. Create the figure
# ============================================================

fig = plt.figure(figsize=(9, 7))

ax = fig.add_subplot(111, projection="3d")

fig.suptitle(
    "Arclength parametrization",
    fontsize=14,
)

ax.set_xlabel(r"Arclength $s$")
ax.set_ylabel(r"Parameter $\mu$")
ax.set_zlabel(r"State $x$")

ax.set_xlim(s[0], s[-1])
ax.set_ylim(0, T_MAX**2 + 0.2)
ax.set_zlim(-T_MAX - 0.2, T_MAX + 0.2)

ax.set_box_aspect((1.5, 1, 1))

ax.grid(alpha=0.3)


# ============================================================
# 4. Plot the complete lifted curve
# ============================================================

ax.plot(
    s,
    mu,
    x,
    color="tab:blue",
    linewidth=2.5,
    label="Solution branch",
)

# Mark the fold.
s_fold = (
    0.5 * T_MAX * np.sqrt(1.0 + 4.0 * T_MAX**2)
    + 0.25 * np.arcsinh(2.0 * T_MAX)
)
ax.plot(
    [s_fold], [0.0], [0.0],
    "o",
    color="red",
    markersize=8,
    label="Fold",
)


# ============================================================
# 5. Initial viewing angle
# ============================================================

# Look along the s-axis.
# The lifted curve therefore appears projected into
# the (x, mu)-plane.

INITIAL_ELEV = 0
INITIAL_AZIM = 0

ax.set_proj_type("ortho")

ax.view_init(
    elev=INITIAL_ELEV,
    azim=INITIAL_AZIM,
)

ax.set_title(
    r"Projection into $(\mu,x)$-space",
    pad=15,
)


# ============================================================
# 6. Animation update
# ============================================================

def update(frame):

    if frame < N_HOLD:
        progress = 0.0
    else:
        progress = (
            (frame - N_HOLD) / (N_ROTATION - 1)
        )
        progress = min(progress, 1.0)

    ax.view_init(
        elev=25 * progress,
        azim=75 * progress,
    )

    if progress < 0.05:
        ax.set_title(
            r"Projection into $(\mu,x)$-space",
            pad=15,
        )
    else:
        ax.set_title(
            r"Lifted curve in $(s,\mu,x)$-space",
            pad=15,
        )

    return []

# ============================================================
# 7. Create animation
# ============================================================

n_frames = N_HOLD + N_ROTATION

animation = FuncAnimation(
    fig,
    update,
    frames=n_frames,
    interval=INTERVAL,
    blit=False,
    repeat=False,
    cache_frame_data=False,
)

fig.tight_layout()


# ============================================================
# 8. Save initial frame
# ============================================================

os.makedirs(OUTPUT_FIG_DIRECTORY, exist_ok=True)

initial_frame_path = os.path.join(
    OUTPUT_FIG_DIRECTORY,
    INITIAL_FRAME_FILENAME,
)

# Explicitly restore the initial projection.
update(0)

# Hide all titles and axis labels.
artists = [
    fig._suptitle,
    ax.title,
    ax.xaxis.label,
]

artists = [artist for artist in artists if artist is not None]

for artist in artists:
    artist.set_visible(False)

ax.xaxis.set_visible(False)

fig.savefig(
    initial_frame_path,
    dpi=300,
    bbox_inches="tight",
)

print(f"Initial frame saved to: {initial_frame_path}")


# ============================================================
# 9. Save animation
# ============================================================

os.makedirs(OUTPUT_ANIMATION_DIRECTORY, exist_ok=True)

output_path = os.path.join(
    OUTPUT_ANIMATION_DIRECTORY,
    ANIMATION_FILENAME,
)

animation.save(
    output_path,
    writer="pillow",
    fps=FPS,
)

print(f"Animation saved to: {output_path}")


# ============================================================
# 10. Display animation
# ============================================================

plt.show()
