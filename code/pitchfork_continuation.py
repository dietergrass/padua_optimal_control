
import numpy as np
import matplotlib.pyplot as plt
import os

from continuation import pseudo_arclength
from pitchfork_initialization import initialize_pitchfork_branch


# ============================================================
# Model parameter
# ============================================================

alpha = 1.0


# ============================================================
# Equilibrium equation
# ============================================================

def F(x, mu):
    return x * (mu - x**2 - alpha*x)


def DF(x, mu):
    Fx = mu - 3.0*x**2 - 2.0*alpha*x
    Fmu = x
    return Fx, Fmu


# ============================================================
# Trivial solution branch
# ============================================================

def x0(mu):
    return 0.0


def dx0_dmu(mu):
    return 0.0


# ============================================================
# Pitchfork data
# ============================================================

mu0 = 0.0

# Local expansion:
#
# H(y, mu) = y*mu - alpha*y^2 - y^3
#
# a = H_y_mu = 1
# b = H_yyy/6 = -1
# c = H_yy/2 = -alpha

a = 1.0
b = -1.0
c = -alpha


# ============================================================
# Main calculation
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # 1. Initialize both nontrivial branches
    # --------------------------------------------------------

    eps = 0.1

    initial_points = []
    initial_tangents = []

    print("\nBRANCH INITIALIZATION")
    print("-" * 45)

    for branch_id in (-1, 1):

        z0, tangent0 = initialize_pitchfork_branch(
            F,
            DF,
            x0,
            dx0_dmu,
            mu0,
            a,
            b,
            c=c,
            eps=eps,
            branch=branch_id,
        )

        initial_points.append(z0)
        initial_tangents.append(tangent0)

        print(f"\nBranch {branch_id:+d}")
        print("Initial point:  ", z0)
        print("Initial tangent:", tangent0)

    # --------------------------------------------------------
    # 2. Continue both nontrivial branches
    # --------------------------------------------------------

    computed_branches = []

    for z0, tangent0 in zip(initial_points, initial_tangents):

        branch = pseudo_arclength(
            F,
            DF,
            z0,
            tangent0=tangent0,
            ds=0.03,
            n_steps=100,
        )

        computed_branches.append(branch)

    # --------------------------------------------------------
    # 3. Analytical solution for comparison
    # --------------------------------------------------------

    # Nontrivial branch:
    #
    # mu = x^2 + alpha*x

    x_exact = np.linspace(-1.5, 1.0, 400)
    mu_exact = x_exact**2 + alpha*x_exact

    # Trivial branch
    mu_trivial = np.linspace(-0.5, 1.5, 300)
    x_trivial = np.zeros_like(mu_trivial)

    # --------------------------------------------------------
    # 4. Plot solution branches
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    # Trivial branch
    plt.plot(
        mu_trivial,
        x_trivial,
        "k--",
        label="Trivial branch",
    )

    # Analytical nontrivial branch
    plt.plot(
        mu_exact,
        x_exact,
        "b:",
        linewidth=2,
        label="Analytical nontrivial branch",
    )

    # Computed branches
    for i, branch in enumerate(computed_branches):

        label = "Computed branches" if i == 0 else None

        plt.plot(
            branch[:, 1],
            branch[:, 0],
            "o-",
            markersize=2,
            label=label,
        )

    # Bifurcation point
    plt.plot(
        mu0,
        x0(mu0),
        "ro",
        markersize=7,
        label="Bifurcation point",
    )

    plt.xlabel(r"Parameter $\mu$")
    plt.ylabel(r"State $x$")
    plt.title(
        rf"Continuation from a Non-symmetric Pitchfork ($\alpha={alpha}$)"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------
# 4. Plot and save solution branches
# --------------------------------------------------------

fig_dir = "fig"
os.makedirs(fig_dir, exist_ok=True)

plt.figure(figsize=(8, 6))

plt.plot(
    mu_trivial,
    x_trivial,
    "k--",
    label="Trivial branch",
)

plt.plot(
    mu_exact,
    x_exact,
    "b:",
    linewidth=2,
    label="Analytical nontrivial branch",
)

for i, branch in enumerate(computed_branches):

    label = "Computed branches" if i == 0 else None

    plt.plot(
        branch[:, 1],
        branch[:, 0],
        "o-",
        markersize=2,
        label=label,
    )

plt.plot(
    mu0,
    x0(mu0),
    "ro",
    markersize=7,
    label="Bifurcation point",
)

plt.xlabel(r"Parameter $\mu$")
plt.ylabel(r"State $x$")
plt.title(
    rf"Continuation from a Non-symmetric Pitchfork ($\alpha={alpha}$)"
)

plt.grid(True)
plt.legend()
plt.tight_layout()

# Save figure
filename = os.path.join(fig_dir, "pitchfork_continuation.png")
plt.savefig(filename, dpi=300, bbox_inches="tight")

print(f"Figure saved to: {filename}")

plt.show()