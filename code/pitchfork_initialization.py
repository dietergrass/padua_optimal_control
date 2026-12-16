
import numpy as np


# ============================================================
# Pitchfork branch initialization
# ============================================================

def pitchfork_tangent_1d(
    x0_mu,
    dx0_dmu,
    H_yy,
    H_ymu,
    tol=1e-12,
):
    """
    Algebraic tangent of the non-trivial branch at a
    one-dimensional pitchfork-type bifurcation.

    Coordinates:
        y = x - x0(mu)

    Returns a unit tangent in the original (x, mu) coordinates.
    """

    if abs(H_ymu) < tol:
        raise ValueError("H_y_mu must be nonzero")

    dmu_dy = -H_yy / (2.0 * H_ymu)
    dx_dy = 1.0 + dx0_dmu * dmu_dy

    tangent = np.array([dx_dy, dmu_dy], dtype=float)

    return tangent / np.linalg.norm(tangent)


def initialize_pitchfork_branch(
    F,
    DF,
    x0,
    dx0_dmu,
    mu0,
    a,
    b,
    c=0.0,
    eps=1e-3,
    branch=1,
    tol=1e-12,
    singular_tol=1e-14,
    max_iter=20,
):
    """
    Initialize one non-trivial branch at a pitchfork-type
    bifurcation, without requiring reflection symmetry.

    Local expansion:
        H(y, mu) = a*y*(mu-mu0) + c*y**2 + b*y**3 + ...

    Parameters
    ----------
    F : callable
        Equilibrium equation F(x, mu).
    DF : callable
        First derivatives (Fx, Fmu) = DF(x, mu).
    x0 : callable
        Reference solution branch x0(mu).
    dx0_dmu : callable
        Derivative of the reference branch.
    mu0 : float
        Bifurcation parameter.
    a : float
        H_y_mu(0, mu0).
    b : float
        H_yyy(0, mu0) / 6.
    c : float
        H_yy(0, mu0) / 2.
    eps : float
        Arclength displacement along the algebraic tangent.
    branch : int
        Selects the positive (+1) or negative (-1) direction.

    Returns
    -------
    z : ndarray
        Corrected initial point [x, mu].
    tangent : ndarray
        Unit tangent oriented away from the bifurcation.
    """

    if branch not in (-1, 1):
        raise ValueError("branch must be +1 or -1")

    if eps <= 0:
        raise ValueError("eps must be positive")

    if not all(np.isfinite(v) for v in (a, b, c)):
        raise ValueError("Local coefficients must be finite")

    if abs(a) < singular_tol:
        raise ValueError("a must be nonzero")

    if abs(c) < singular_tol and abs(b) < singular_tol:
        raise ValueError("At least one of b or c must be nonzero")

    # --------------------------------------------------------
    # 1. Algebraic tangent at the bifurcation
    # --------------------------------------------------------

    tangent0 = pitchfork_tangent_1d(
        x0_mu=x0(mu0),
        dx0_dmu=dx0_dmu(mu0),
        H_yy=2.0 * c,
        H_ymu=a,
        tol=singular_tol,
    )

    # --------------------------------------------------------
    # 2. Predictor along the algebraic tangent
    # --------------------------------------------------------

    z_bif = np.array([x0(mu0), mu0], dtype=float)

    z_pred = z_bif + branch * eps * tangent0

    # Transform the predictor into shifted coordinates.
    y = z_pred[0] - x0(z_pred[1])
    mu = z_pred[1]

    # --------------------------------------------------------
    # 3. Newton correction at fixed y
    # --------------------------------------------------------

    for _ in range(max_iter):

        x = x0(mu) + y
        residual = F(x, mu)

        if abs(residual) < tol:
            break

        Fx, Fmu = DF(x, mu)

        # Derivative of H(y, mu) with respect to mu.
        Hmu = Fx * dx0_dmu(mu) + Fmu

        if not np.isfinite(Hmu) or abs(Hmu) < singular_tol:
            raise RuntimeError("Singular parameter correction")

        mu -= residual / Hmu

    else:
        raise RuntimeError("Pitchfork initialization did not converge")

    x = x0(mu) + y
    z = np.array([x, mu], dtype=float)

    # --------------------------------------------------------
    # 4. Tangent at corrected point
    # --------------------------------------------------------

    Fx, Fmu = DF(x, mu)

    tangent = np.array([Fmu, -Fx], dtype=float)
    norm = np.linalg.norm(tangent)

    if not np.isfinite(norm) or norm < singular_tol:
        raise RuntimeError("Cannot determine tangent")

    tangent /= norm

    # Orient tangent away from the bifurcation.
    predicted_direction = branch * tangent0

    if np.dot(tangent, predicted_direction) < 0:
        tangent = -tangent

    return z, tangent


# ============================================================
# Example: non-symmetric pitchfork
# ============================================================

def F(x, mu, alpha):
    return x * (mu - x**2 - alpha*x)


def DF(x, mu, alpha):
    Fx = mu - 3.0*x**2 - 2.0*alpha*x
    Fmu = x
    return Fx, Fmu


def x0(mu):
    return 0.0


def dx0_dmu(mu):
    return 0.0


if __name__ == "__main__":

    mu0 = 0.0
    alpha = 1.0

    # Local expansion:
    #
    # H(y, mu) = y*mu - alpha*y**2 - y**3
    #
    # a = 1, c = -alpha, b = -1

    for branch in (-1, 1):

        z, tangent = initialize_pitchfork_branch(
            F=lambda x, mu: F(x, mu, alpha),
            DF=lambda x, mu: DF(x, mu, alpha),
            x0=x0,
            dx0_dmu=dx0_dmu,
            mu0=mu0,
            a=1.0,
            b=-1.0,
            c=-alpha,
            eps=0.1,
            branch=branch,
        )

        print(f"Branch {branch:+d}")
        print("  Initial point:", z)
        print("  Tangent:      ", tangent)
