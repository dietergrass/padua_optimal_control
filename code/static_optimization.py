import numpy as np


# ============================================================
# Parameters
# ============================================================

X_MIN = -1.0

INTERIOR = 0
ACTIVE_BOUNDARY = 1


# ============================================================
# Auxiliary functions
# ============================================================

def cubic_term(x):
    return (x - 0.5) * (x + 1.0) * x


def cubic_term_derivative(x):
    return 3.0 * x**2 + x - 0.5


def parameter_term(mu):
    return (mu - 1.25) * (mu + 1.5)


def parameter_term_derivative(mu):
    return 2.0 * mu + 0.25


def check_identifier(identifier):

    if identifier not in (INTERIOR, ACTIVE_BOUNDARY):
        raise ValueError(
            f"Unknown branch identifier: {identifier}"
        )


# ============================================================
# Objective function
# ============================================================

def objective(x, mu):

    return (
        -0.25 * x**4
        - (1.0 / 6.0) * x**3
        + 0.25 * x**2
        + parameter_term(mu) * x
        - 1.0
    )


# ============================================================
# Lagrange multiplier
# ============================================================

def lagrange_multiplier(x, mu):

    return cubic_term(x) - parameter_term(mu)


# ============================================================
# Equation defining the solution branches
# ============================================================

def F(z, identifier):

    check_identifier(identifier)

    x, mu = z

    if identifier == INTERIOR:
        # Interior first-order condition
        return -cubic_term(x) + parameter_term(mu)

    # Active lower-bound constraint
    return X_MIN - x


# ============================================================
# Analytical gradient
# ============================================================

def DF(z, identifier):

    check_identifier(identifier)

    x, mu = z

    if identifier == INTERIOR:
        return np.array([
            -cubic_term_derivative(x),
            parameter_term_derivative(mu),
        ])

    # Gradient of the active-boundary equation
    return np.array([-1.0, 0.0])


# ============================================================
# Admissibility conditions
# ============================================================

def admissibility(z, identifier):

    check_identifier(identifier)

    x, mu = z

    if identifier == INTERIOR:
        # Interior solution: x >= X_MIN
        return x - X_MIN

    # Active boundary: lambda >= 0
    return lagrange_multiplier(x, mu)