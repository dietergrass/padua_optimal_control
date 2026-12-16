# nonlinear_solvers.py

import math

# ============================================================
# Fixed-point iteration
# ============================================================

def fixed_point(x0, g, tol=1e-10, max_iter=1000, verbose=False):
    x = x0

    if verbose:
        print(f"{'k':>4} {'x_k':>16} {'|x_(k+1)-x_k|':>20}")
        print("-" * 44)

    for k in range(max_iter):
        x_new = g(x)
        error = abs(x_new - x)

        if verbose:
            print(f"{k+1:4d} {x_new:16.10f} {error:20.3e}")

        if error < tol:
            return x_new, k + 1

        x = x_new

    raise RuntimeError("Fixed-point iteration did not converge.")
    
# ============================================================
# Newton's method
# ============================================================


def newton(x0, f, df, tol=1e-10, max_iter=100, verbose=False):
    x = x0

    if verbose:
        print(f"{'k':>4} {'x_k':>16} {'|f(x_k)|':>16}")
        print("-" * 40)

    for k in range(max_iter):
        fx = f(x)
        error = abs(fx)

        if verbose:
            print(f"{k:4d} {x:16.10f} {error:16.3e}")

        if error < tol:
            return x, k

        dfx = df(x)

        if abs(dfx) < 1e-14:
            raise RuntimeError("Derivative is too small.")

        x = x - fx / dfx

    raise RuntimeError("Newton's method did not converge.")
    

    
# ============================================================
# Example: Solve cos(x) - x = 0
# ============================================================

if __name__ == "__main__":

    f  = lambda x: x - math.cos(x)
    df = lambda x: math.sin(x) + 1

    # Fixed-point formulation: x = cos(x)
    g = lambda x: math.cos(x)

    x_fp, iter_fp = fixed_point(0.5, g, verbose = True)
    x_newton, iter_newton = newton(
        0.5,
        f,
        df,
        verbose=True,
    )


    print("Fixed point:", x_fp, "Iterations:", iter_fp)
    print("Newton:", x_newton, "Iterations:", iter_newton)