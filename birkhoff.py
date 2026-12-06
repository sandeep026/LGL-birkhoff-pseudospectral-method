import time

import numpy as np


def lgl_nodes_and_weights(n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute N+1 Legendre-Gauss-Lobatto (LGL) nodes and quadrature weights on [-1, 1].
    """
    if n < 1:
        raise ValueError("n must be >= 1.")
    if n == 1:
        return np.array([-1.0, 1.0]), np.array([1.0, 1.0])

    # Interior nodes are roots of P'_n(tau), eigenvalues of symmetric tridiagonal Jacobi matrix
    m = n - 1
    k = np.arange(1, m + 1, dtype=float)
    beta = np.sqrt(k * (k + 2.0) / ((2.0 * k + 1.0) * (2.0 * k + 3.0)))
    J = np.diag(beta, 1) + np.diag(beta, -1)
    interior = np.sort(np.linalg.eigvalsh(J))

    tau = np.concatenate(([-1.0], interior, [1.0]))

    # LGL quadrature weights: w_i = 2 / (n * (n + 1) * [P_n(tau_i)]^2)
    coeffs_n = np.zeros(n + 1)
    coeffs_n[-1] = 1.0
    pn_vals = np.polynomial.legendre.legval(tau, coeffs_n)
    weights = 2.0 / (n * (n + 1) * pn_vals**2)

    return tau, weights


def legendre_antiderivative_from_minus1(x: np.ndarray, max_deg: int) -> np.ndarray:
    """
    Evaluate Psi_m(x) = int_{-1}^{x} P_m(s) ds for m = 0, ..., max_deg.
    Uses Psi_0(x) = x + 1 and Psi_m(x) = (P_{m+1}(x) - P_{m-1}(x)) / (2m + 1) for m >= 1.
    """
    psi = np.zeros((len(x), max_deg + 1), dtype=float)
    psi[:, 0] = x + 1.0
    if max_deg == 0:
        return psi

    # Evaluate all Legendre polynomials P_0 ... P_{max_deg + 1} at once via legvander
    P = np.polynomial.legendre.legvander(x, max_deg + 1)
    for m in range(1, max_deg + 1):
        psi[:, m] = (P[:, m + 1] - P[:, m - 1]) / (2.0 * m + 1.0)
    return psi


def birkhoff_matrix_modal_vandermonde(tau: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Method 1: Modal Legendre Vandermonde approach:
        I_B = Psi_tilde @ V_tilde^{-1}
    Returns (I_B, cond(V_tilde)).
    """
    n = len(tau) - 1
    z = tau[1:]  # N nodes: tau_1, ..., tau_N

    V_tilde = np.polynomial.legendre.legvander(z, n - 1)  # (N, N)
    psi_tilde = legendre_antiderivative_from_minus1(z, n - 1)  # (N, N)

    cond_V = np.linalg.cond(V_tilde)
    I_B = np.linalg.solve(V_tilde.T, psi_tilde.T).T
    return I_B, cond_V


def barycentric_weights_logscaled(z: np.ndarray) -> np.ndarray:
    """
    Compute overflow/underflow-safe barycentric weights for distinct sorted nodes z.
    """
    n = len(z)
    diff = z[:, None] - z[None, :]
    np.fill_diagonal(diff, 1.0)
    log_abs = -np.sum(np.log(np.abs(diff)), axis=1)
    log_abs -= np.max(log_abs)  # normalize max magnitude to 1
    signs = np.where((n - 1 - np.arange(n)) % 2 == 0, 1.0, -1.0)
    return signs * np.exp(log_abs)


def barycentric_basis_eval(
    s: np.ndarray, z: np.ndarray, w_bary: np.ndarray
) -> np.ndarray:
    """
    Evaluate all N Lagrange basis polynomials on z at points s using the second barycentric formula.
    """
    diff = s[:, None] - z[None, :]
    exact_mask = np.isclose(diff, 0.0, atol=1e-15, rtol=0.0)

    safe_diff = np.where(exact_mask, 1.0, diff)
    terms = w_bary[None, :] / safe_diff
    basis = terms / np.sum(terms, axis=1, keepdims=True)

    if np.any(exact_mask):
        hit_rows, hit_cols = np.where(exact_mask)
        basis[hit_rows, :] = 0.0
        basis[hit_rows, hit_cols] = 1.0

    return basis


def birkhoff_matrix_barycentric_gl(
    tau: np.ndarray, panel_quad_order: int = 20, chunk_size: int = 128
) -> np.ndarray:
    """
    Method 2: Stable N x N Birkhoff integration matrix on LGL nodes.
    Uses log-scaled barycentric interpolation on tau[1:] and panel-by-panel
    Gauss-Legendre quadrature across [tau_{m-1}, tau_m], followed by cumulative sum.
    Chunked over panels to keep peak memory low even at N = 1000+.
    """
    n = len(tau) - 1
    z = tau[1:]  # N nodes: tau_1, ..., tau_N
    w_bary = barycentric_weights_logscaled(z)
    gl_xi, gl_wi = np.polynomial.legendre.leggauss(panel_quad_order)

    a = tau[:-1]
    b = tau[1:]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)

    panel_increments = np.empty((n, n), dtype=float)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m_chunk = end - start

        # Quadrature points for panels [start : end]
        s_chunk = (
            mid[start:end, None] + half[start:end, None] * gl_xi[None, :]
        ).ravel()
        basis_chunk = barycentric_basis_eval(s_chunk, z, w_bary).reshape(
            m_chunk, panel_quad_order, n
        )
        panel_increments[start:end, :] = half[start:end, None] * np.einsum(
            "q,mqj->mj", gl_wi, basis_chunk
        )

    return np.cumsum(panel_increments, axis=0)


def run_comparison():
    n_values = [5, 10, 20, 40, 60, 100, 250, 500, 1000, 2000, 4000, 8000]

    header = (
        f"{'N':>5} | {'cond(V_tilde)':>13} | {'||I_mod - I_stab||_F':>20} | "
        f"{'RowSum Err (Mod)':>16} | {'RowSum Err (Stab)':>17} | "
        f"{'Func Err (Mod)':>14} | {'Func Err (Stab)':>15} | {'t_stab(s)':>9}"
    )
    print(header)
    print("-" * len(header))

    for n in n_values:
        tau, _ = lgl_nodes_and_weights(n)
        expected_row_sum = tau[1:] + 1.0  # Exact integral of 1 from -1 to tau_k

        # Smooth test function: x(tau) = exp(sin(2*tau)), dx/dtau = 2*cos(2*tau)*exp(sin(2*tau))
        x_exact = np.exp(np.sin(2.0 * tau))
        dx_exact = 2.0 * np.cos(2.0 * tau) * x_exact

        # Method 1: Modal Vandermonde
        I_mod, cond_V = birkhoff_matrix_modal_vandermonde(tau)
        row_err_mod = np.max(np.abs(np.sum(I_mod, axis=1) - expected_row_sum))
        x_rec_mod = x_exact[0] + I_mod @ dx_exact[1:]
        func_err_mod = np.max(np.abs(x_rec_mod - x_exact[1:]))

        # Method 2: Stable Barycentric + Panel Gauss-Legendre
        t0 = time.perf_counter()
        I_stab = birkhoff_matrix_barycentric_gl(tau, panel_quad_order=20)
        t_stab = time.perf_counter() - t0

        row_err_stab = np.max(np.abs(np.sum(I_stab, axis=1) - expected_row_sum))
        x_rec_stab = x_exact[0] + I_stab @ dx_exact[1:]
        func_err_stab = np.max(np.abs(x_rec_stab - x_exact[1:]))

        # Frobenius norm of difference between the two matrices
        frob_diff = np.linalg.norm(I_mod - I_stab, ord="fro")

        print(
            f"{n:5d} | {cond_V:13.3e} | {frob_diff:20.3e} | "
            f"{row_err_mod:16.3e} | {row_err_stab:17.3e} | "
            f"{func_err_mod:14.3e} | {func_err_stab:15.3e} | {t_stab:9.3f}"
        )


if __name__ == "__main__":
    run_comparison()
