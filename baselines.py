import numpy as np


def random_baseline(env, num_samples=200):
    """Random RIS phase + ZF beamforming baseline."""
    rewards = []
    for _ in range(num_samples):
        theta = np.exp(1j * np.random.uniform(0, 2 * np.pi, env.N))
        w = np.ones((env.M, env.K)) / np.sqrt(env.M)
        rate = env.evaluate_sumrate(theta, w)
        rewards.append(rate)
    return np.mean(rewards), np.std(rewards)


def alternating_optimization(env, max_iter=10):
    """Simple alternating optimization between RIS and BS beamformer."""
    rewards = []
    for _ in range(max_iter):
        env.randomize_channels()
        r = env.alternating_optimize()
        rewards.append(r)
    return np.mean(rewards), np.std(rewards)


# add at top of baselines.py
import numpy as np
from functools import partial
try:
    from scipy.optimize import minimize
except Exception:
    raise ImportError("Install scipy: pip install scipy")

def manifold_solver(env, maxiter=200, verbose=False):
    """
    Robust manifold-like optimizer using scipy on the angle parametrization.
    Optimizes theta (real angles) s.t. RIS diagonal = exp(1j*theta).
    Uses AO to initialize theta if available.
    Returns final sum-rate (float).
    """

    # 1) Warm start: try alternating optimization to get a decent theta
    try:
        # alternating_optimize returns a rate (and internally may produce theta via internal logic)
        # but our env.alternating_optimize returns only rate; we can produce a simple AO initialization:
        # Use AO single iteration to get initial effective theta:
        theta0 = np.exp(1j * np.random.uniform(0, 2*np.pi, env.N))
        # run a light AO to get better theta
        theta_ao = theta0.copy()
        q_levels = 8
        grid = np.linspace(0, 2*np.pi, q_levels, endpoint=False)
        for _ in range(2):  # 2 quick AO iterations
            # compute ZF for current theta_ao
            Phi = np.diag(theta_ao)
            H_eff = np.zeros((env.K, env.M), dtype=complex)
            for k in range(env.K):
                H_eff[k, :] = (env.H2[:, k].conj().T @ Phi @ env.H1).reshape(env.M,)
            try:
                W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T)
            except Exception:
                W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T + 1e-6 * np.eye(env.K))
            # refine each element by small search on grid
            for n in range(env.N):
                best_ph = theta_ao[n]
                best_r = -1e9
                for ph in grid:
                    cand = theta_ao.copy()
                    cand[n] = np.exp(1j * ph)
                    # recompute H_eff for candidate
                    Phi_c = np.diag(cand)
                    H_eff_c = np.zeros((env.K, env.M), dtype=complex)
                    for k in range(env.K):
                        H_eff_c[k, :] = (env.H2[:, k].conj().T @ Phi_c @ env.H1).reshape(env.M,)
                    try:
                        W_c = H_eff_c.conj().T @ np.linalg.pinv(H_eff_c @ H_eff_c.conj().T)
                    except Exception:
                        W_c = H_eff_c.conj().T @ np.linalg.pinv(H_eff_c @ H_eff_c.conj().T + 1e-6 * np.eye(env.K))
                    # normalize columns
                    for col in range(W_c.shape[1]):
                        nc = np.linalg.norm(W_c[:, col])
                        if nc > 0:
                            W_c[:, col] = W_c[:, col] / nc
                    r = env.evaluate_sumrate(cand, W_c)
                    if r > best_r:
                        best_r = r
                        best_ph = cand[n]
                theta_ao[n] = best_ph
        # convert complex diag to angles
        theta_init = np.angle(theta_ao)
    except Exception:
        # fallback: random initial angles
        theta_init = np.random.uniform(0, 2*np.pi, env.N)

    # objective: negative sum-rate (we minimize)
    def obj(angles):
        # map to complex diag
        theta_complex = np.exp(1j * angles)
        # simple equal-power normalized beamformer as initial guess for evaluation,
        # but we can recompute ZF per angles to be stronger (slower).
        # Here we compute ZF for accuracy in objective:
        Phi = np.diag(theta_complex)
        # compute H_eff (K x M)
        H_eff = np.zeros((env.K, env.M), dtype=complex)
        for k in range(env.K):
            H_eff[k, :] = (env.H2[:, k].conj().T @ Phi @ env.H1).reshape(env.M,)
        try:
            W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T)
        except Exception:
            W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T + 1e-6 * np.eye(env.K))
        # normalize columns
        for col in range(W_zf.shape[1]):
            nc = np.linalg.norm(W_zf[:, col])
            if nc > 0:
                W_zf[:, col] = W_zf[:, col] / nc
        # evaluate (returns float)
        rate = env.evaluate_sumrate(theta_complex, W_zf)
        # return negative (minimizer)
        return -float(np.real(rate))

    # run L-BFGS-B on angles (no bounds necessary because angles wrap, but it's okay)
    opts = {"maxiter": maxiter, "disp": bool(verbose)}
    res = minimize(obj, theta_init, method="L-BFGS-B", options=opts)

    # get optimized angles and final rate
    theta_opt = res.x % (2*np.pi)
    theta_complex = np.exp(1j * theta_opt)

    # recompute final W (ZF) for theta_opt
    Phi = np.diag(theta_complex)
    H_eff = np.zeros((env.K, env.M), dtype=complex)
    for k in range(env.K):
        H_eff[k, :] = (env.H2[:, k].conj().T @ Phi @ env.H1).reshape(env.M,)
    try:
        W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T)
    except Exception:
        W_zf = H_eff.conj().T @ np.linalg.pinv(H_eff @ H_eff.conj().T + 1e-6 * np.eye(env.K))
    for col in range(W_zf.shape[1]):
        nc = np.linalg.norm(W_zf[:, col])
        if nc > 0:
            W_zf[:, col] = W_zf[:, col] / nc

    final_rate = float(np.real(env.evaluate_sumrate(theta_complex, W_zf)))
    return final_rate
