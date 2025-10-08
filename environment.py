import numpy as np
from numpy.linalg import pinv

def complex_normal(shape, scale=1.0, seed=None):
    rng = np.random.default_rng(seed)
    return (rng.normal(scale=scale, size=shape) + 1j * rng.normal(scale=scale, size=shape)) / np.sqrt(2.0)

class RIS_MISO(object):
    """
    RIS-MISO environment (stable, numeric-robust implementation).
    
    **ONE-SHOT ENVIRONMENT**: Each episode consists of exactly ONE step.
    The agent proposes (G, Phi), receives the sum-rate reward, then episode ends.

    Notation:
      - M : # BS antennas
      - N : # RIS elements
      - K : # users
      - H1 : (N x M) BS -> RIS channel
      - H2 : (N x K) RIS -> users channel
      - G  : (M x K) beamforming matrix (action includes real/imag parts)
      - Phi: (N x N) diagonal RIS phase matrix (action includes diag entries)
    """

    def __init__(self,
                 num_antennas,
                 num_RIS_elements,
                 num_users,
                 channel_est_error=False,
                 AWGN_var=1e-2,
                 channel_noise_var=1e-2,
                 total_tx_power=1.0):
        # Core dims
        self.M = int(num_antennas)
        self.N = int(num_RIS_elements)
        self.K = int(num_users)

        # Flags / noise
        self.channel_est_error = channel_est_error
        self.awgn_var = float(AWGN_var)
        self.noise_var = float(AWGN_var)
        self.channel_noise_var = float(channel_noise_var)

        # total transmit power (linear)
        self.Pt = float(total_tx_power)

        # Action/State sizes
        self.action_dim = 2 * self.M * self.K + 2 * self.N

        # state: action + power_t (K) + power_r (K) + flattened H1/H2 real/imag
        channel_size = 2 * (self.N * self.M + self.N * self.K)
        power_size = 2 * self.K
        self.state_dim = self.action_dim + power_size + channel_size

        # place-holders
        self.H1 = None
        self.H2 = None
        self.G = np.zeros((self.M, self.K), dtype=complex)
        
        if self.M >= self.K:
            for k in range(self.K):
                v = np.zeros(self.M, dtype=complex)
                v[k % self.M] = 1.0
                self.G[:, k] = v
        else:
            self.G = (np.random.randn(self.M, self.K) + 1j*np.random.randn(self.M, self.K)) / np.sqrt(2)

        self.Phi = np.eye(self.N, dtype=complex)

        # aliases
        self.G_channel = None
        self.H_channel = None

        # state
        self.state = None
        self.done = False
        self.episode_t = 0

        # initialize channels
        self.randomize_channels()

    def _compute_H2_tilde(self):
        return self.H2.T @ self.Phi @ self.H1 @ self.G

    def reset(self):
        """Reset environment: new channels, initial state vector returned."""
        self.episode_t = 0
        self.done = False

        # Rayleigh channels
        self.H1 = complex_normal((self.N, self.M))
        self.H2 = complex_normal((self.N, self.K))

        # aliases for compatibility
        self.G_channel = self.H1.copy()
        self.H_channel = self.H2.copy()

        # represent current G and Phi
        G_real = np.real(self.G).reshape(1, -1)
        G_imag = np.imag(self.G).reshape(1, -1)
        Phi_diag = np.diag(self.Phi)
        Phi_real = np.real(Phi_diag).reshape(1, -1)
        Phi_imag = np.imag(Phi_diag).reshape(1, -1)
        init_action = np.hstack((G_real, G_imag, Phi_real, Phi_imag))

        # power terms
        power_t = np.real(np.diag(self.G.conjugate().T @ self.G)).reshape(1, -1)
        H2_tilde = self._compute_H2_tilde()
        power_r = np.linalg.norm(H2_tilde, axis=0).reshape(1, -1) ** 2

        H1_real = np.real(self.H1).reshape(1, -1)
        H1_imag = np.imag(self.H1).reshape(1, -1)
        H2_real = np.real(self.H2).reshape(1, -1)
        H2_imag = np.imag(self.H2).reshape(1, -1)

        self.state = np.hstack((init_action, power_t, power_r, H1_real, H1_imag, H2_real, H2_imag))
        return self.state

    def _compute_reward(self, Phi):
        """
        Compute achievable sum rate (bps/Hz).
        Returns: reward (sum rate), opt_reward (upper bound without interference)
        """
        reward = 0.0
        opt_reward = 0.0
        
        for k in range(self.K):
            h2_k = self.H2[:, k].reshape(-1, 1)
            g_k = self.G[:, k].reshape(-1, 1)

            # Desired signal power
            desired = np.abs(h2_k.T @ Phi @ self.H1 @ g_k) ** 2
            desired = np.real(desired.item())

            # interference from other users
            interference = 0.0
            for j in range(self.K):
                if j != k:
                    g_j = self.G[:, j].reshape(-1, 1)
                    interference += np.real(np.abs(h2_k.T @ Phi @ self.H1 @ g_j) ** 2)
            
            noise = self.awgn_var

            # SINR with stability
            SINR = desired / (interference + noise + 1e-12)
            SINR = np.clip(SINR, 0, 1e6)
            rate_k = np.log2(1.0 + SINR)

            reward += rate_k
            
            # Optimal (no interference)
            opt_SINR = desired / (noise + 1e-12)
            opt_SINR = np.clip(opt_SINR, 0, 1e6)
            opt_reward += np.log2(1.0 + opt_SINR)

        reward = np.real(reward)
        opt_reward = np.real(opt_reward)

        # Clip to reasonable range
        reward = np.clip(reward, 0, 100.0)
        opt_reward = np.clip(opt_reward, 0, 100.0)
        
        return float(reward), float(opt_reward)

    def step(self, action):
        """
        ONE-SHOT STEP: Apply action, compute reward, mark episode as done.
        
        Returns: state, reward, done (always True), info
        """
        self.episode_t += 1
        action = np.asarray(action).reshape(1, -1)
        
        if action.shape[1] != self.action_dim:
            raise ValueError(f"Action length mismatch: got {action.shape[1]}, expected {self.action_dim}")

        # decode G
        G_real = action[:, :self.M * self.K].reshape(self.M, self.K)
        G_imag = action[:, self.M * self.K:2 * self.M * self.K].reshape(self.M, self.K)
        G_complex = G_real + 1j * G_imag

        # decode Phi diag
        start = 2 * self.M * self.K
        Phi_real = action[:, start:start + self.N].reshape(self.N,)
        Phi_imag = action[:, start + self.N:start + 2 * self.N].reshape(self.N,)
        diag_vals = Phi_real + 1j * Phi_imag

        # Normalize G to total power Pt
        power = np.real(np.trace(G_complex @ G_complex.conj().T))
        if power > 1e-12:
            G_complex = G_complex * np.sqrt(self.Pt / power)
        else:
            # fallback
            r = (np.random.randn(self.M, self.K) + 1j * np.random.randn(self.M, self.K)) / np.sqrt(2)
            power_rnd = np.real(np.trace(r @ r.conj().T))
            G_complex = r * np.sqrt(self.Pt / (power_rnd + 1e-12))

        # ensure no zero columns
        for k in range(self.K):
            if np.linalg.norm(G_complex[:, k]) < 1e-12:
                tmp = (np.random.randn(self.M) + 1j*np.random.randn(self.M)) / np.sqrt(2)
                tmp = tmp / (np.linalg.norm(tmp) + 1e-12)
                G_complex[:, k] = tmp * np.sqrt(self.Pt / self.K)

        self.G = G_complex

        # RIS unit-modulus
        phi_unit = np.exp(1j * np.angle(diag_vals))
        self.Phi = np.diag(phi_unit)

        # update aliases
        self.G_channel = self.H1.copy()
        self.H_channel = self.H2.copy()

        # compute state features
        power_t = np.real(np.diag(self.G.conjugate().T @ self.G)).reshape(1, -1)
        H2_tilde = self._compute_H2_tilde()
        power_r = np.linalg.norm(H2_tilde, axis=0).reshape(1, -1) ** 2

        H1_real = np.real(self.H1).reshape(1, -1)
        H1_imag = np.imag(self.H1).reshape(1, -1)
        H2_real = np.real(self.H2).reshape(1, -1)
        H2_imag = np.imag(self.H2).reshape(1, -1)

        self.state = np.hstack((action, power_t, power_r, H1_real, H1_imag, H2_real, H2_imag))

        # compute reward
        reward, opt_reward = self._compute_reward(self.Phi)
        
        if not np.isfinite(reward) or np.isnan(reward):
            reward = 0.0

        # ONE-SHOT: Episode always ends after one step
        max_steps = 10  # <--- Set your desired episode length here
        done = self.episode_t >= max_steps
        self.done = done
        
        return self.state, float(reward), done, None

    # -----------------------
    # Baseline methods
    # -----------------------
    def evaluate_sumrate(self, theta, w):
        """Evaluate sum-rate with given theta and beamformer w."""
        theta = np.array(theta).reshape(-1)
        if np.isrealobj(theta):
            Phi = np.diag(np.exp(1j * theta))
        else:
            Phi = np.diag(theta)

        # Normalize w to power Pt
        w_power = np.real(np.trace(w @ w.conj().T))
        if w_power > 1e-12:
            w = w * np.sqrt(self.Pt / w_power)

        rates = 0.0
        for k in range(self.K):
            h2_k = self.H2[:, k].reshape(-1, 1)
            wk = w[:, k].reshape(-1, 1)
            desired = np.real(np.abs(h2_k.T @ Phi @ self.H1 @ wk) ** 2)
            
            interference = 0.0
            for j in range(self.K):
                if j == k:
                    continue
                wj = w[:, j].reshape(-1, 1)
                interference += np.real(np.abs(h2_k.T @ Phi @ self.H1 @ wj) ** 2)
            
            sinr = desired / (interference + self.noise_var + 1e-12)
            sinr = np.clip(sinr, 0, 1e6)
            rates += np.log2(1.0 + sinr)
        
        return float(np.real(rates))

    def randomize_channels(self):
        """Regenerate H1 and H2."""
        self.H1 = complex_normal((self.N, self.M))
        self.H2 = complex_normal((self.N, self.K))
        self.G_channel = self.H1.copy()
        self.H_channel = self.H2.copy()

    def alternating_optimize(self, max_iter=8, q_levels=16):
        """Alternating optimization baseline."""
        theta = np.exp(1j * np.random.uniform(0, 2*np.pi, self.N))
        best_theta = theta.copy()
        grid = np.linspace(0, 2*np.pi, q_levels, endpoint=False)
        best_rate = -np.inf

        for it in range(max_iter):
            Phi = np.diag(best_theta)
            H_eff = np.zeros((self.K, self.M), dtype=complex)
            for k in range(self.K):
                H_eff[k, :] = (self.H2[:, k].conj().T @ Phi @ self.H1).reshape(self.M,)

            try:
                W_zf = H_eff.conj().T @ pinv(H_eff @ H_eff.conj().T + 1e-8 * np.eye(self.K))
            except Exception:
                W_zf = H_eff.conj().T @ pinv(H_eff @ H_eff.conj().T + 1e-6 * np.eye(self.K))

            power = np.real(np.trace(W_zf @ W_zf.conj().T))
            if power > 1e-12:
                W_zf = W_zf * np.sqrt(self.Pt / power)

            # coordinate search
            for n in range(self.N):
                best_local_theta = best_theta[n]
                best_local_rate = -np.inf
                for ph in grid:
                    cand = best_theta.copy()
                    cand[n] = np.exp(1j * ph)
                    Phi_c = np.diag(cand)
                    
                    H_eff_c = np.zeros((self.K, self.M), dtype=complex)
                    for k in range(self.K):
                        H_eff_c[k, :] = (self.H2[:, k].conj().T @ Phi_c @ self.H1).reshape(self.M,)
                    
                    try:
                        W_cand = H_eff_c.conj().T @ pinv(H_eff_c @ H_eff_c.conj().T + 1e-8 * np.eye(self.K))
                    except Exception:
                        W_cand = H_eff_c.conj().T @ pinv(H_eff_c @ H_eff_c.conj().T + 1e-6 * np.eye(self.K))
                    
                    power_c = np.real(np.trace(W_cand @ W_cand.conj().T))
                    if power_c > 1e-12:
                        W_cand = W_cand * np.sqrt(self.Pt / power_c)
                    
                    r = self.evaluate_sumrate(cand, W_cand)
                    if r > best_local_rate:
                        best_local_rate = r
                        best_local_theta = cand[n]
                
                best_theta[n] = best_local_theta

            try:
                Phi = np.diag(best_theta)
                H_eff = np.zeros((self.K, self.M), dtype=complex)
                for k in range(self.K):
                    H_eff[k, :] = (self.H2[:, k].conj().T @ Phi @ self.H1).reshape(self.M,)
                W_zf = H_eff.conj().T @ pinv(H_eff @ H_eff.conj().T + 1e-8 * np.eye(self.K))
                power = np.real(np.trace(W_zf @ W_zf.conj().T))
                if power > 1e-12:
                    W_zf = W_zf * np.sqrt(self.Pt / power)
                rate = self.evaluate_sumrate(best_theta, W_zf)
            except Exception:
                W_fallback = np.ones((self.M, self.K), dtype=complex) / np.sqrt(self.M)
                rate = self.evaluate_sumrate(best_theta, W_fallback)

            if rate > best_rate:
                best_rate = rate

        return float(best_rate)

    def sumrate_given_phase(self, theta):
        """Equal power beamformer evaluation."""
        theta = np.array(theta).reshape(-1)
        if np.isrealobj(theta):
            theta_complex = np.exp(1j * theta)
        else:
            theta_complex = theta
        W = np.ones((self.M, self.K), dtype=complex) / np.sqrt(self.M * self.K) * np.sqrt(self.Pt)
        return self.evaluate_sumrate(theta_complex, W)

    def close(self):
        pass