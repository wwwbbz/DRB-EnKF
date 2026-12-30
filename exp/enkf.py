import torch
import warnings

warnings.filterwarnings("ignore")


class EnKF_XAJ:
    """
    Correct EnKF for hydrological state assimilation
    Model does FORECAST, EnKF does ANALYSIS ONLY
    """

    def __init__(
        self,
        n_ensemble: int = 50,
        state_dim: int = 4,
        model_type: str = "XAJ",
        device: torch.device = None,
        covariance_inflation: float = 1.0,
        min_obs_error_std: float = 1e-4,
        innovation_clip: float = 3.0,
        state_increment_limit: float = 2.5,
        min_spread: float = 1e-5,
    ):
        self.n_ensemble = n_ensemble
        self.state_dim = state_dim
        self.model_type = model_type
        self.device = device
        self.covariance_inflation = max(float(covariance_inflation), 1.0)
        self.min_obs_error_std = max(float(min_obs_error_std), 1e-6)
        self.innovation_clip = max(float(innovation_clip), 1.0)
        self.state_increment_limit = max(float(state_increment_limit), 0.5)
        self.min_spread = max(float(min_spread), 1e-8)
        if model_type == "XAJ" and state_dim == 7:
            # 本实验直接让 7 维状态全部参与同化更新。
            self.update_state_mask = None
        else:
            self.update_state_mask = None

        if model_type == "XAJ" and state_dim == 7:
            self.state_names = ["wu", "wl", "wd", "s", "fr", "qi", "qg"]
        elif model_type == "XAJ":
            self.state_names = ["wu", "wl", "wd", "q"]
        elif model_type == "Tank":
            self.state_names = ["tank0", "tank1", "tank2", "tank3"]
        else:
            self.state_names = [f"state_{i}" for i in range(state_dim)]

        # [N, D]
        self.state_ensemble = None
        self.K = None

    # =========================================================
    # Initialization
    # =========================================================
    def initialize_ensemble(
        self, initial_state: torch.Tensor, spread_factor: float = 0.1
    ):
        """
        initial_state: (state_dim,) or (1, state_dim)
        """
        if initial_state.dim() == 1:
            initial_state = initial_state.unsqueeze(0)

        assert initial_state.shape == (1, self.state_dim)

        self.device = initial_state.device

        mean = initial_state.repeat(self.n_ensemble, 1)
        std = torch.abs(mean) * spread_factor + 1e-6

        noise = torch.randn_like(mean) * std
        self.state_ensemble = mean + noise

        self._apply_constraints()
        return self.state_ensemble

    # =========================================================
    # Physical constraints
    # =========================================================
    def _apply_constraints(self, add_jitter: bool = True):
        """
        Enforce physical feasibility while only reviving collapsed dimensions.
        """
        eps = 1e-6

        if self.model_type == "XAJ" and self.state_dim == 7:
            positive_cols = [0, 1, 2, 3, 5, 6]
            self.state_ensemble[:, positive_cols] = torch.clamp(
                self.state_ensemble[:, positive_cols], min=eps
            )
            self.state_ensemble[:, 4] = torch.clamp(
                self.state_ensemble[:, 4], min=eps, max=1.0 - eps
            )
        else:
            negative = self.state_ensemble < eps
            self.state_ensemble[negative] = eps

        if add_jitter and self.state_ensemble.shape[0] > 1:
            ensemble_std = self.state_ensemble.std(dim=0, unbiased=False, keepdim=True)
            collapsed = ensemble_std < self.min_spread
            if torch.any(collapsed):
                jitter_scale = collapsed.float() * self.min_spread
                self.state_ensemble = self.state_ensemble + torch.randn_like(
                    self.state_ensemble
                ) * jitter_scale
        if self.model_type == "XAJ" and self.state_dim == 7:
            self.state_ensemble[:, 4] = torch.clamp(
                self.state_ensemble[:, 4], min=eps, max=1.0 - eps
            )

    def inflate_ensemble(
        self,
        inflation_factor: float = None,
        target_mean: torch.Tensor = None,
        blend_weight: float = 0.0,
    ):
        if self.state_ensemble is None:
            raise RuntimeError("Ensemble not initialized")

        inflation_factor = (
            self.covariance_inflation if inflation_factor is None else float(inflation_factor)
        )
        inflation_factor = max(inflation_factor, 1.0)
        blend_weight = min(max(float(blend_weight), 0.0), 1.0)

        ensemble_mean = self.state_ensemble.mean(dim=0, keepdim=True)
        anomalies = self.state_ensemble - ensemble_mean

        if target_mean is not None and blend_weight > 0.0:
            if target_mean.dim() == 1:
                target_mean = target_mean.unsqueeze(0)
            target_mean = target_mean.to(self.device)
            ensemble_mean = (1.0 - blend_weight) * ensemble_mean + blend_weight * target_mean

        self.state_ensemble = ensemble_mean + inflation_factor * anomalies
        self._apply_constraints(add_jitter=True)
        return self.state_ensemble

    # =========================================================
    # Analysis step (Stochastic EnKF)
    # =========================================================
    def update(
        self,
        actual_obs: torch.Tensor,
        ensemble_sim_obs: torch.Tensor,
        obs_error_std: float = 0.1,
        obs_error_floor: float = None,
        covariance_inflation: float = None,
        innovation_clip: float = None,
        state_increment_limit: float = None,
    ):
        """
        actual_obs: scalar tensor
        ensemble_sim_obs: (N,)
        """
        if not torch.is_tensor(actual_obs):
            actual_obs = torch.tensor(actual_obs, dtype=torch.float32)

        if not torch.is_tensor(ensemble_sim_obs):
            ensemble_sim_obs = torch.tensor(ensemble_sim_obs, dtype=torch.float32)

        if actual_obs.dim() == 0:
            actual_obs = actual_obs.unsqueeze(0)

        if ensemble_sim_obs.dim() == 1:
            ensemble_sim_obs = ensemble_sim_obs.unsqueeze(1)
        if self.state_ensemble is None:
            raise RuntimeError("Ensemble not initialized")

        # device alignment
        actual_obs = actual_obs.to(self.device)
        ensemble_sim_obs = ensemble_sim_obs.to(self.device)

        if ensemble_sim_obs.dim() > 1:
            ensemble_sim_obs = ensemble_sim_obs.view(-1)

        N = self.n_ensemble
        if N <= 1:
            raise RuntimeError("EnKF requires at least two ensemble members")

        obs_error_floor = (
            self.min_obs_error_std if obs_error_floor is None else float(obs_error_floor)
        )
        obs_error_std = max(float(obs_error_std), obs_error_floor)
        covariance_inflation = (
            self.covariance_inflation
            if covariance_inflation is None
            else max(float(covariance_inflation), 1.0)
        )
        innovation_clip = (
            self.innovation_clip if innovation_clip is None else max(float(innovation_clip), 1.0)
        )
        state_increment_limit = (
            self.state_increment_limit
            if state_increment_limit is None
            else max(float(state_increment_limit), 0.5)
        )

        # -------------------------
        # 1. Perturbed observations
        # -------------------------
        obs_var = obs_error_std**2
        obs_perturbed = (
            actual_obs
            + torch.randn(N, device=self.device) * obs_error_std
        )
        # -------------------------
        # 2. Ensemble anomalies
        # -------------------------
        X = self.state_ensemble                     # [N, D]
        x_mean = X.mean(dim=0, keepdim=True)
        Xp = X - x_mean                             # [N, D]
        if covariance_inflation > 1.0:
            Xp = Xp * covariance_inflation

        y = ensemble_sim_obs.unsqueeze(1)           # [N, 1]
        y_mean = y.mean(dim=0, keepdim=True)
        Yp = y - y_mean                             # [N, 1]

        # -------------------------
        # 3. Covariances
        # -------------------------
        P_xy = (Xp.T @ Yp) / (N - 1)                 # [D, 1]
        P_yy = (Yp.T @ Yp) / (N - 1) + obs_var

        self.K = P_xy / (P_yy + 1e-9)                # [D, 1]

        # -------------------------
        # 4. Analysis update
        # -------------------------
        innovation = obs_perturbed.unsqueeze(1) - y  # [N, 1]
        innovation_std = torch.sqrt(P_yy + 1e-9).view(1, 1)
        innovation = torch.clamp(
            innovation,
            min=-innovation_clip * innovation_std,
            max=innovation_clip * innovation_std,
        )
        state_increment = innovation @ self.K.T
        state_spread = torch.clamp(
            X.std(dim=0, unbiased=False, keepdim=True),
            min=self.min_spread,
        )
        increment_limit = state_increment_limit * state_spread
        state_increment = torch.clamp(
            state_increment,
            min=-increment_limit,
            max=increment_limit,
        )
        if self.update_state_mask is not None:
            masked_increment = torch.zeros_like(state_increment)
            masked_increment[:, self.update_state_mask] = state_increment[:, self.update_state_mask]
            state_increment = masked_increment

        self.state_ensemble = X + state_increment
        
        # -------------------------
        # 5. Physical constraints
        # -------------------------
        self._apply_constraints(add_jitter=True)
        return self.state_ensemble

    # =========================================================
    # Diagnostics
    # =========================================================
    def get_ensemble_mean(self):
        return self.state_ensemble.mean(dim=0)

    def get_ensemble_std(self):
        return self.state_ensemble.std(dim=0)

    def analyze_observation_mean(
        self, actual_obs: torch.Tensor, ensemble_sim_obs: torch.Tensor, obs_error_std: float
    ):
        if not torch.is_tensor(actual_obs):
            actual_obs = torch.tensor(actual_obs, dtype=torch.float32, device=self.device)
        else:
            actual_obs = actual_obs.to(self.device).float()

        if not torch.is_tensor(ensemble_sim_obs):
            ensemble_sim_obs = torch.tensor(
                ensemble_sim_obs, dtype=torch.float32, device=self.device
            )
        else:
            ensemble_sim_obs = ensemble_sim_obs.to(self.device).float()

        forecast_mean = ensemble_sim_obs.mean()
        if ensemble_sim_obs.numel() > 1:
            forecast_var = ensemble_sim_obs.var(unbiased=False)
        else:
            forecast_var = torch.tensor(0.0, device=self.device)

        kalman_gain_obs = forecast_var / (forecast_var + obs_error_std**2 + 1e-9)
        return forecast_mean + kalman_gain_obs * (actual_obs - forecast_mean)

    def reset(self):
        self.state_ensemble = None
        self.K = None
