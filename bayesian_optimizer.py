"""
Bayesian Optimization Engine with Cognitive Guidance

This module implements the core Bayesian Optimization algorithm with
cognitive guidance from the LLM-based agent.

Key Components:
- Gaussian Process surrogate model
- Infinite-GP Surrogate Model with Spectral Density Prior (SDP)
- Acquisition functions (UCB, EI, PI, Thompson Sampling)
- Infinite-GP Thompson Sampling
- Cognitive-guided acquisition function
- Bayesian optimizer main loop

Mathematical Formulation:
- GP: f(x) ~ GP(m(x), k(x, x'))
- Standard ACQ: α(x) = μ(x) + β*σ(x)
- Cognitive-Guided ACQ: α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ*C_t(x))

Infinite-GP with SDP Prior:
- Kernel spectral representation: k(x, x') = ∫ S(ω) e^{iω^T(x-x')} dω
- Random Fourier Features: φ(x) = √(2/M) [cos(ω₁ᵀx + b₁), ..., cos(ωₘᵀx + bₘ)]ᵀ
- Linear model: f(x) ≈ φ(x)ᵀθ where θ ~ N(μ_θ, Σ_θ)
- Thompson Sampling: Sample θ ~ posterior, select x* = argmax φ(x)ᵀθ
"""

import numpy as np
from typing import List, Tuple, Optional, Callable, Dict, Any
from scipy.optimize import minimize
from scipy.optimize import NonlinearConstraint
from scipy.stats import norm
from scipy.linalg import cholesky, solve_triangular
from dataclasses import dataclass
from models import PowerGridState
from bayes_opt import BayesianOptimization
from simulator_pypower import PowerGridSimulatorPYPOWER, N1SecurityCheckerPYPOWER
import warnings

from config import BayesianOptimizerConfig, TransientStabilityConfig, SystemConfig
from config import SimulatorConfig
from transient_stability_psat import PSATTransientStabilityChecker
from utils import create_contingency_list


class GaussianProcessModel:
    """
    Gaussian Process surrogate model.
    
    GP Formulation:
    f(x) ~ GP(m(x), k(x, x'))
    
    After observing data D = {(x_i, y_i)}, posterior is:
    μ(x) = k(x)^T (K + σ²I)^(-1) y
    σ²(x) = k(x,x) - k(x)^T (K + σ²I)^(-1) k(x)
    """
    
    def __init__(self, config: BayesianOptimizerConfig):
        """
        Initialize Gaussian Process model.
        
        Args:
            config: Bayesian optimizer configuration
        """
        self.config = config
        self.kernel_type = config.kernel_type
        self.lengthscale = config.kernel_lengthscale
        self.variance = config.kernel_variance
        self.jitter = config.jitter
        
        # Training data
        self.X_train = None
        self.y_train = None
        self.K_inv = None
        self.alpha = None
    
    def kernel(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Compute kernel function k(x1, x2).
        
        Implemented kernels:
        - 'rbf': RBF (Squared Exponential)
        - 'matern52': Matérn 5/2
        - 'matern32': Matérn 3/2
        
        Args:
            x1, x2: Input vectors
            
        Returns:
            Kernel value
        """
        r = np.linalg.norm(x1 - x2)
        
        if self.kernel_type == 'rbf':
            # k(r) = σ² * exp(-r²/(2l²))
            return self.variance * np.exp(-0.5 * (r / self.lengthscale) ** 2)
        
        elif self.kernel_type == 'matern52':
            # k(r) = σ² * (1 + √5*r/l + 5*r²/(3l²)) * exp(-√5*r/l)
            sqrt5_r_l = np.sqrt(5) * r / self.lengthscale
            return self.variance * (1 + sqrt5_r_l + sqrt5_r_l**2 / 3) * np.exp(-sqrt5_r_l)
        
        elif self.kernel_type == 'matern32':
            # k(r) = σ² * (1 + √3*r/l) * exp(-√3*r/l)
            sqrt3_r_l = np.sqrt(3) * r / self.lengthscale
            return self.variance * (1 + sqrt3_r_l) * np.exp(-sqrt3_r_l)
        
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
    
    def compute_kernel_matrix(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute kernel matrix K[i,j] = k(X1[i], X2[j]).
        
        Args:
            X1: First set of points (n1 x d)
            X2: Second set of points (n2 x d), or None to use X1
            
        Returns:
            Kernel matrix (n1 x n2)
        """
        if X2 is None:
            X2 = X1
        
        n1, n2 = X1.shape[0], X2.shape[0]
        K = np.zeros((n1, n2))
        
        for i in range(n1):
            for j in range(n2):
                K[i, j] = self.kernel(X1[i], X2[j])
        
        return K
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit GP model to training data.
        
        Computes K_inv and alpha for fast predictions.
        
        Args:
            X: Training inputs (n x d)
            y: Training outputs (n,)
        """
        self.X_train = X
        self.y_train = y
        
        # Compute kernel matrix
        K = self.compute_kernel_matrix(X)
        
        # Add jitter for numerical stability
        K += self.jitter * np.eye(K.shape[0])
        
        # Compute inverse and alpha
        try:
            self.K_inv = np.linalg.inv(K)
            self.alpha = self.K_inv @ y
        except np.linalg.LinAlgError:
            warnings.warn("Kernel matrix is singular, using pseudo-inverse")
            self.K_inv = np.linalg.pinv(K)
            self.alpha = self.K_inv @ y
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict mean and variance at test points.
        
        μ(x) = k(x)^T (K + σ²I)^(-1) y
        σ²(x) = k(x,x) - k(x)^T (K + σ²I)^(-1) k(x)
        
        Args:
            X: Test points (m x d)
            
        Returns:
            Tuple of (mean, variance) arrays
        """
        if self.X_train is None:
            raise ValueError("Model not fitted yet")
        
        # Compute cross-kernel k(X, X_train)
        k_x = self.compute_kernel_matrix(X, self.X_train)
        
        # Compute mean
        mu = k_x @ self.alpha
        
        # Compute variance
        k_xx = np.array([self.kernel(x, x) for x in X])
        v = np.einsum('ij,jk,ik->i', k_x, self.K_inv, k_x)
        sigma2 = k_xx - v
        sigma2 = np.maximum(sigma2, 1e-10)  # Ensure positive
        
        return mu, sigma2


# =============================================================================
# INFINITE-GP SURROGATE MODEL WITH SEQUENTIAL SPATIAL DIRICHLET PROCESS (SDP)
# =============================================================================

@dataclass
class SequentialSpatialDirichletProcessConfig:
    """
    Configuration for Sequential Spatial Dirichlet Process (SDP) Prior.
    
    The SDP defines a prior over infinite mixture of GP surfaces, enabling
    the model to capture complex, non-stationary, multi-modal, and heavy-tailed
    reward distributions that standard GPs cannot handle.
    
    Mathematical Formulation:
    The ∞-GP is defined as an infinite mixture:
    
    y(x) ~ ∑_{l=1}^∞ w_l(x) · N(ξ_l(x), τ²)
    
    where:
    - ξ_l(x) ~ GP(0, k_θ(·,·)) are latent GP surfaces
    - w_l(x) are spatially-varying mixture weights from SDP
    - τ² is observation noise variance
    
    The SDP is constructed as:
    G ~ SDP(ν·G_0)
    
    where G_0 is a base GP and ν controls the concentration parameter.
    
    Stick-Breaking Construction:
    - v_l(x) = 1 / (1 + φ_l · ||x||²)  [spatial dependency]
    - w_l(x) = v_l(x) ∏_{j<l} (1-v_j(x))  [mixture weight]
    
    Attributes:
        n_max_surfaces: Maximum number of mixture components L (truncation)
        concentration_prior: Prior hyperparameters for ν (a_ν, b_ν)
        kernel_lengthscale: GP kernel lengthscale l
        kernel_variance: GP kernel variance σ²
        noise_variance_prior: Prior for observation noise τ² (a_τ, b_τ)
        phi_bound: Upper bound for spatial stick-breaking parameter φ
        n_gibbs_samples: Number of Gibbs sampling iterations
        kernel_type: Type of kernel ('rbf', 'matern52', 'matern32')
        
    References:
    - Zhang et al. (2025): Exploring and Exploiting Model Uncertainty in BO
    - Gelfand et al. (2005): Bayesian Nonparametric Spatial Modeling with DP Mixing
    """
    n_max_surfaces: int = 8  # L in the paper
    concentration_prior: Tuple[float, float] = (1.0, 1.0)  # (a_ν, b_ν)
    kernel_lengthscale: float = 0.5
    kernel_variance: float = 1.0
    noise_variance_prior: Tuple[float, float] = (2.0, 1.0)  # (a_τ, b_τ)
    phi_bound: float = 10.0  # b_φ
    n_gibbs_samples: int = 500  # B in the paper
    kernel_type: str = 'rbf'


class SequentialSpatialDirichletProcess:
    """
    Sequential Spatial Dirichlet Process (SDP) for ∞-GP.
    
    The SDP constructs an infinite mixture of GP surfaces that adapt to the
    spatial structure of the input space. This enables modeling of:
    - Non-stationary reward functions
    - Multi-modal distributions
    - Heavy-tailed noise
    - Model uncertainty (not just value uncertainty)
    
    The key idea is that each input location x can probabilistically mix over
    infinitely many GP surfaces, with mixing weights that vary spatially.
    
    Mathematical Details:
    
    1. Base Distribution G_0: A Gaussian Process GP(0, k_θ(·,·))
    
    2. SDP Construction:
       G ~ SDP(ν·G_0)
       
    3. Stick-Breaking Representation:
       For each surface l:
       - ξ_l(x) ~ GP(0, k_θ(·,·))  [latent GP surface]
       - φ_l ~ Uniform(0, b_φ)      [stick-breaking parameter]
       - v_l(x) = 1 / (1 + φ_l·||x||²)  [spatial dependency]
       - w_l(x) = v_l(x) ∏_{j<l} (1-v_j(x))  [mixture weight]
    
    4. Observation Model:
       y(x) | ξ, φ, τ ~ ∑_{l=1}^∞ w_l(x) · N(ξ_l(x), τ²)
    
    5. Gibbs Sampling for Posterior Inference:
       Iteratively sample:
       - Surface assignments z_i for each observation
       - Latent surface values ξ_l(x_1:n) 
       - Stick-breaking parameters φ_l
       - Concentration parameter ν
       - Noise variance τ²
    
    References:
    - Zhang et al. (2025): Exploring and Exploiting Model Uncertainty in BO
    - Gelfand et al. (2005): Bayesian Nonparametric Spatial Modeling with DP Mixing
    """
    
    def __init__(self, config: SequentialSpatialDirichletProcessConfig, input_dim: int):
        """
        Initialize Sequential Spatial Dirichlet Process.
        
        Args:
            config: SDP configuration
            input_dim: Dimensionality of input space
        """
        self.config = config
        self.input_dim = input_dim
        self.n_max_surfaces = config.n_max_surfaces
        self.lengthscale = config.kernel_lengthscale
        self.variance = config.kernel_variance
        self.kernel_type = config.kernel_type
        
        # Prior hyperparameters
        self.a_nu, self.b_nu = config.concentration_prior
        self.a_tau, self.b_tau = config.noise_variance_prior
        self.phi_bound = config.phi_bound
        self.n_gibbs_samples = config.n_gibbs_samples
        
        # Posterior parameters (updated via Gibbs sampling)
        self.nu = 1.0  # Concentration parameter
        self.tau_sq = 1.0  # Observation noise variance
        self.phi = np.random.uniform(0, self.phi_bound, size=self.n_max_surfaces)  # Stick-breaking params
        self.surface_assignments = None  # z_i: which surface each observation belongs to
        self.surface_counts = np.zeros(self.n_max_surfaces, dtype=int)  # n_l: count per surface
        
        # Latent GP surface values at observed points
        self.xi_surfaces = None  # Shape: (L, n) - ξ_l(x_i) for each surface l and observation i
        
    def kernel(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Compute kernel function k(x1, x2) for the base GP.
        
        Args:
            x1, x2: Input vectors
            
        Returns:
            Kernel value
        """
        r = np.linalg.norm(x1 - x2)
        
        if self.kernel_type == 'rbf':
            return self.variance * np.exp(-0.5 * (r / self.lengthscale) ** 2)
        elif self.kernel_type == 'matern52':
            sqrt5_r_l = np.sqrt(5) * r / self.lengthscale
            return self.variance * (1 + sqrt5_r_l + sqrt5_r_l**2 / 3) * np.exp(-sqrt5_r_l)
        elif self.kernel_type == 'matern32':
            sqrt3_r_l = np.sqrt(3) * r / self.lengthscale
            return self.variance * (1 + sqrt3_r_l) * np.exp(-sqrt3_r_l)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
    
    def compute_kernel_matrix(self, X1: np.ndarray, X2: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute kernel matrix K[i,j] = k(X1[i], X2[j])."""
        if X2 is None:
            X2 = X1
        
        n1, n2 = X1.shape[0], X2.shape[0]
        K = np.zeros((n1, n2))
        
        for i in range(n1):
            for j in range(n2):
                K[i, j] = self.kernel(X1[i], X2[j])
        
        return K
    
    def compute_spatial_weight(self, x: np.ndarray, surface_idx: int) -> float:
        """
        Compute spatial stick-breaking probability v_l(x) for a given surface.
        
        Formula: v_l(x) = 1 / (1 + φ_l · ||x||²)
        
        This creates spatially-varying mixture weights where the influence
        of each GP surface depends on the input location.
        
        Args:
            x: Input point (d,)
            surface_idx: Index of the surface
            
        Returns:
            Spatial weight v_l(x) ∈ (0, 1)
        """
        x_norm_sq = np.sum(x ** 2)
        return 1.0 / (1.0 + self.phi[surface_idx] * x_norm_sq)
    
    def compute_mixture_weights(self, x: np.ndarray) -> np.ndarray:
        """
        Compute full stick-breaking mixture weights w_l(x) for all surfaces.
        
        Formula:
        w_l(x) = v_l(x) · ∏_{j<l} (1 - v_j(x))
        
        These weights sum to ≈ 1 and represent the probability that
        observation at x belongs to surface l.
        
        Args:
            x: Input point (d,)
            
        Returns:
            Array of mixture weights (L,) that sum to ≈ 1
        """
        v = np.array([self.compute_spatial_weight(x, l) 
                      for l in range(self.n_max_surfaces)])
        
        w = np.zeros(self.n_max_surfaces)
        remaining_weight = 1.0
        
        for l in range(self.n_max_surfaces):
            w[l] = v[l] * remaining_weight
            remaining_weight *= (1.0 - v[l])
        
        # Any leftover remaining_weight corresponds to mass beyond the truncation.
        # Add the leftover to the last component to preserve total mass, then
        # normalize to protect against numerical issues so weights sum to 1.
        if remaining_weight > 0:
            w[-1] += remaining_weight

        sum_w = np.sum(w)
        if sum_w <= 0:
            # Degenerate case: fallback to uniform weights
            w = np.ones(self.n_max_surfaces) / float(self.n_max_surfaces)
        else:
            w = w / sum_w

        return w
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SequentialSpatialDirichletProcess':
        """
        Fit the SDP model using Gibbs sampling for posterior inference.
        
        Implements Algorithm 1 from Zhang et al. (2025):
        For b = 1 to B (n_gibbs_samples):
          1. Sample surface assignments z_i
          2. Sample latent surfaces ξ_l
          3. Sample stick-breaking parameters φ_l
          4. Sample concentration ν
          5. Sample noise variance τ²
        
        Args:
            X: Training inputs (n, d)
            y: Training targets (n,)
            
        Returns:
            self (fitted model)
        """
        n, d = X.shape
        
        # Initialize latent surfaces and assignments
        self.xi_surfaces = np.random.randn(self.n_max_surfaces, n) * 0.1
        self.surface_assignments = np.random.randint(0, self.n_max_surfaces, size=n)
        self._update_surface_counts()
        
        # Gibbs sampling iterations
        for iteration in range(self.n_gibbs_samples):
            # Step 1: Sample surface assignments z_i for each observation
            self._sample_surface_assignments(X, y)
            
            # Step 2: Sample latent surface values ξ_l(x_1:n)
            self._sample_latent_surfaces(X, y)
            
            # Step 3: Sample stick-breaking parameters φ_l
            self._sample_phi_parameters(X)
            
            # Step 4: Sample concentration parameter ν
            self._sample_concentration()
            
            # Step 5: Sample noise variance τ²
            self._sample_noise_variance(X, y)
        
        return self
        
    def _update_surface_counts(self) -> None:
        """Update surface occupancy counts n_l."""
        self.surface_counts = np.zeros(self.n_max_surfaces, dtype=int)
        for l in range(self.n_max_surfaces):
            self.surface_counts[l] = np.sum(self.surface_assignments == l)
    
    def _sample_surface_assignments(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Sample surface assignments z_i ~ p(z_i | rest).
        
        For each observation i:
        p(z_i = l | rest) ∝ w_l(x_i) · N(y_i | ξ_l(x_i), τ²)
        
        Args:
            X: Inputs (n, d)
            y: Targets (n,)
        """
        n = X.shape[0]
        
        for i in range(n):
            x_i = X[i]
            y_i = y[i]
            
            # Compute unnormalized probabilities for each surface
            log_probs = np.zeros(self.n_max_surfaces)
            mixture_weights = self.compute_mixture_weights(x_i)
            
            for l in range(self.n_max_surfaces):
                # Mixture weight contribution: w_l(x_i)
                log_weight = np.log(mixture_weights[l] + 1e-10)
                
                # Likelihood contribution: N(y_i | ξ_l(x_i), τ²)
                residual = y_i - self.xi_surfaces[l, i]
                log_likelihood = -0.5 * (residual ** 2) / self.tau_sq
                
                log_probs[l] = log_weight + log_likelihood
            
            # Normalize and sample
            log_probs -= np.max(log_probs)  # Numerical stability
            probs = np.exp(log_probs)
            probs /= np.sum(probs)
            
            self.surface_assignments[i] = np.random.choice(self.n_max_surfaces, p=probs)
        
        self._update_surface_counts()
    
    def _sample_latent_surfaces(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Sample latent surface values ξ_l ~ p(ξ_l | rest).
        
        For each surface l:
        ξ_l | rest ~ N(μ_l, Σ_l)
        
        where the posterior is computed using GP regression on observations
        assigned to surface l.
        
        Args:
            X: Inputs (n, d)
            y: Targets (n,)
        """
        n = X.shape[0]
        
        for l in range(self.n_max_surfaces):
            # Get observations assigned to this surface
            idx_l = (self.surface_assignments == l)
            n_l = np.sum(idx_l)
            
            if n_l == 0:
                # No observations assigned: sample from prior
                self.xi_surfaces[l, :] = np.random.randn(n) * np.sqrt(self.variance)
                continue
            
            X_l = X[idx_l]
            y_l = y[idx_l]
            
            # Compute kernel matrices
            K_ll = self.compute_kernel_matrix(X_l, X_l)  # (n_l, n_l)
            K_ll += self.tau_sq * np.eye(n_l)  # Add noise
            
            K_nl = self.compute_kernel_matrix(X, X_l)  # (n, n_l)
            
            # Posterior mean and covariance (standard GP regression)
            try:
                L = np.linalg.cholesky(K_ll + 1e-6 * np.eye(n_l))
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_l))
                
                # Mean: K_nl @ K_ll^{-1} @ y_l
                mu_l = K_nl @ alpha
                
                # Covariance: K_nn - K_nl @ K_ll^{-1} @ K_ln
                v = np.linalg.solve(L, K_nl.T)
                K_nn = self.compute_kernel_matrix(X, X)
                Sigma_l = K_nn - v.T @ v
                
                # Ensure positive definiteness
                Sigma_l += 1e-6 * np.eye(n)
                
                # Sample from multivariate normal
                L_sigma = np.linalg.cholesky(Sigma_l)
                self.xi_surfaces[l, :] = mu_l + L_sigma @ np.random.randn(n)
                
            except np.linalg.LinAlgError:
                # Fallback: sample from prior
                self.xi_surfaces[l, :] = np.random.randn(n) * np.sqrt(self.variance)
    
    def _sample_phi_parameters(self, X: np.ndarray) -> None:
        """
        Sample stick-breaking parameters φ_l ~ p(φ_l | rest).
        
        Using Metropolis-Hastings with proposal φ'_l ~ Uniform(0, b_φ).
        
        Args:
            X: Inputs (n, d)
        """
        n = X.shape[0]
        
        for l in range(self.n_max_surfaces):
            # Current log probability
            log_prob_current = self._log_prob_phi(l, X)
            
            # Propose new value
            phi_proposal = np.random.uniform(0, self.phi_bound)
            phi_old = self.phi[l]
            self.phi[l] = phi_proposal
            
            # Proposed log probability
            log_prob_proposal = self._log_prob_phi(l, X)
            
            # Metropolis-Hastings acceptance ratio
            log_accept_ratio = log_prob_proposal - log_prob_current
            
            if np.log(np.random.rand()) > log_accept_ratio:
                # Reject: revert to old value
                self.phi[l] = phi_old
    
    def _log_prob_phi(self, l: int, X: np.ndarray) -> float:
        """
        Compute log p(φ_l | rest) ∝ ∏_i w_l(x_i)^{z_i==l}.
        
        Args:
            l: Surface index
            X: Inputs (n, d)
            
        Returns:
            Log probability (up to constant)
        """
        log_prob = 0.0
        
        for i in range(X.shape[0]):
            if self.surface_assignments[i] == l:
                # Only observations assigned to surface l contribute
                mixture_weights = self.compute_mixture_weights(X[i])
                log_prob += np.log(mixture_weights[l] + 1e-10)
        
        return log_prob
    
    def _sample_concentration(self) -> None:
        """
        Sample concentration parameter ν ~ p(ν | rest).
        
        Using Gamma conjugate prior:
        ν ~ Gamma(a_ν + L_active, b_ν)
        
        where L_active is the number of surfaces with n_l > 0.
        """
        L_active = np.sum(self.surface_counts > 0)
        a_posterior = self.a_nu + L_active
        b_posterior = self.b_nu
        
        self.nu = np.random.gamma(a_posterior, 1.0 / b_posterior)
    
    def _sample_noise_variance(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Sample noise variance τ² ~ p(τ² | rest).
        
        Using Inverse-Gamma conjugate prior:
        τ² ~ InvGamma(a_τ + n/2, b_τ + SSE/2)
        
        where SSE = ∑_i (y_i - ξ_{z_i}(x_i))²
        
        Args:
            X: Inputs (n, d)
            y: Targets (n,)
        """
        n = X.shape[0]
        
        # Compute sum of squared errors
        sse = 0.0
        for i in range(n):
            l = self.surface_assignments[i]
            residual = y[i] - self.xi_surfaces[l, i]
            sse += residual ** 2
        
        a_posterior = self.a_tau + n / 2.0
        b_posterior = self.b_tau + sse / 2.0
        
        # Sample from Inverse-Gamma
        self.tau_sq = 1.0 / np.random.gamma(a_posterior, 1.0 / b_posterior)
    
    def predict(self, X_test: np.ndarray, X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict at test points using the mixture of GP surfaces.
        
        For each test point x*:
        μ(x*) = ∑_l w_l(x*) E[ξ_l(x*) | D]
        σ²(x*) = ∑_l w_l(x*) Var[ξ_l(x*) | D] + ∑_l w_l(x*)(E[ξ_l(x*)]² - μ(x*)²)
        
        Args:
            X_test: Test inputs (n_test, d)
            X_train: Training inputs (n_train, d)
            
        Returns:
            (mean, variance) predictions at test points
        """
        n_test = X_test.shape[0]
        n_train = X_train.shape[0]
        
        means = np.zeros(n_test)
        variances = np.zeros(n_test)
        
        for i in range(n_test):
            x_star = X_test[i]
            
            # Compute mixture weights for this test point
            w = self.compute_mixture_weights(x_star)
            
            # Predict mean and variance for each surface
            surface_means = np.zeros(self.n_max_surfaces)
            surface_vars = np.zeros(self.n_max_surfaces)
            
            for l in range(self.n_max_surfaces):
                # Get observations assigned to surface l
                idx_l = (self.surface_assignments == l)
                n_l = np.sum(idx_l)
                
                if n_l == 0:
                    # No data: use prior
                    surface_means[l] = 0.0
                    surface_vars[l] = self.variance
                    continue
                
                X_l = X_train[idx_l]
                xi_l = self.xi_surfaces[l, idx_l]
                
                # GP prediction for surface l
                K_ll = self.compute_kernel_matrix(X_l, X_l)
                K_ll += self.tau_sq * np.eye(n_l)
                
                k_star = np.array([self.kernel(x_star, x_l) for x_l in X_l])
                k_star_star = self.kernel(x_star, x_star)
                
                try:
                    L = np.linalg.cholesky(K_ll + 1e-6 * np.eye(n_l))
                    alpha = np.linalg.solve(L.T, np.linalg.solve(L, xi_l))
                    surface_means[l] = k_star @ alpha
                    
                    v = np.linalg.solve(L, k_star)
                    surface_vars[l] = k_star_star - v @ v
                except np.linalg.LinAlgError:
                    surface_means[l] = 0.0
                    surface_vars[l] = self.variance
            
            # Mixture prediction
            means[i] = np.sum(w * surface_means)
            
            # Law of total variance: Var = E[Var] + Var[E]
            expected_var = np.sum(w * surface_vars)
            variance_of_mean = np.sum(w * surface_means**2) - means[i]**2
            variances[i] = expected_var + variance_of_mean + self.tau_sq
        
        return means, variances


class InfiniteGPModel:
    """
    Infinite-GP Surrogate Model with Sequential Spatial Dirichlet Process (SDP).
    
    This model implements the ∞-GP from Zhang et al. (2025) using an infinite
    mixture of GP surfaces to capture model uncertainty in Bayesian optimization.
    
    Mathematical Formulation:
    
    1. Infinite Mixture Model:
       y(x) ~ ∑_{l=1}^∞ w_l(x) · N(ξ_l(x), τ²)
       
       where:
       - ξ_l(x) ~ GP(0, k_θ(·,·)) are independent GP surfaces
       - w_l(x) are spatially-varying mixture weights from stick-breaking
       - τ² is the observation noise variance
    
    2. Spatial Stick-Breaking:
       v_l(x) = 1 / (1 + φ_l · ||x||²)
       w_l(x) = v_l(x) ∏_{j<l} (1 - v_j(x))
       
       This creates location-dependent mixing over surfaces, enabling:
       - Adaptation to non-stationary reward functions
       - Quantification of model uncertainty (not just value uncertainty)
       - Robust handling of multi-modal and heavy-tailed distributions
    
    3. Posterior Inference:
       Uses Gibbs sampling to iteratively update:
       - Surface assignments z_i (which surface each observation belongs to)
       - Latent surface values ξ_l(x_1:n)
       - Stick-breaking parameters φ_l
       - Concentration ν and noise variance τ²
    
    4. Prediction:
       For test point x*:
       μ(x*) = ∑_l w_l(x*) E[ξ_l(x*) | D]
       σ²(x*) = ∑_l w_l(x*) Var[ξ_l(x*) | D] + model_uncertainty
       
       Model uncertainty captures epistemic uncertainty beyond aleatoric noise.
    
    References:
    - Zhang et al. (2025): Exploring and Exploiting Model Uncertainty in BO (NeurIPS)
    - Gelfand et al. (2005): Bayesian Nonparametric Spatial Modeling with DP Mixing
    """
    
    def __init__(self, config: BayesianOptimizerConfig, input_dim: int, 
                 sdp_config: Optional[SequentialSpatialDirichletProcessConfig] = None):
        """
        Initialize Infinite-GP model.
        
        Args:
            config: Bayesian optimizer configuration
            input_dim: Dimensionality of input space
            sdp_config: Optional SDP configuration (uses defaults if None)
        """
        self.config = config
        self.input_dim = input_dim
        
        # Initialize SDP configuration
        if sdp_config is None:
            sdp_config = SequentialSpatialDirichletProcessConfig(
                kernel_lengthscale=config.kernel_lengthscale,
                kernel_variance=config.kernel_variance,
                kernel_type=config.kernel_type
            )
        self.sdp_config = sdp_config
        
        # Initialize Sequential Spatial Dirichlet Process
        self.sdp = SequentialSpatialDirichletProcess(sdp_config, input_dim)
        
        # Training data
        self.X_train = None
        self.y_train = None
        
        # For numerical stability
        self.jitter = config.jitter
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the Infinite-GP model using Gibbs sampling for the SDP.
        
        Args:
            X: Training inputs of shape (n, d)
            y: Training outputs of shape (n,)
        """
        self.X_train = X
        self.y_train = y
        
        # Fit the Sequential Spatial Dirichlet Process
        self.sdp.fit(X, y)
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict mean and variance at test points using the SDP mixture.
        
        For each test point x*:
        μ(x*) = ∑_l w_l(x*) E[ξ_l(x*) | D]
        σ²(x*) = ∑_l w_l(x*) Var[ξ_l(x*) | D] + model_uncertainty
        
        Args:
            X: Test points of shape (m, d)
            
        Returns:
            Tuple of (mean, variance) arrays
        """
        if self.X_train is None:
            raise ValueError("Model not fitted yet")
        
        # Use SDP prediction
        mu, sigma2 = self.sdp.predict(X, self.X_train)
        
        return mu, sigma2


class InfiniteGPThompsonSampling:
    """
    Infinite-GP Thompson Sampling with Sequential Spatial Dirichlet Process.
    
    This implements Thompson Sampling using the ∞-GP mixture model from
    Zhang et al. (2025). The key innovation is sampling from a mixture of
    GP surfaces, which naturally captures model uncertainty.
    
    Algorithm (Infinite-GP Thompson Sampling):
    1. Fit ∞-GP to observations: (X, y) → posterior p(ξ, φ, ν, τ | D) via Gibbs
    2. Sample from mixture posterior:
       - Sample surface assignment z* ~ Categorical(w_1(x), ..., w_L(x))
       - Sample function value from that surface: f̃(x) ~ GP_z*(x | D_z*)
    3. Optimize sampled function: x* = argmax_x f̃(x)
    4. Evaluate true function at x*, add to dataset
    5. Repeat
    
    Model Uncertainty Exploitation:
    Unlike standard GP-TS which only captures value uncertainty, ∞-GP-TS
    captures model uncertainty through the mixture. This enables:
    - Better exploration in regions where model is uncertain
    - Robust performance across non-stationary and multi-modal objectives
    - Adaptive trade-off between exploration and exploitation
    
    References:
    - Zhang et al. (2025): Exploring and Exploiting Model Uncertainty in BO
    - Thompson (1933): On the Likelihood that One Unknown Probability Exceeds Another
    - Russo & Van Roy (2014): Learning to Optimize via Posterior Sampling
    """
    
    def __init__(self, config: BayesianOptimizerConfig, input_dim: int,
                 sdp_config: Optional[SequentialSpatialDirichletProcessConfig] = None,
                 n_candidates: int = 1000):
        """
        Initialize Infinite-GP Thompson Sampling.
        
        Args:
            config: Bayesian optimizer configuration
            input_dim: Dimensionality of input space
            sdp_config: Optional SDP configuration
            n_candidates: Number of candidate points for optimization
        """
        self.config = config
        self.input_dim = input_dim
        self.n_candidates = n_candidates
        
        # Initialize Infinite-GP model with SDP
        self.model = InfiniteGPModel(config, input_dim, sdp_config)
        
        # Sampled surface for current Thompson sample
        self.current_surface_idx = None
        
        # Optimization history
        self.X_history = []
        self.y_history = []
        self.best_value = -np.inf
        self.best_x = None
    
    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Update the model with new observations using Gibbs sampling.
        
        Args:
            X: Observed inputs of shape (n, d)
            y: Observed outputs of shape (n,)
        """
        self.model.fit(X, y)
        
        # Update history
        for i in range(len(y)):
            self.X_history.append(X[i])
            self.y_history.append(y[i])
            
            if y[i] > self.best_value:
                self.best_value = y[i]
                self.best_x = X[i].copy()
    
    def sample_and_optimize(
        self,
        bounds: List[Tuple[float, float]],
        n_restarts: int = 5
    ) -> np.ndarray:
        """
        Sample from the mixture posterior and optimize the sampled function.
        
        For each candidate x:
        1. Compute mixture weights w_l(x)
        2. Sample surface z ~ Categorical(w)
        3. Sample from that GP surface: f̃(x) ~ GP_z(x | D_z)
        
        Args:
            bounds: Parameter bounds [(min, max), ...]
            n_restarts: Number of optimization restarts
            
        Returns:
            Optimal point x*
        """
        if self.model.X_train is None:
            raise ValueError("Model not fitted yet")
        
        def sampled_function(x: np.ndarray) -> float:
            """
            Sample from the mixture model at point x.
            
            Returns a sample from: ∑_l w_l(x) GP_l(x | D)
            """
            x = x.reshape(-1)
            
            # Compute mixture weights for this point
            w = self.model.sdp.compute_mixture_weights(x)
            
            # Sample surface assignment
            surface_idx = np.random.choice(self.model.sdp.n_max_surfaces, p=w)
            
            # Get observations assigned to this surface
            idx_l = (self.model.sdp.surface_assignments == surface_idx)
            n_l = np.sum(idx_l)
            
            if n_l == 0:
                # No observations for this surface: sample from prior
                return np.random.randn() * np.sqrt(self.model.sdp.variance)
            
            # GP prediction for this surface
            X_l = self.model.X_train[idx_l]
            xi_l = self.model.sdp.xi_surfaces[surface_idx, idx_l]
            
            K_ll = self.model.sdp.compute_kernel_matrix(X_l, X_l)
            K_ll += self.model.sdp.tau_sq * np.eye(n_l)
            
            k_star = np.array([self.model.sdp.kernel(x, x_l) for x_l in X_l])
            k_star_star = self.model.sdp.kernel(x, x)
            
            try:
                L = np.linalg.cholesky(K_ll + 1e-6 * np.eye(n_l))
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, xi_l))
                mean = k_star @ alpha
                
                v = np.linalg.solve(L, k_star)
                var = k_star_star - v @ v
                var = max(var, 1e-6)  # Ensure positive
                
                # Sample from predictive distribution
                return mean + np.sqrt(var) * np.random.randn()
            except np.linalg.LinAlgError:
                # Fallback to prior
                return np.random.randn() * np.sqrt(self.model.sdp.variance)
        
        # Optimize sampled function
        best_value = -np.inf
        best_x = None
        
        for _ in range(n_restarts):
            # Random starting point
            x0 = np.array([np.random.uniform(low, high) for low, high in bounds])
            
            # Maximize sampled function (minimize negative)
            result = minimize(
                lambda x: -sampled_function(x),
                best_x if best_x is not None else x0,
                bounds=bounds,
                method='L-BFGS-B'
            )
            
            if -result.fun > best_value:
                best_value = -result.fun
                best_x = result.x
        
        return best_x
    
    def sample_and_optimize_discrete(
        self,
        candidates: np.ndarray
    ) -> np.ndarray:
        """
        Thompson Sampling with discrete candidate set using mixture model.
        
        More efficient when optimizing over a discrete set.
        
        Args:
            candidates: Candidate points of shape (n_candidates, d)
            
        Returns:
            Best candidate
        """
        if self.model.X_train is None:
            raise ValueError("Model not fitted yet")
        
        n_candidates = candidates.shape[0]
        sampled_values = np.zeros(n_candidates)
        
        for i, x in enumerate(candidates):
            # Compute mixture weights
            w = self.model.sdp.compute_mixture_weights(x)
            
            # Sample surface
            surface_idx = np.random.choice(self.model.sdp.n_max_surfaces, p=w)
            
            # Sample from that surface's GP
            idx_l = (self.model.sdp.surface_assignments == surface_idx)
            n_l = np.sum(idx_l)
            
            if n_l == 0:
                sampled_values[i] = np.random.randn() * np.sqrt(self.model.sdp.variance)
                continue
            
            X_l = self.model.X_train[idx_l]
            xi_l = self.model.sdp.xi_surfaces[surface_idx, idx_l]
            
            K_ll = self.model.sdp.compute_kernel_matrix(X_l, X_l)
            K_ll += self.model.sdp.tau_sq * np.eye(n_l)
            
            k_star = np.array([self.model.sdp.kernel(x, x_l) for x_l in X_l])
            k_star_star = self.model.sdp.kernel(x, x)
            
            try:
                L = np.linalg.cholesky(K_ll + 1e-6 * np.eye(n_l))
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, xi_l))
                mean = k_star @ alpha
                
                v = np.linalg.solve(L, k_star)
                var = k_star_star - v @ v
                var = max(var, 1e-6)
                
                sampled_values[i] = mean + np.sqrt(var) * np.random.randn()
            except np.linalg.LinAlgError:
                sampled_values[i] = np.random.randn() * np.sqrt(self.model.sdp.variance)
        
        # Return candidate with highest sampled value
        best_idx = np.argmax(sampled_values)
        return candidates[best_idx]
        
        # Evaluate sampled function at all candidates
        Phi = self.model.compute_features(candidates)  # (n_candidates, M)
        f_values = Phi @ self.current_theta
        
        # Return best candidate
        best_idx = np.argmax(f_values)
        return candidates[best_idx]
    
    def get_model(self) -> InfiniteGPModel:
        """Return the underlying Infinite-GP model."""
        return self.model
    
    def get_optimization_history(self) -> List[Tuple[np.ndarray, float]]:
        """Return optimization history."""
        return list(zip(self.X_history, self.y_history))


class AcquisitionFunction:
    """
    Acquisition functions for Bayesian Optimization.
    
    Available functions:
    - UCB: Upper Confidence Bound
    - EI: Expected Improvement
    - PI: Probability of Improvement
    """
    
    @staticmethod
    def ucb(
        mu: np.ndarray,
        sigma: np.ndarray,
        beta: float = 2.0
    ) -> np.ndarray:
        """
        Upper Confidence Bound acquisition function.
        
        α_UCB(x) = μ(x) + β * σ(x)
        
        Args:
            mu: Predicted mean
            sigma: Predicted standard deviation
            beta: Exploration weight
            
        Returns:
            UCB values
        """
        return mu + beta * sigma
    
    @staticmethod
    def ei(
        mu: np.ndarray,
        sigma: np.ndarray,
        f_best: float,
        xi: float = 0.01
    ) -> np.ndarray:
        """
        Expected Improvement acquisition function.
        
        EI(x) = E[max(f(x) - f_best, 0)]
             = (μ - f_best - ξ) * Φ(Z) + σ * φ(Z)
        where Z = (μ - f_best - ξ) / σ
        
        Args:
            mu: Predicted mean
            sigma: Predicted standard deviation
            f_best: Best observed value
            xi: Exploration parameter
            
        Returns:
            EI values
        """
        imp = mu - f_best - xi
        Z = imp / (sigma + 1e-10)
        ei_values = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        return np.maximum(ei_values, 0)
    
    @staticmethod
    def pi(
        mu: np.ndarray,
        sigma: np.ndarray,
        f_best: float,
        xi: float = 0.01
    ) -> np.ndarray:
        """
        Probability of Improvement acquisition function.
        
        PI(x) = P(f(x) > f_best + ξ)
             = Φ((μ - f_best - ξ) / σ)
        
        Args:
            mu: Predicted mean
            sigma: Predicted standard deviation
            f_best: Best observed value
            xi: Exploration parameter
            
        Returns:
            PI values
        """
        Z = (mu - f_best - xi) / (sigma + 1e-10)
        return norm.cdf(Z)


class CognitivePrior:
    """
    Cognitive Prior - represents agent's belief about promising regions.
    
    This implements the cognitive guidance function C_t(x).
    """
    
    def __init__(self, state: PowerGridState, guidance_params: Dict[str, Any]):
        """
        Initialize cognitive prior.
        
        Args:
            guidance_params: Parameters from cognitive agent
        """
        self.state = state
        self.guidance_params = guidance_params
        self.guidance_type = guidance_params.get("type", "gaussian_bias")
    
    def evaluate(self, x: np.ndarray, param_names: List[str]) -> float:
        """
        Evaluate cognitive guidance function C_t(x).
        
        Args:
            x: Parameter vector
            param_names: Names of parameters (for interpretation)
            
        Returns:
            Guidance value (higher = more preferred by cognitive agent)
        """
        if self.guidance_type == "gaussian_bias":
            return self._gaussian_bias(x, param_names)
        elif self.guidance_type == "uniform":
            return 0.0  # No bias
        else:
            return 0.0
    

    def _gaussian_bias(self, x: np.ndarray, param_names: List[str]) -> float:
        """
        Gaussian bias toward preferred parameter ranges.
        
        C(x) = exp(-Σ_i w_i * (x_i - x_i^*)² / σ_i²)
        
        The bias function evaluates how well parameter vector x aligns with
        the cognitive agent's hypothesis about promising regions.
        
        Args:
            x: Parameter vector
            param_names: List of parameter names (e.g., ['gen_0_p', 'load_1_p', ...])
            
        Returns:
            Gaussian bias value (0 = neutral, positive = preferred, negative = discouraged)
        """
        
        generation_pattern = self.guidance_params.get("generation_pattern", {})
        load_pattern = self.guidance_params.get("load_pattern", {})
        renewable_pattern = self.guidance_params.get("renewable_pattern", {})
        storage_pattern = self.guidance_params.get("storage_pattern", {})
        bus_pattern = self.guidance_params.get("bus_pattern", {})
        # print("Generation pattern:", generation_pattern)
        # print("load pattern:", load_pattern)
        # print("renewable pattern:", renewable_pattern)

        
        # If no preferences specified, return neutral bias
        if not (generation_pattern or load_pattern or renewable_pattern):
            return 0.0
        
        # Build parameter mapping from param_names
        # Expected format: 'gen_{id}_p', 'load_{id}_p', 'renewable_{id}_p', 'storage_{id}_p'
        param_map = self._parse_parameter_names(param_names)
        
        # Compute weighted squared deviations from preferred ranges
        total_deviation = 0.0
        num_guided_params = 0
        
        # Normalize generation_pattern keys and map bus IDs -> generator IDs.
        # Accept keys in several forms: (bus_id, 'p'/'q'), list, or string like "(0,'p')" or "0_p".
        import ast

        def _parse_pattern_key(k):
            if isinstance(k, (tuple, list)) and len(k) >= 2:
                return int(k[0]), str(k[1])
            if isinstance(k, str):
                s = k.strip()
                # try literal eval for formats like "(0,'p')"
                try:
                    val = ast.literal_eval(s)
                    if isinstance(val, (tuple, list)) and len(val) >= 2:
                        return int(val[0]), str(val[1])
                except Exception:
                    pass

                # try common separators
                for sep in ('_', ',', ' '):
                    if sep in s:
                        parts = [p.strip().strip("'\"") for p in s.split(sep) if p.strip()]
                        if len(parts) >= 2:
                            try:
                                return int(parts[0]), parts[1]
                            except Exception:
                                continue
            raise ValueError(f"Cannot parse generation_pattern key: {k}")

        def _bus_to_component_ids(state,type, bus_id):
            # Try to discover generator objects on the provided PowerGridState
            gen_ids = []
            gens = getattr(state, type, None) 
            if gens is None:
                return [bus_id]
            for i, gen in enumerate(gens):
                bid = getattr(gen, 'bus_id', None) or getattr(gen, 'bus', None) or getattr(gen, 'busnum', None)
                try:
                    if bid == bus_id:
                        gid = getattr(gen, 'id', None)
                        if gid is None:
                            gid = i
                        gen_ids.append(gid)
                except Exception:
                    continue
            return gen_ids if gen_ids else [bus_id]


        #Turning bus ids into component idss
        gen_pattern_by_gen = {}
        load_pattern_by_load = {}
        renewable_pattern_by_ren = {}
        storage_pattern_by_stor = {}

        for key, bounds in generation_pattern.items():
            try:
                bus_id, pq = _parse_pattern_key(key)
            except Exception:
                continue
            for gen_id in _bus_to_component_ids(self.state,"generators", bus_id):
                try:
                    gen_pattern_by_gen[(int(gen_id), str(pq))] = tuple(bounds)
                except Exception:
                    continue

        for key, bounds in load_pattern.items():
            try:
                bus_id, pq = _parse_pattern_key(key)
            except Exception:
                continue
            for load_id in _bus_to_component_ids(self.state,"loads", bus_id):
                try:
                    load_pattern_by_load[(int(load_id), str(pq))] = tuple(bounds)
                except Exception:
                    continue

        for key, bounds in renewable_pattern.items():
            try:
                bus_id, pq = _parse_pattern_key(key)
            except Exception:
                continue
            for ren_id in _bus_to_component_ids(self.state,"renewables", bus_id):
                try:
                    renewable_pattern_by_ren[(int(ren_id), str(pq))] = tuple(bounds)
                except Exception:
                    continue

        for key, bounds in storage_pattern.items():
            try:
                bus_id, pq = _parse_pattern_key(key)
            except Exception:
                continue
            for stor_id in _bus_to_component_ids(self.state,"storages", bus_id):
                try:
                    storage_pattern_by_stor[(int(stor_id), str(pq))] = tuple(bounds)
                except Exception:
                    continue

        total_score = 0
        # Process generators using normalized gen_pattern_by_gen
        for idx, (gen_id, PQ) in param_map['generators'].items():
            if (gen_id, PQ) in gen_pattern_by_gen:
                min_val, max_val = gen_pattern_by_gen[(gen_id, PQ)]
                x_val = x[idx] 
                
                #Gaussian bias
                # # Compute target (center of range) and tolerance (width/2)
                # x_target = (min_val + max_val) / 2.0
                # sigma = (max_val - min_val) / 2.0

                # # Penalize if outside range; neutral if inside
                # if x_val < min_val:
                #     deviation = ((x_val - min_val) / (sigma)) ** 2
                #     total_deviation += deviation
                # elif x_val > max_val:
                #     deviation = ((x_val - max_val) / (sigma)) ** 2
                #     total_deviation += deviation
                # else:
                #     # Inside preferred range - small penalty based on distance from center
                #     deviation = 0.1 * ((x_val - x_target) / (sigma + 1e-12)) ** 2
                #     total_deviation += deviation

                # num_guided_params += 1

                #Sigmoid bias
                width = max_val - min_val
                if x_val < min_val:
                    distance = min_val - x_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                elif x_val > max_val:
                    distance = x_val - max_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                else:
                    score = 1.0  # Full score inside range
                
                total_score += score
                num_guided_params += 1

        # Process loads
        for idx, (load_id, PQ) in param_map['loads'].items():
            if (load_id,PQ) in load_pattern_by_load:
                min_val, max_val = load_pattern_by_load[(load_id, PQ)]
                x_val = x[idx]
                
                # x_target = (min_val + max_val) / 2.0
                # sigma = (max_val - min_val) / 2.0
                
                # if x_val < min_val:
                #     deviation = ((x_val - min_val) / sigma) ** 2
                #     total_deviation += deviation
                # elif x_val > max_val:
                #     deviation = ((x_val - max_val) / sigma) ** 2
                #     total_deviation += deviation
                # else:
                #     deviation = 0.1 * ((x_val - x_target) / sigma) ** 2
                #     total_deviation += deviation
                
                # num_guided_params += 1

                #Sigmoid bias
                width = max_val - min_val
                if x_val < min_val:
                    distance = min_val - x_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                elif x_val > max_val:
                    distance = x_val - max_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                else:
                    score = 1.0  # Full score inside range
                
                total_score += score
                num_guided_params += 1

        
        # Process renewables
        for idx, (ren_id) in param_map['renewables'].items():
            if ren_id in renewable_pattern_by_ren:
                min_val, max_val = renewable_pattern_by_ren[ren_id]
                x_val = x[idx]
                
                # x_target = (min_val + max_val) / 2.0
                # sigma = (max_val - min_val) / 2.0
                
                # if x_val < min_val:
                #     deviation = ((x_val - min_val) / sigma) ** 2
                #     total_deviation += deviation
                # elif x_val > max_val:
                #     deviation = ((x_val - max_val) / sigma) ** 2
                #     total_deviation += deviation
                # else:
                #     deviation = 0.1 * ((x_val - x_target) / sigma) ** 2
                #     total_deviation += deviation
                
                # num_guided_params += 1

                width = max_val - min_val
                if x_val < min_val:
                    distance = min_val - x_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                elif x_val > max_val:
                    distance = x_val - max_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                else:
                    score = 1.0  # Full score inside range
                
                total_score += score
                num_guided_params += 1

                

        
        # Process storages
        for idx, (stor_id) in param_map['storages'].items():
            if stor_id in storage_pattern_by_stor:
                min_val, max_val = storage_pattern_by_stor[stor_id]
                x_val = x[idx]
                
                # x_target = (min_val + max_val) / 2.0
                # sigma = (max_val - min_val) / 2.0
                
                # if x_val < min_val:
                #     deviation = ((x_val - min_val) / sigma) ** 2
                #     total_deviation += deviation
                # elif x_val > max_val:
                #     deviation = ((x_val - max_val) / sigma) ** 2
                #     total_deviation += deviation
                # else:
                #     deviation = 0.1 * ((x_val - x_target) / sigma) ** 2
                #     total_deviation += deviation
                
                # num_guided_params += 1


                width = max_val - min_val
                if x_val < min_val:
                    distance = min_val - x_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                elif x_val > max_val:
                    distance = x_val - max_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                else:
                    score = 1.0  # Full score inside range
                
                total_score += score
                num_guided_params += 1

        # Process bus voltages
        for idx, (bus_id) in param_map['bus'].items():
            if bus_id in bus_pattern:
                min_val, max_val = bus_pattern[bus_id]
                x_val = x[idx]
                
                # x_target = (min_val + max_val) / 2.0
                # sigma = (max_val - min_val) / 2.0
                
                # if x_val < min_val:
                #     deviation = ((x_val - min_val) / sigma) ** 2
                #     total_deviation += deviation
                # elif x_val > max_val:
                #     deviation = ((x_val - max_val) / sigma) ** 2
                #     total_deviation += deviation
                # else:
                #     deviation = 0.1 * ((x_val - x_target) / sigma) ** 2
                #     total_deviation += deviation
                
                # num_guided_params += 1

                width = max_val - min_val
                if x_val < min_val:
                    distance = min_val - x_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                elif x_val > max_val:
                    distance = x_val - max_val
                    score = 1.0 / (1.0 + np.exp(distance / (0.1 * width)))
                else:
                    score = 1.0  # Full score inside range
                
                total_score += score
                num_guided_params += 1

        # Compute Gaussian bias
        # If no parameters are guided, return 0 (neutral)
        if num_guided_params == 0:
            return 0.0
        
        # Normalize by number of guided parameters
        avg_deviation = total_deviation / num_guided_params
        
        # Return Gaussian bias: exp(-deviation)
        # Values inside preferred ranges → low deviation → bias close to 1
        # Values outside preferred ranges → high deviation → bias close to 0
        # We subtract 1 so that perfect match gives 0, and deviations give negative values
        #print("Average Deviation:", avg_deviation)
        #bias = np.exp(-avg_deviation) - 1
        bias = (total_score/num_guided_params) - 1 if num_guided_params > 0 else 0
        return bias
    
    def _parse_parameter_names(self, param_names: List[str]) -> Dict[str, Dict[int, Tuple[int, str]]]:
        """
        Parse parameter names to build mapping from indices to semantics.
        
        Expected parameter name formats:
        - 'gen_{id}_p_{region}' or 'gen_{id}_p' for generators
        - 'load_{id}_p_{region}' or 'load_{id}_p' for loads
        - 'renewable_{id}_p_{region}' or 'renewable_{id}_p' for renewables
        - 'storage_{id}_p_{region}' or 'storage_{id}_p' for storage
        
        Args:
            param_names: List of parameter names
            
        Returns:
            Dictionary mapping parameter types to {index: (component_id, region)}
        """
        mapping = {
            'generators': {},  # {idx: (gen_id, region)}
            'loads': {},       # {idx: (load_id, region)}
            'renewables': {},  # {idx: (ren_id, region)}
            'storages': {},     # {idx: (storage_id, region)}
            'bus': {}          # {idx: (bus_id)}
        }
        
        for idx, name in enumerate(param_names):
            parts = name.split('_')
            
            if len(parts) < 3:
                continue  # Invalid format
            
            param_PQ = parts[0] # P, Q
            param_type = parts[1]  # 'gen', 'load', 'renewable', 'storage','bus'
            
            try:
                component_id = int(parts[2])
            except ValueError:
                continue  # Invalid ID
            
            
            # Map to appropriate category
            if param_type == 'gen':
                mapping['generators'][idx] = (component_id, param_PQ)
            elif param_type == 'load':
                mapping['loads'][idx] = (component_id, param_PQ)
            elif param_type == 'renewable':
                mapping['renewables'][idx] = (component_id)
            elif param_type == 'storage':
                mapping['storages'][idx] = (component_id)
            elif param_type == 'bus':
                mapping['bus'][idx] = (component_id)
        
        return mapping


class BayesianOptimizer:
    """
    Standard Bayesian Optimization without cognitive guidance.
    
    This serves as a baseline for comparison.
    """
    
    def __init__(self, config: BayesianOptimizerConfig):
        """
        Initialize Bayesian Optimizer.
        
        Args:
            config: Optimizer configuration
        """
        self.config = config
        self.gp_model = GaussianProcessModel(config)
        self.acq_func_type = config.acquisition_function
        self.exploration_weight = config.exploration_weight
        
        # Optimization history
        self.X_history = []
        self.y_history = []
        self.best_value = -np.inf
        self.best_x = None
    
    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Update GP model with new observations.
        
        Args:
            X: Observed inputs (n x d)
            y: Observed outputs (n,)
        """
        self.gp_model.fit(X, y)
        
        # Update history
        for i in range(len(y)):
            self.X_history.append(X[i])
            self.y_history.append(y[i])
            
            if y[i] > self.best_value:
                self.best_value = y[i]
                self.best_x = X[i].copy()
    
    def acquisition_function(self, x: np.ndarray) -> float:
        """
        Evaluate acquisition function at point x.
        
        Args:
            x: Point to evaluate
            
        Returns:
            Acquisition value (higher = more promising)
        """
        # Predict with GP
        x_reshaped = x.reshape(1, -1)
        mu, sigma2 = self.gp_model.predict(x_reshaped)
        mu = mu[0]
        sigma = np.sqrt(sigma2[0])
        
        # Compute acquisition
        if self.acq_func_type == 'ucb': 
            return AcquisitionFunction.ucb(
                np.array([mu]),
                np.array([sigma]),
                self.exploration_weight
            )[0]
        
        elif self.acq_func_type == 'ei':
            return AcquisitionFunction.ei(
                np.array([mu]),
                np.array([sigma]),
                self.best_value
            )[0]
        
        elif self.acq_func_type == 'pi':
            return AcquisitionFunction.pi(
                np.array([mu]),
                np.array([sigma]),
                self.best_value
            )[0]
        
        return mu + self.exploration_weight * sigma # Default to UCB
    


class CognitiveGuidedBO(BayesianOptimizer):
    """
    Cognitive-Guided Bayesian Optimization (CGBO).
    
    This implements the core innovation of the paper:
    α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ_t * C_t(x))
    
    where C_t(x) is the cognitive guidance function from the agent.
    """
    
    def __init__(
        self,
        config: BayesianOptimizerConfig,
        cognitive_guidance_weight: float = 1.0
    ):
        """
        Initialize Cognitive-Guided BO.
        
        Args:
            config: Optimizer configuration
            cognitive_guidance_weight: Initial λ_t value
        """
        super().__init__(config)
        self.cognitive_guidance_weight = cognitive_guidance_weight
        self.cognitive_prior = None
        self.param_names = []

        # Transient Stability Analysis using Python-PSAT
        ts_cfg = TransientStabilityConfig()

        # Optional transient stability checker (MATLAB/PSAT)
        self.transient_checker = None
        if ts_cfg.enabled:
            self.transient_checker = PSATTransientStabilityChecker(
                ts_cfg,
                result_root= ts_cfg.result_root,
                verbose= SystemConfig.verbose,
            )
    
    def set_cognitive_prior(
        self,
        prior: CognitivePrior,
        param_names: List[str]
    ) -> None:
        """
        Set cognitive prior from agent.
        
        Args:
            prior: Cognitive prior object
            param_names: Parameter names for interpretation
        """
        self.cognitive_prior = prior
        self.param_names = param_names
    
    def update_cognitive_weight(self, new_weight: float) -> None:
        """Update λ_t parameter"""
        self.cognitive_guidance_weight = new_weight
    
    def acquisition_function(self, x: np.ndarray) -> float:
        """
        Cognitive-guided acquisition function.
        
        α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ_t * C_t(x))
        
        Args:
            x: Point to evaluate
            
        Returns:
            Acquisition value
        """
        # Standard acquisition
        base_acq = super().acquisition_function(x)
        
        # Add cognitive guidance
        if self.cognitive_prior is not None and self.cognitive_guidance_weight > 0:
            cognitive_bias = self.cognitive_prior.evaluate(x, self.param_names)
            guided_acq = base_acq * (1 + self.cognitive_guidance_weight * cognitive_bias)
            #print("guided_acq:", guided_acq)
            return guided_acq
        
        return base_acq
    
    def optimize_acquisition(
        self,
        bounds: List[Tuple[float, float]],
        best_acq: Optional[float] = None,
        param_names: Optional[List[str]] = None,
        base_state: PowerGridState = None,
        optimization_history: List[Tuple[np.ndarray, float]] = [],
        simulator: Optional[PowerGridSimulatorPYPOWER] = None,
    ) -> Tuple[np.ndarray, float, List[Tuple[np.ndarray, float]]]:
        """
        Optimize acquisition function to find next evaluation point.
        Uses bayes_opt BayesianOptimization for efficient global optimization.
        
        Args:
            bounds: Parameter bounds [(min, max), ...]
            n_restarts: Number of random restarts (not used with bayes_opt)
            best_acq: Best acquisition value so far
            param_names: Parameter names for BayesianOptimization
            
        Returns:
            Tuple of (next point to evaluate, acquisition value)
        """
        # # OLD APPROACH - scipy minimize with random restarts
        # if n_restarts is None:
        #     n_restarts = self.config.optimize_acq_restarts
        
        # dim = len(bounds)
        # best_x = None
        # print("Bounds:", bounds)
        # for _ in range(self.config.):
        #     # Random starting point
        #     x0 = np.array([np.random.uniform(low, high) for low, high in bounds])
            
        #     best_x = x0 if best_x is None else best_x
        #     # Minimize negative acquisition (maximize acquisition)
        #     result = minimize(
        #         lambda x: -self.acquisition_function(x),
        #         x0,
        #         bounds=bounds,
        #         method='L-BFGS-B'
        #     )
        
        #     if result.fun < best_acq:
        #         best_acq = result.fun
        #         best_x = result.x
        
        # return best_x, best_acq
        
        # NEW APPROACH - BayesianOptimization from bayes_opt library (best_acq here is best obj)
        if best_acq is None:
            best_acq = -np.inf

        # Convert bounds list to dict expected by BayesianOptimization
        pbounds = {name: tuple(bounds[i]) for i, name in enumerate(param_names)}
        
        self.optimization_history = optimization_history
        # Define objective function with cognitive guidance integration
        def bayesian_obj_function(**params) -> float:
            x = np.array([params[name] for name in param_names], dtype=float)

            # Reconstruct new state from x
            import copy
            current_state = copy.deepcopy(base_state)
            load_pf = []
            current_state.from_vector(x)

            #enforce power balance
            _enforce_power_balance(current_state)
            
            #Evaluate using orchestrator's simulator instance
            objective_value, pf_result, security_result = simulator.evaluate(current_state)

            # if self.transient_checker is not None:
            #     #print("Evaluating transient stability for candidate...")
            #     transient_outcome = self.transient_checker.evaluate_candidate(
            #         x_next=x,
            #         state_template=base_state,
            #         param_names=param_names,
            #         iteration=0,
            #     )
            #     if not transient_outcome.passed:
            #         objective_value = -1e9

            #objective_value = simulator.evaluate_objective(current_state)

            print(f"Objective value: {objective_value:.4f}")
            # Update optimization history
            self.optimization_history.append((x.copy(), objective_value))

            # Apply cognitive guidance weight to guide optimization
            if self.cognitive_prior is not None and self.cognitive_guidance_weight > 0:
                cognitive_bias = self.cognitive_prior.evaluate(x, param_names)
                # Integrate cognitive guidance: α_CGBO(x) = objective_value * (1 + λ_t * C_t(x))
                guided_obj = objective_value * (1 + self.cognitive_guidance_weight * cognitive_bias)
                return guided_obj

            return objective_value
        
        self.security_checker = N1SecurityCheckerPYPOWER(SimulatorConfig())
        contingencies = create_contingency_list(base_state)
        def constraint_function(**params) -> bool:
            x = np.array([params[name] for name in param_names], dtype=float)

            import copy
            current_state = copy.deepcopy(base_state)
            load_pf = []
            current_state.from_vector(x)
            security_result = self.security_checker.assess_security(current_state, contingencies)
            if not security_result.is_secure:
                return -1e9
            
            # if self.transient_checker is not None:
            #     transient_outcome = self.transient_checker.evaluate_candidate(
            #         x_next=x,
            #         state_template=base_state,
            #         param_names=param_names,
            #         iteration=0,
            #     )

            # if not transient_outcome.passed:
            #     return -1e9
            
            if security_result.is_secure:# and transient_outcome.passed:
                return 1
        
        # Create and run BayesianOptimization
        bo = BayesianOptimization(
            f=bayesian_obj_function,
            pbounds=pbounds,
            #constraint= NonlinearConstraint(constraint_function, 0, 3),
            verbose=0,
            random_state=42,
        )
        
        # Maximize acquisition function
        bo.maximize(init_points=0, n_iter=self.config.optimize_acq_restarts)
        
        # Extract best result
        best_params = bo.max['params']
        best_target = bo.max['target']
        
        x_next = np.array([best_params[name] for name in param_names], dtype=float)
        obj_next = best_target

        # # Update best acquisition if improved
        # if obj_next > best_acq:
        #     best_acq = obj_next

        return x_next, best_target, self.optimization_history
    
    def get_gp_model(self) -> GaussianProcessModel:
        """Return GP model for agent analysis"""
        return self.gp_model
    
    def get_optimization_history(self) -> List[Tuple[np.ndarray, float]]:
        """Return optimization history"""
        return list(zip(self.X_history, self.y_history))


class InfiniteGPBO(BayesianOptimizer):
    """
    Bayesian Optimization with Infinite-GP Surrogate Model and Sequential Spatial Dirichlet Process.
    
    This class extends BayesianOptimizer to use the Infinite-GP model with SDP
    instead of the standard GP. It supports both traditional acquisition functions
    (UCB, EI, PI) and Thompson Sampling with the mixture model.
    
    Key Features:
    - Sequential Spatial Dirichlet Process for infinite mixture of GP surfaces
    - Gibbs sampling for posterior inference with O(B·L·n²) complexity
    - Model uncertainty quantification beyond value uncertainty
    - Efficient Thompson Sampling through mixture model sampling
    - Compatible with cognitive guidance (via CognitiveGuidedInfiniteGPBO)
    
    Mathematical Foundation:
    - Mixture model: y(x) ~ ∑_l w_l(x) N(ξ_l(x), τ²)
    - Spatial stick-breaking: v_l(x) = 1/(1 + φ_l·||x||²)
    - Posterior inference: Gibbs sampling over z, ξ, φ, ν, τ²
    - Prediction: μ(x) = ∑_l w_l(x) E[ξ_l(x)|D]
    """
    
    def __init__(
        self,
        config: BayesianOptimizerConfig,
        input_dim: int,
        sdp_config: Optional[SequentialSpatialDirichletProcessConfig] = None,
        use_thompson_sampling: bool = False
    ):
        """
        Initialize Infinite-GP Bayesian Optimizer.
        
        Args:
            config: Bayesian optimizer configuration
            input_dim: Dimensionality of input space
            sdp_config: Optional SDP configuration
            use_thompson_sampling: Whether to use Thompson Sampling instead of UCB/EI/PI
        """
        # Initialize parent (creates standard GP model)
        super().__init__(config)
        
        self.input_dim = input_dim
        self.use_thompson_sampling = use_thompson_sampling
        
        # Initialize Infinite-GP model (replacing standard GP)
        self.infinite_gp = InfiniteGPModel(config, input_dim, sdp_config)
        
        # Thompson Sampling sampler
        if use_thompson_sampling:
            self.ts_sampler = InfiniteGPThompsonSampling(config, input_dim, sdp_config)
        else:
            self.ts_sampler = None
        
        # Store SDP config
        self.sdp_config = sdp_config if sdp_config else SequentialSpatialDirichletProcessConfig(
            kernel_lengthscale=config.kernel_lengthscale,
            kernel_variance=config.kernel_variance,
            kernel_type=config.kernel_type
        )
    
    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Update Infinite-GP model with new observations.
        
        Args:
            X: Observed inputs (n x d)
            y: Observed outputs (n,)
        """
        # Fit Infinite-GP model
        self.infinite_gp.fit(X, y)
        
        # Update Thompson Sampling if enabled
        if self.ts_sampler is not None:
            self.ts_sampler.update(X, y)
        
        # Update history
        for i in range(len(y)):
            self.X_history.append(X[i])
            self.y_history.append(y[i])
            
            if y[i] > self.best_value:
                self.best_value = y[i]
                self.best_x = X[i].copy()
    
    def acquisition_function(self, x: np.ndarray) -> float:
        """
        Evaluate acquisition function using Infinite-GP predictions.
        
        Args:
            x: Point to evaluate
            
        Returns:
            Acquisition value (higher = more promising)
        """
        # Predict with Infinite-GP
        x_reshaped = x.reshape(1, -1)
        mu, sigma2 = self.infinite_gp.predict(x_reshaped)
        mu = mu[0]
        sigma = np.sqrt(sigma2[0])
        
        # Compute acquisition
        if self.acq_func_type == 'ucb':
            return AcquisitionFunction.ucb(
                np.array([mu]),
                np.array([sigma]),
                self.exploration_weight
            )[0]
        
        elif self.acq_func_type == 'ei':
            return AcquisitionFunction.ei(
                np.array([mu]),
                np.array([sigma]),
                self.best_value
            )[0]
        
        elif self.acq_func_type == 'pi':
            return AcquisitionFunction.pi(
                np.array([mu]),
                np.array([sigma]),
                self.best_value
            )[0]
        
        return mu + self.exploration_weight * sigma
    
    
    def get_infinite_gp_model(self) -> InfiniteGPModel:
        """Return the Infinite-GP model."""
        return self.infinite_gp
    
    def get_posterior_samples(self, X: np.ndarray, n_samples: int = 10) -> np.ndarray:
        """
        Get posterior function samples at given points.
        
        Args:
            X: Points to evaluate
            n_samples: Number of posterior samples
            
        Returns:
            Function samples of shape (n_samples, len(X))
        """
        return self.infinite_gp.sample_function(X, n_samples)


class CognitiveGuidedInfiniteGPBO(InfiniteGPBO):
    """
    Cognitive-Guided Bayesian Optimization with Infinite-GP and Thompson Sampling.
    
    Combines:
    1. Infinite-GP surrogate with Sequential Spatial Dirichlet Process
    2. Thompson Sampling for natural exploration-exploitation balance
    3. Cognitive guidance from LLM-based agent
    
    Acquisition function with cognitive guidance:
    - Standard mode: α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ_t * C_t(x))
    - Thompson Sampling mode: x* = argmax [f̃(x) * (1 + λ_t * C_t(x))]
      where f̃ is sampled from the mixture posterior
    """
    
    def __init__(
        self,
        config: BayesianOptimizerConfig,
        input_dim: int,
        sdp_config: Optional[SequentialSpatialDirichletProcessConfig] = None,
        use_thompson_sampling: bool = True,
        cognitive_guidance_weight: float = 1.0
    ):
        """
        Initialize Cognitive-Guided Infinite-GP BO.
        
        Args:
            config: Bayesian optimizer configuration
            input_dim: Dimensionality of input space
            sdp_config: Optional SDP configuration
            use_thompson_sampling: Whether to use Thompson Sampling
            cognitive_guidance_weight: Initial λ_t value
        """
        super().__init__(config, input_dim, sdp_config, use_thompson_sampling)
        
        self.cognitive_guidance_weight = cognitive_guidance_weight
        self.cognitive_prior = None
        self.param_names = []
    
    def set_cognitive_prior(
        self,
        prior: CognitivePrior,
        param_names: List[str]
    ) -> None:
        """
        Set cognitive prior from agent.
        
        Args:
            prior: Cognitive prior object
            param_names: Parameter names for interpretation
        """
        
        self.cognitive_prior = prior
        self.param_names = param_names
    
    def update_cognitive_weight(self, new_weight: float) -> None:
        """Update λ_t parameter."""
        self.cognitive_guidance_weight = new_weight
    
    def acquisition_function(self, x: np.ndarray) -> float:
        """
        Cognitive-guided acquisition function with Infinite-GP.
        
        α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ_t * C_t(x))
        
        Args:
            x: Point to evaluate
            
        Returns:

            Acquisition value
        """
        # Base acquisition from Infinite-GP
        base_acq = super().acquisition_function(x)
        
        # Add cognitive guidance
        if self.cognitive_prior is not None and self.cognitive_guidance_weight > 0:
            cognitive_bias = self.cognitive_prior.evaluate(x, self.param_names)
            guided_acq = base_acq * (1 + self.cognitive_guidance_weight * cognitive_bias)
            return guided_acq
        
        return base_acq
    
    def optimize_acquisition(
        self,
        bounds: List[Tuple[float, float]],
        n_restarts: Optional[int] = None,
        best_acq: Optional[float] = None,
        param_names: Optional[List[str]] = None,
        base_state: PowerGridState = None,
        optimization_history: List[Tuple[np.ndarray, float]] = [],
        simulator: Optional[PowerGridSimulatorPYPOWER] = None,
    ) -> Tuple[np.ndarray, float, List[Tuple[np.ndarray, float]]]:
        """
        Optimize acquisition with cognitive guidance.
        Uses bayes_opt BayesianOptimization with cognitive guidance integration.
        
        For Thompson Sampling: x* = argmax [f̃(x) * (1 + λ_t * C_t(x))]
        where f̃ is sampled from the SDP mixture model
        
        For standard acquisition: α_CGBO(x) = (μ(x) + β*σ(x)) * (1 + λ_t * C_t(x))
        
        Args:
            bounds: Parameter bounds [(min, max), ...]
            n_restarts: Number of random restarts (not used with bayes_opt)
            best_acq: Best acquisition value so far
            param_names: Parameter names for BayesianOptimization
            
        Returns:
            Tuple of (next point to evaluate, acquisition value)
        """
        # # OLD APPROACH - scipy minimize with random restarts for Thompson Sampling
        # if n_restarts is None:
        #     n_restarts = self.config.optimize_acq_restarts
        # 
        # if self.use_thompson_sampling and self.ts_sampler is not None:
        #     # Cognitive-guided Thompson Sampling with SDP mixture
        #     def cognitive_ts_objective(x: np.ndarray) -> float:
        #         """Sample from mixture and apply cognitive guidance"""
        #         x = x.reshape(-1)
        #         
        #         # Sample from mixture model
        #         w = self.infinite_gp.sdp.compute_mixture_weights(x)
        #         surface_idx = np.random.choice(self.infinite_gp.sdp.n_max_surfaces, p=w)
        #         
        #         idx_l = (self.infinite_gp.sdp.surface_assignments == surface_idx)
        #         n_l = np.sum(idx_l)
        #         
        #         if n_l == 0:
        #             f_tilde = np.random.randn() * np.sqrt(self.infinite_gp.sdp.variance)
        #         else:
        #             X_l = self.infinite_gp.X_train[idx_l]
        #             xi_l = self.infinite_gp.sdp.xi_surfaces[surface_idx, idx_l]
        #             
        #             K_ll = self.infinite_gp.sdp.compute_kernel_matrix(X_l, X_l)
        #             K_ll += self.infinite_gp.sdp.tau_sq * np.eye(n_l)
        #             
        #             k_star = np.array([self.infinite_gp.sdp.kernel(x, x_l) for x_l in X_l])
        #             k_star_star = self.infinite_gp.sdp.kernel(x, x)
        #             
        #             try:
        #                 L = np.linalg.cholesky(K_ll + 1e-6 * np.eye(n_l))
        #                 alpha = np.linalg.solve(L.T, np.linalg.solve(L, xi_l))
        #                 mean = k_star @ alpha
        #                 
        #                 v = np.linalg.solve(L, k_star)
        #                 var = k_star_star - v @ v
        #                 var = max(var, 1e-6)
        #                 
        #                 f_tilde = mean + np.sqrt(var) * np.random.randn()
        #             except np.linalg.LinAlgError:
        #                 f_tilde = np.random.randn() * np.sqrt(self.infinite_gp.sdp.variance)
        #         
        #         # Apply cognitive guidance
        #         if self.cognitive_prior is not None and self.cognitive_guidance_weight > 0:
        #             cognitive_bias = self.cognitive_prior.evaluate(x, self.param_names)
        #             return f_tilde * (1 + self.cognitive_guidance_weight * cognitive_bias)
        #         return f_tilde
        #     
        #     # Optimize cognitive-guided Thompson sampled function
        #     best_x = None
        #     
        #     for _ in range(n_restarts):
        #         x0 = np.array([np.random.uniform(low, high) for low, high in bounds])
        #         
        #         result = minimize(
        #             lambda x: -cognitive_ts_objective(x),
        #             x0,
        #             bounds=bounds,
        #             method='L-BFGS-B'
        #         )
        #         
        #         if -result.fun > best_acq:
        #             best_acq = -result.fun
        #             best_x = result.x
        #     
        #     return best_x, best_acq
        # else:
        #     # Standard cognitive-guided acquisition optimization
        #     best_x = None
        #     
        #     for _ in range(n_restarts):
        #         x0 = np.array([np.random.uniform(low, high) for low, high in bounds])
        #         
        #         result = minimize(
        #             lambda x: -self.acquisition_function(x),
        #             x0,
        #             bounds=bounds,
        #             method='L-BFGS-B'
        #         )
        #         
        #         if -result.fun > best_acq:
        #             best_acq = -result.fun
        #             best_x = result.x
        #     
        #     return best_x, best_acq
        
        # NEW APPROACH - BayesianOptimization with cognitive guidance (best_acq here is best obj)
        if best_acq is None:
            best_acq = -np.inf
            
        # Generate parameter names if not provided
        if param_names is None:
            param_names = [f"x{i}" for i in range(len(bounds))]
        
        # Convert bounds list to dict expected by BayesianOptimization
        pbounds = {name: tuple(bounds[i]) for i, name in enumerate(param_names)}
        
        self.optimization_history = optimization_history
         # Define objective function with cognitive guidance integration
        def bayesian_obj_function(**params) -> float:
            x = np.array([params[name] for name in param_names], dtype=float)

            #Reconstruct new state from x
            import copy
            current_state = copy.deepcopy(base_state)
            current_state.from_vector(x)
            


             #enforce power balance
            _enforce_power_balance(current_state)
            
            # Evaluate using orchestrator's simulator instance
            objective_value, pf_result, security_result = simulator.evaluate(current_state)

            # Update optimization history
            self.optimization_history.append((x.copy(), objective_value))

            # # Apply cognitive guidance weight to guide optimization
            # if self.cognitive_prior is not None and self.cognitive_guidance_weight > 0:
            #     cognitive_bias = self.cognitive_prior.evaluate(x, param_names)
            #     # Integrate cognitive guidance: α_CGBO(x) = α(x) * (1 + λ_t * C_t(x))
            #     guided_obj = objective_value * (1 + self.cognitive_guidance_weight * cognitive_bias)
            #     return -guided_obj
            return objective_value
            
            
        # Create and run BayesianOptimization
        bo = BayesianOptimization(
            f=bayesian_obj_function,
            pbounds=pbounds,
            random_state=42,
        )
        
        # Maximize cognitive-guided acquisition function
        bo.maximize(init_points=0, n_iter=self.config.optimize_acq_restarts)
        
        # Extract best result
        best_params = bo.max['params']
        best_target = bo.max['target']
        
        x_next = np.array([best_params[name] for name in param_names], dtype=float)
        best_acq = best_target
        
        # # Update best acquisition if improved
        # if obj_next > best_acq:
        #     best_acq = obj_next
        
        
        return x_next, best_acq, self.optimization_history
    
    def get_infinite_gp_model(self) -> InfiniteGPModel:
        """Return Infinite-GP model for analysis."""
        return self.infinite_gp
    
    def get_optimization_history(self) -> List[Tuple[np.ndarray, float]]:
        """Return optimization history."""
        return list(zip(self.X_history, self.y_history))


def _enforce_power_balance(state: PowerGridState, tol: float = 1e-3) -> None:
        """
        Adjust generator dispatch slightly to enforce active power balance
        (generation + renewables + storage_net ≈ load).

        This adjusts generators proportionally within their available headroom.
        """
        # Compute totals
        total_gen = state.get_total_generation()
        total_load = state.get_total_load()
        total_ren = state.get_total_renewable()
        storage_net = sum(s.get_net_power() for s in state.storages)

        imbalance = (total_gen + total_ren + storage_net) - total_load

        if abs(imbalance) <= tol:
            return


        q_supply = 0
        q_demand = 0
        for gen in state.generators:
            q_supply += gen.q_gen
        for ren in state.renewables:
            q_supply += ren.q_output
        for load in state.loads:
            q_demand += load.q_load
        
        q_imbalance = q_supply - q_demand*1.08
        q_frac = []

        for gen in state.generators:
            q_frac.append(gen.q_gen / q_supply)
        
        for gen in state.generators:
            gen.q_gen = gen.q_gen - q_imbalance * q_frac[gen.id]

        # # Try to correct imbalance by adjusting generators proportionally
        # # Enforcing P imbalances
        if SystemConfig.grid_line == "Horizontal":
            movable_gen_bus = [30,31,33,32,35,34]
        if SystemConfig.grid_line == "Vertical":
            movable_gen_bus = [30,31,32,33,34,35,37]
        if SystemConfig.grid_line == 'Horizontal_118':
            #movable_gen_bus = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24,25,26,27,28,29,30,31,32,33,34,35,36,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,63,112,116]
            movable_gen_bus = [23, 37, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115]
        # Try to correct imbalance by adjusting generators proportionally
        # Enforcing P imbalances
        movable_gen = [g for g in state.generators if g.bus_id in movable_gen_bus]
        total_movable = sum(g.p_gen for g in state.generators if g.bus_id in movable_gen_bus)
        if imbalance > 0:
            # actually negative numbers; compute reducible headroom
            reducible = [g.p_gen - g.p_min for g in state.generators if g.bus_id in movable_gen_bus]
            total_reducible = sum(reducible)
            if total_reducible <= 0:
                return
            for i, g in enumerate(movable_gen) :
                    #frac = g.p_gen/total_gen
                    frac = g.p_gen/total_movable
                    #frac = reducible[i] / total_reducible if total_reducible > 0 else 0
                    change = frac * imbalance
                    g.p_gen = max(g.p_min, g.p_gen - change)
        else:
            # too little generation -> increase generators where possible
            increase = -imbalance
            headroom = [g.p_max - g.p_gen for g in state.generators if g.bus_id in movable_gen_bus]
            total_headroom = sum(headroom)
            if total_headroom <= 0:
                return
            for i, g in enumerate(movable_gen) :
                #frac = g.p_gen/total_gen
                frac = g.p_gen/total_movable
                #frac = headroom[i] / total_headroom if total_headroom > 0 else 0
                change = frac * increase
                g.p_gen = min(g.p_max, g.p_gen + change)


        # # Scale all loads by a common factor so demand follows available supply.
        # target_total_load = max(0.0, total_gen + total_ren + storage_net)
        # if SystemConfig.grid_line == "Horizontal":
        #     movable_load = [0,1,2,3,4,7,8,13,14,15,16,17,20,24,25,26,27,28,29,38]
        # if SystemConfig.grid_line == "Vertical":
        #     movable_load = [0,1,2,3,4,6,7,8,17,24,29,36,38]

        # current_load = 0.0
        # for load in state.loads:
        #     if load.bus_id in   movable_load:
        #         current_load += load.p_load

        # if current_load <= tol:
        #     return
        # for load in state.loads:
        #     if load.bus_id in   movable_load:
        #         p_old = load.p_load
        #         q_old = load.q_load

        #         scale_p = p_old / current_load
        #         change = scale_p * imbalance

        #         p_new = max(0.0, p_old + change)
        #         load.p_load = p_new

        #         # Maintain constant power factor (constant Q/P) for this load.
        #         if abs(p_old) > 1e-12:
        #             load.q_load = q_old * (p_new / p_old)
        #         else:
        #             load.q_load = q_old

        # q_supply = 0
        # q_demand = 0
        # for gen in state.generators:
        #     q_supply += gen.q_gen
        # if state.renewables:
        #     for ren in state.renewables:
        #         q_supply += ren.q_output
        # for load in state.loads:
        #     q_demand += load.q_load
        
        # q_imbalance = q_supply - q_demand*1.08
        # q_frac = []

        # for gen in state.generators:
        #     q_frac.append(gen.q_gen / q_supply)
        
        # for gen in state.generators:
        #     gen.q_gen = max(gen.q_min, min(gen.q_gen - q_imbalance * q_frac[gen.id], gen.q_max))
                # load.p_load = max(0.0, load.p_load * scale)
                # load.q_load = load.q_load * scale

def _evaluate_objective(
    simulator: PowerGridSimulatorPYPOWER,
    x: np.ndarray,
    state: PowerGridState,
    optimization_history: List[Tuple[np.ndarray, float]],
) -> Tuple[float, List[Tuple[np.ndarray, float]]]:
    """
    Evaluate objective function (black-box simulation).
    
    This is the expensive operation that we want to minimize calls to.
    
    Args:
        x: Parameter vector
        state: Current grid state
        
    Returns:
        Objective function value
    """

    # Enforce approximate power balance to reduce infeasible base cases
    _enforce_power_balance(state)

    # Evaluate with provided simulator instance
    objective_value, pf_result, security_result = simulator.evaluate(state)

    # Track history
    optimization_history.append((x.copy(), objective_value))

    return objective_value, optimization_history
