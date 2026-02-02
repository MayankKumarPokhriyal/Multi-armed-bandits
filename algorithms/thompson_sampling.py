from .base import BanditAlgorithm
import numpy as np
from scipy.stats import beta


class ThompsonSampling(BanditAlgorithm):
    """Thompson Sampling algorithm using Beta priors for Bernoulli rewards."""
    
    def __init__(self, num_arms: int, alpha: float = 1.0, beta_param: float = 1.0, seed: int = None):
        """
        Initialize the Thompson Sampling algorithm.
        
        Args:
            num_arms: Number of arms in the bandit problem
            alpha: Alpha parameter for Beta prior (default: 1.0, uniform prior)
            beta_param: Beta parameter for Beta prior (default: 1.0, uniform prior)
            seed: Random seed for reproducibility (optional)
        """
        super().__init__(num_arms)
        self.alpha = alpha
        self.beta_param = beta_param
        self.successes = [0] * num_arms  # Number of successes (rewards = 1)
        self.failures = [0] * num_arms  # Number of failures (rewards = 0)
        self.rng = np.random.RandomState(seed)
    
    def select_arm(self) -> int:
        """
        Sample from Beta distribution for each arm and select the arm with highest sample.
        
        Returns:
            Index of the arm to pull
        """
        samples = []
        for i in range(self.num_arms):
            # Beta distribution parameters: alpha + successes, beta + failures
            a = self.alpha + self.successes[i]
            b = self.beta_param + self.failures[i]
            sample = beta.rvs(a, b, random_state=self.rng)
            samples.append(sample)
        
        # Select arm with highest sample
        max_sample = max(samples)
        best_arms = [i for i in range(self.num_arms) if samples[i] == max_sample]
        
        # If tie, select randomly
        return self.rng.choice(best_arms)
    
    def update(self, arm: int, reward: float):
        """
        Update the algorithm's internal state after pulling an arm.
        
        Args:
            arm: Index of the arm that was pulled
            reward: Reward received from pulling the arm (0 or 1 for Bernoulli)
        """
        super().update(arm, reward)
        
        # Update successes and failures for Beta distribution
        if reward == 1:
            self.successes[arm] += 1
        else:
            self.failures[arm] += 1
    
    def reset(self):
        """Reset the algorithm's state."""
        super().reset()
        self.successes = [0] * self.num_arms
        self.failures = [0] * self.num_arms
    
    def get_name(self) -> str:
        """Get the name of the algorithm."""
        return "Thompson Sampling"
