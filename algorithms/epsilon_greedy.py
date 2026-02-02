from .base import BanditAlgorithm
import numpy as np


class EpsilonGreedy(BanditAlgorithm):
    """Epsilon-Greedy algorithm: explores with probability epsilon, exploits otherwise."""
    
    def __init__(self, num_arms: int, epsilon: float = 0.1, seed: int = None):
        """
        Initialize the Epsilon-Greedy algorithm.
        
        Args:
            num_arms: Number of arms in the bandit problem
            epsilon: Probability of exploration (0 <= epsilon <= 1)
            seed: Random seed for reproducibility (optional)
        """
        super().__init__(num_arms)
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be between 0 and 1")
        self.epsilon = epsilon
        self.rng = np.random.RandomState(seed)
    
    def select_arm(self) -> int:
        """
        With probability epsilon, explore (select random arm).
        Otherwise, exploit (select arm with highest mean).
        
        Returns:
            Index of the arm to pull
        """
        if self.rng.random() < self.epsilon:
            # Explore: select random arm
            return self.rng.randint(0, self.num_arms)
        else:
            # Exploit: select arm with highest mean
            if self.total_pulls == 0:
                # No data yet, select randomly
                return self.rng.randint(0, self.num_arms)
            
            max_mean = max(self.means)
            best_arms = [i for i in range(self.num_arms) if self.means[i] == max_mean]
            return self.rng.choice(best_arms)
    
    def get_name(self) -> str:
        """Get the name of the algorithm."""
        return f"Epsilon-Greedy (ε={self.epsilon})"
