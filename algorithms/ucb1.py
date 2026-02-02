from .base import BanditAlgorithm
import numpy as np
import math


class UCB1(BanditAlgorithm):
    """Upper Confidence Bound (UCB1) algorithm."""
    
    def __init__(self, num_arms: int, rng: np.random.Generator = None):
        """
        Initialize the UCB1 algorithm.
        
        Args:
            num_arms: Number of arms in the bandit problem
            rng: Shared numpy RNG for tie-breaking
        """
        super().__init__(num_arms)
        self.rng = rng or np.random.default_rng()
    
    def select_arm(self) -> int:
        """
        Select arm using UCB1 formula: argmax(mean + sqrt(2*log(t) / n_i))
        where t is total pulls and n_i is pulls for arm i.
        
        Returns:
            Index of the arm to pull
        """
        if self.total_pulls < self.num_arms:
            # Initialization: pull each arm once
            return self.total_pulls
        
        # Calculate UCB values for each arm
        ucb_values = []
        for i in range(self.num_arms):
            if self.counts[i] == 0:
                ucb_values.append(float('inf'))
            else:
                confidence = math.sqrt(2 * math.log(self.total_pulls) / self.counts[i])
                ucb_values.append(self.means[i] + confidence)
        
        # Select arm with highest UCB value
        max_ucb = max(ucb_values)
        best_arms = [i for i in range(self.num_arms) if ucb_values[i] == max_ucb]
        
        # If tie, select randomly
        return int(self.rng.choice(best_arms))
    
    def get_name(self) -> str:
        """Get the name of the algorithm."""
        return "UCB1"
