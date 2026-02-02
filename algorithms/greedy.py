from .base import BanditAlgorithm
import numpy as np


class Greedy(BanditAlgorithm):
    """Greedy algorithm: always selects the arm with the highest empirical mean."""
    
    def __init__(self, num_arms: int, rng: np.random.Generator = None):
        """
        Initialize the Greedy algorithm.
        
        Args:
            num_arms: Number of arms in the bandit problem
            rng: Shared numpy RNG for tie-breaking
        """
        super().__init__(num_arms)
        self.rng = rng or np.random.default_rng()
    
    def select_arm(self) -> int:
        """
        Select the arm with the highest empirical mean.
        If no arm has been pulled yet, select randomly.
        If there's a tie, select randomly among tied arms.
        
        Returns:
            Index of the arm to pull
        """
        if self.total_pulls == 0:
            # No data yet, select randomly
            return int(self.rng.integers(0, self.num_arms))
        
        # Find maximum mean
        max_mean = max(self.means)
        
        # Get all arms with maximum mean
        best_arms = [i for i in range(self.num_arms) if self.means[i] == max_mean]
        
        # If tie, select randomly
        return int(self.rng.choice(best_arms))
    
    def get_name(self) -> str:
        """Get the name of the algorithm."""
        return "Greedy"
