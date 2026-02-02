from abc import ABC, abstractmethod


class BanditAlgorithm(ABC):
    """Abstract base class for multi-armed bandit algorithms."""
    
    def __init__(self, num_arms: int):
        """
        Initialize the algorithm.
        
        Args:
            num_arms: Number of arms in the bandit problem
        """
        self.num_arms = num_arms
        self.counts = [0] * num_arms  # Number of times each arm has been pulled
        self.rewards = [0.0] * num_arms  # Cumulative rewards for each arm
        self.means = [0.0] * num_arms  # Empirical means for each arm
        self.total_pulls = 0
    
    @abstractmethod
    def select_arm(self) -> int:
        """
        Select an arm to pull.
        
        Returns:
            Index of the arm to pull (0-indexed)
        """
        pass
    
    def update(self, arm: int, reward: float):
        """
        Update the algorithm's internal state after pulling an arm.
        
        Args:
            arm: Index of the arm that was pulled
            reward: Reward received from pulling the arm
        """
        self.counts[arm] += 1
        self.rewards[arm] += reward
        self.total_pulls += 1
        
        # Update empirical mean
        self.means[arm] = self.rewards[arm] / self.counts[arm]
    
    def reset(self):
        """Reset the algorithm's state."""
        self.counts = [0] * self.num_arms
        self.rewards = [0.0] * self.num_arms
        self.means = [0.0] * self.num_arms
        self.total_pulls = 0
    
    @abstractmethod
    def get_name(self) -> str:
        """
        Get the name of the algorithm.
        
        Returns:
            Algorithm name as a string
        """
        pass
    
    def get_arm_counts(self) -> list:
        """Get the number of times each arm has been pulled."""
        return self.counts.copy()
    
    def get_arm_means(self) -> list:
        """Get the empirical mean reward for each arm."""
        return self.means.copy()
