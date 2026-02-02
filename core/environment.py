import numpy as np


class BanditEnvironment:
    """Multi-armed bandit environment with Bernoulli rewards."""
    
    def __init__(self, num_arms: int, reward_probs: list = None, seed: int = None):
        """
        Initialize the bandit environment.
        
        Args:
            num_arms: Number of arms in the bandit
            reward_probs: List of reward probabilities for each arm (default: random)
            seed: Random seed for reproducibility (optional)
        """
        self.num_arms = num_arms
        self.rng = np.random.RandomState(seed)
        
        if reward_probs is None:
            # Generate random probabilities if not provided
            self.reward_probs = self.rng.random(num_arms).tolist()
        else:
            if len(reward_probs) != num_arms:
                raise ValueError(f"Number of reward probabilities ({len(reward_probs)}) must match number of arms ({num_arms})")
            if not all(0 <= p <= 1 for p in reward_probs):
                raise ValueError("All reward probabilities must be between 0 and 1")
            self.reward_probs = reward_probs.copy()
        
        # Find optimal arm
        self.optimal_arm = np.argmax(self.reward_probs)
        self.max_reward = self.reward_probs[self.optimal_arm]
    
    def pull_arm(self, arm_index: int) -> int:
        """
        Pull an arm and return a Bernoulli reward (0 or 1).
        
        Args:
            arm_index: Index of the arm to pull
            
        Returns:
            Reward (0 or 1)
        """
        if not 0 <= arm_index < self.num_arms:
            raise ValueError(f"Arm index {arm_index} is out of range [0, {self.num_arms})")
        
        prob = self.reward_probs[arm_index]
        return 1 if self.rng.random() < prob else 0
    
    def get_optimal_arm(self) -> int:
        """Get the index of the optimal arm (highest reward probability)."""
        return self.optimal_arm
    
    def get_max_reward(self) -> float:
        """Get the maximum expected reward (reward probability of optimal arm)."""
        return self.max_reward
    
    def get_reward_probs(self) -> list:
        """Get the reward probabilities for all arms."""
        return self.reward_probs.copy()
    
    def reset(self, seed: int = None):
        """
        Reset the environment with a new random seed.
        
        Args:
            seed: New random seed (optional)
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)
