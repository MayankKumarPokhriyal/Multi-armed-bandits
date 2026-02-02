from typing import List, Dict


class MetricsTracker:
    """Tracks metrics for bandit algorithms over time."""
    
    def __init__(self, algorithm_names: List[str], num_arms: int, max_reward: float):
        """
        Initialize the metrics tracker.
        
        Args:
            algorithm_names: List of algorithm names to track
            num_arms: Number of arms in the bandit
            max_reward: Maximum expected reward (for regret calculation)
        """
        self.algorithm_names = algorithm_names
        self.num_arms = num_arms
        self.max_reward = max_reward
        
        # Initialize tracking dictionaries
        self.cumulative_rewards = {name: [] for name in algorithm_names}
        self.cumulative_regrets = {name: [] for name in algorithm_names}
        self.arm_counts = {name: [0] * num_arms for name in algorithm_names}
        self.arm_rewards = {name: [0.0] * num_arms for name in algorithm_names}  # Per-arm cumulative rewards
        self.round_rewards = {name: [] for name in algorithm_names}
        
        self.current_round = 0
    
    def update(self, algorithm_name: str, arm: int, reward: float):
        """
        Update metrics for an algorithm after pulling an arm.
        
        Args:
            algorithm_name: Name of the algorithm
            arm: Arm that was pulled
            reward: Reward received
        """
        if algorithm_name not in self.algorithm_names:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")
        
        # Update arm counts
        self.arm_counts[algorithm_name][arm] += 1
        
        # Update per-arm rewards
        self.arm_rewards[algorithm_name][arm] += reward
        
        # Update round rewards
        if len(self.round_rewards[algorithm_name]) <= self.current_round:
            self.round_rewards[algorithm_name].append(0.0)
        self.round_rewards[algorithm_name][self.current_round] += reward
    
    def finish_round(self):
        """Finish the current round and update cumulative metrics."""
        for name in self.algorithm_names:
            # Get reward for this round
            round_reward = self.round_rewards[name][self.current_round] if self.current_round < len(self.round_rewards[name]) else 0.0
            
            # Update cumulative reward
            prev_cumulative = self.cumulative_rewards[name][-1] if self.cumulative_rewards[name] else 0.0
            new_cumulative = prev_cumulative + round_reward
            self.cumulative_rewards[name].append(new_cumulative)
            
            # Update cumulative regret
            # Regret = max_reward - actual_reward (for this round)
            round_regret = self.max_reward - round_reward
            prev_regret = self.cumulative_regrets[name][-1] if self.cumulative_regrets[name] else 0.0
            new_regret = prev_regret + round_regret
            self.cumulative_regrets[name].append(new_regret)
        
        self.current_round += 1
    
    def get_cumulative_rewards(self) -> Dict[str, List[float]]:
        """Get cumulative rewards for all algorithms."""
        return {name: rewards.copy() for name, rewards in self.cumulative_rewards.items()}
    
    def get_cumulative_regrets(self) -> Dict[str, List[float]]:
        """Get cumulative regrets for all algorithms."""
        return {name: regrets.copy() for name, regrets in self.cumulative_regrets.items()}
    
    def get_arm_counts(self) -> Dict[str, List[int]]:
        """Get arm pull counts for all algorithms."""
        return {name: counts.copy() for name, counts in self.arm_counts.items()}
    
    def get_arm_means(self) -> Dict[str, List[float]]:
        """Get empirical mean rewards per arm for all algorithms."""
        means = {}
        for name in self.algorithm_names:
            means[name] = [
                self.arm_rewards[name][i] / self.arm_counts[name][i] 
                if self.arm_counts[name][i] > 0 else 0.0
                for i in range(self.num_arms)
            ]
        return means
    
    def reset(self):
        """Reset all metrics."""
        self.cumulative_rewards = {name: [] for name in self.algorithm_names}
        self.cumulative_regrets = {name: [] for name in self.algorithm_names}
        self.arm_counts = {name: [0] * self.num_arms for name in self.algorithm_names}
        self.arm_rewards = {name: [0.0] * self.num_arms for name in self.algorithm_names}
        self.round_rewards = {name: [] for name in self.algorithm_names}
        self.current_round = 0
