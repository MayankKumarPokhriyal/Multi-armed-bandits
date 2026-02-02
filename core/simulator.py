from typing import List, Dict, Any
from .environment import BanditEnvironment
from .metrics import MetricsTracker
from algorithms.base import BanditAlgorithm


class Simulator:
    """Simulator for running multiple bandit algorithms."""
    
    def __init__(self, environment: BanditEnvironment, algorithms: List[BanditAlgorithm], seed: int = None):
        """
        Initialize the simulator.
        
        Args:
            environment: Bandit environment
            algorithms: List of algorithms to run
            seed: Random seed for reproducibility (optional)
        """
        self.environment = environment
        self.algorithms = algorithms
        self.seed = seed
        
        # Verify all algorithms have the correct number of arms
        for alg in algorithms:
            if alg.num_arms != environment.num_arms:
                raise ValueError(f"Algorithm {alg.get_name()} has {alg.num_arms} arms, but environment has {environment.num_arms}")
        
        # Initialize metrics tracker
        algorithm_names = [alg.get_name() for alg in algorithms]
        self.metrics = MetricsTracker(algorithm_names, environment.num_arms, environment.get_max_reward())
    
    def run(self, num_rounds: int) -> Dict[str, Any]:
        """
        Run the simulation for a specified number of rounds.
        
        Args:
            num_rounds: Number of rounds to run
            
        Returns:
            Dictionary containing results and metrics
        """
        # Reset algorithm states only; do not reseed RNGs
        self.environment.reset()
        for alg in self.algorithms:
            alg.reset()
        self.metrics.reset()
        
        # Run simulation
        for round_num in range(num_rounds):
            for alg in self.algorithms:
                # Select arm
                arm = alg.select_arm()
                
                # Pull arm and get reward
                reward = self.environment.pull_arm(arm)
                
                # Update algorithm
                alg.update(arm, reward)
                
                # Update metrics
                self.metrics.update(alg.get_name(), arm, reward)
            
            # Finish round
            self.metrics.finish_round()
        
        # Return results
        return {
            'cumulative_rewards': self.metrics.get_cumulative_rewards(),
            'cumulative_regrets': self.metrics.get_cumulative_regrets(),
            'arm_counts': self.metrics.get_arm_counts(),
            'num_rounds': num_rounds,
            'optimal_arm': self.environment.get_optimal_arm(),
            'max_reward': self.environment.get_max_reward(),
            'reward_probs': self.environment.get_reward_probs()
        }
    
    def run_step(self) -> Dict[str, Any]:
        """
        Run a single step (round) of the simulation.
        
        Returns:
            Dictionary containing results for this step
        """
        step_results = {}
        
        for alg in self.algorithms:
            # Select arm
            arm = alg.select_arm()
            
            # Pull arm and get reward
            reward = self.environment.pull_arm(arm)
            
            # Update algorithm
            alg.update(arm, reward)
            
            # Update metrics
            self.metrics.update(alg.get_name(), arm, reward)
            
            step_results[alg.get_name()] = {
                'arm': arm,
                'reward': reward
            }
        
        # Finish round
        self.metrics.finish_round()
        
        return {
            'step_results': step_results,
            'cumulative_rewards': self.metrics.get_cumulative_rewards(),
            'cumulative_regrets': self.metrics.get_cumulative_regrets(),
            'arm_counts': self.metrics.get_arm_counts(),
            'current_round': self.metrics.current_round
        }
    
    def reset(self, seed: int = None):
        """Reset the simulator (no reseeding)."""
        if seed is not None:
            self.seed = seed
        self.environment.reset()
        for alg in self.algorithms:
            alg.reset()
        self.metrics.reset()
    
    def get_state(self) -> Dict[str, Any]:
        """Get current state of the simulation."""
        return {
            'cumulative_rewards': self.metrics.get_cumulative_rewards(),
            'cumulative_regrets': self.metrics.get_cumulative_regrets(),
            'arm_counts': self.metrics.get_arm_counts(),
            'current_round': self.metrics.current_round,
            'optimal_arm': self.environment.get_optimal_arm(),
            'max_reward': self.environment.get_max_reward()
        }
