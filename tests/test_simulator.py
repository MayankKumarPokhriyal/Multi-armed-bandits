import pytest
from core.environment import BanditEnvironment
from core.simulator import Simulator
from core.metrics import MetricsTracker
from algorithms import Greedy, EpsilonGreedy, UCB1, ThompsonSampling


class TestMetricsTracker:
    """Test the MetricsTracker class."""
    
    def test_initialization(self):
        tracker = MetricsTracker(['Alg1', 'Alg2'], 3, 0.9)
        assert tracker.num_arms == 3
        assert tracker.max_reward == 0.9
        assert tracker.current_round == 0
    
    def test_update(self):
        tracker = MetricsTracker(['Alg1'], 3, 0.9)
        tracker.update('Alg1', 0, 1.0)
        assert tracker.arm_counts['Alg1'][0] == 1
    
    def test_finish_round(self):
        tracker = MetricsTracker(['Alg1'], 3, 1.0)
        tracker.update('Alg1', 0, 1.0)
        tracker.finish_round()
        
        assert tracker.current_round == 1
        assert len(tracker.cumulative_rewards['Alg1']) == 1
        assert tracker.cumulative_rewards['Alg1'][0] == 1.0
        assert tracker.cumulative_regrets['Alg1'][0] == 0.0  # max_reward - reward = 1.0 - 1.0
    
    def test_reset(self):
        tracker = MetricsTracker(['Alg1'], 3, 0.9)
        tracker.update('Alg1', 0, 1.0)
        tracker.finish_round()
        tracker.reset()
        
        assert tracker.current_round == 0
        assert len(tracker.cumulative_rewards['Alg1']) == 0


class TestSimulator:
    """Test the Simulator class."""
    
    def test_initialization(self):
        env = BanditEnvironment(3, reward_probs=[0.1, 0.5, 0.9])
        algs = [Greedy(3), EpsilonGreedy(3)]
        sim = Simulator(env, algs)
        
        assert sim.environment == env
        assert len(sim.algorithms) == 2
    
    def test_mismatched_arms(self):
        env = BanditEnvironment(3)
        alg = Greedy(5)  # Wrong number of arms
        with pytest.raises(ValueError):
            Simulator(env, [alg])
    
    def test_run(self):
        env = BanditEnvironment(3, reward_probs=[0.1, 0.5, 0.9], seed=42)
        algs = [Greedy(3, seed=42), EpsilonGreedy(3, epsilon=0.1, seed=42)]
        sim = Simulator(env, algs, seed=42)
        
        results = sim.run(10)
        
        assert results['num_rounds'] == 10
        assert 'cumulative_rewards' in results
        assert 'cumulative_regrets' in results
        assert 'arm_counts' in results
        assert len(results['cumulative_rewards']['Greedy']) == 10
        assert len(results['cumulative_regrets']['Greedy']) == 10
    
    def test_run_step(self):
        env = BanditEnvironment(3, reward_probs=[0.1, 0.5, 0.9], seed=42)
        algs = [Greedy(3, seed=42)]
        sim = Simulator(env, algs, seed=42)
        
        step_result = sim.run_step()
        
        assert 'step_results' in step_result
        assert 'cumulative_rewards' in step_result
        assert step_result['current_round'] == 1
    
    def test_reset(self):
        env = BanditEnvironment(3, seed=42)
        algs = [Greedy(3, seed=42)]
        sim = Simulator(env, algs, seed=42)
        
        sim.run(5)
        sim.reset(seed=100)
        
        assert sim.metrics.current_round == 0
        assert all(alg.total_pulls == 0 for alg in sim.algorithms)
    
    def test_get_state(self):
        env = BanditEnvironment(3, seed=42)
        algs = [Greedy(3, seed=42)]
        sim = Simulator(env, algs, seed=42)
        
        sim.run(5)
        state = sim.get_state()
        
        assert 'cumulative_rewards' in state
        assert 'cumulative_regrets' in state
        assert 'arm_counts' in state
        assert state['current_round'] == 5
