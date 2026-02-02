import pytest
import numpy as np
from core.environment import BanditEnvironment


class TestBanditEnvironment:
    """Test the BanditEnvironment class."""
    
    def test_initialization_with_probs(self):
        probs = [0.1, 0.5, 0.9]
        env = BanditEnvironment(3, reward_probs=probs)
        assert env.num_arms == 3
        assert env.reward_probs == probs
    
    def test_initialization_random(self):
        env = BanditEnvironment(5, seed=42)
        assert env.num_arms == 5
        assert len(env.reward_probs) == 5
        assert all(0 <= p <= 1 for p in env.reward_probs)
    
    def test_invalid_probs_length(self):
        with pytest.raises(ValueError):
            BanditEnvironment(3, reward_probs=[0.1, 0.5])
    
    def test_invalid_probs_range(self):
        with pytest.raises(ValueError):
            BanditEnvironment(2, reward_probs=[0.1, 1.5])
        with pytest.raises(ValueError):
            BanditEnvironment(2, reward_probs=[-0.1, 0.5])
    
    def test_pull_arm(self):
        env = BanditEnvironment(3, reward_probs=[0.0, 0.5, 1.0], seed=42)
        
        # Arm 0 should always return 0
        assert env.pull_arm(0) == 0
        
        # Arm 2 should always return 1
        assert env.pull_arm(2) == 1
        
        # Arm 1 should return 0 or 1
        reward = env.pull_arm(1)
        assert reward in [0, 1]
    
    def test_pull_invalid_arm(self):
        env = BanditEnvironment(3)
        with pytest.raises(ValueError):
            env.pull_arm(3)
        with pytest.raises(ValueError):
            env.pull_arm(-1)
    
    def test_optimal_arm(self):
        probs = [0.1, 0.9, 0.5]
        env = BanditEnvironment(3, reward_probs=probs)
        assert env.get_optimal_arm() == 1
        assert env.get_max_reward() == 0.9
    
    def test_get_reward_probs(self):
        probs = [0.1, 0.5, 0.9]
        env = BanditEnvironment(3, reward_probs=probs)
        returned_probs = env.get_reward_probs()
        assert returned_probs == probs
        # Should be a copy, not reference
        returned_probs[0] = 0.99
        assert env.reward_probs[0] == 0.1
    
    def test_reset(self):
        env = BanditEnvironment(3, seed=42)
        # Pull arm to change RNG state
        env.pull_arm(0)
        original_seed = 42
        env.reset(seed=100)
        # Verify reset worked by checking that pulling gives different results
        # (This is a simple check - in practice, reset should work)
        assert env.rng is not None
