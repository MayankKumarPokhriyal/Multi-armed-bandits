from flask import Flask, render_template, request, jsonify
import sys
import os
import numpy as np

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.environment import BanditEnvironment
from core.simulator import Simulator
from core.metrics import MetricsTracker
from algorithms import Greedy, EpsilonGreedy, UCB1, ThompsonSampling

app = Flask(__name__)

# Global state for interactive simulation
simulator_state = {
    'simulator': None,
    'user_metrics': None,
    'environment': None,
    'num_arms': None,
    'epsilon': None,
    'seed': None
}


def create_simulator(num_arms, epsilon, seed=None):
    """Create a new simulator with the specified parameters."""
    # Create shared RNG for full session determinism
    rng = np.random.default_rng(seed)
    # Create environment with random reward probabilities
    env = BanditEnvironment(num_arms, rng=rng)
    
    # Create algorithms
    algorithms = [
        Greedy(num_arms, rng=rng),
        EpsilonGreedy(num_arms, epsilon=epsilon, rng=rng),
        UCB1(num_arms, rng=rng),
        ThompsonSampling(num_arms, rng=rng)
    ]
    
    # Create simulator
    sim = Simulator(env, algorithms, seed=seed)
    
    return sim, env


def parse_int(value, default):
    """Parse int values safely."""
    if value is None:
        return default
    return int(value)


def parse_float(value, default):
    """Parse float values safely."""
    if value is None:
        return default
    return float(value)


def best_arm_estimates_for_algorithms(algorithms):
    """Return JSON-safe best arm estimates for algorithms."""
    best_arm_estimates = {}
    for alg in algorithms:
        means = alg.get_arm_means()
        counts = alg.get_arm_counts()
        if any(c > 0 for c in counts):
            best_arm_estimates[alg.get_name()] = int(np.argmax(means))
        else:
            best_arm_estimates[alg.get_name()] = None
    return best_arm_estimates


def best_arm_estimate_for_user(user_metrics, num_arms):
    """Return JSON-safe best arm estimate for user."""
    user_means_dict = user_metrics.get_arm_means()
    user_means = user_means_dict.get('User', [0.0] * num_arms)
    user_counts = user_metrics.get_arm_counts().get('User', [0] * num_arms)
    if any(c > 0 for c in user_counts):
        return int(np.argmax(user_means))
    return None


def sanitize_simulation_results(results):
    """Remove hidden/internal fields from simulation results."""
    return {
        'cumulative_rewards': results['cumulative_rewards'],
        'cumulative_regrets': results['cumulative_regrets'],
        'arm_counts': results['arm_counts'],
        'num_rounds': results['num_rounds']
    }


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/simulate', methods=['POST'])
def simulate():
    """Run a full simulation with given parameters."""
    data = request.json
    num_arms = parse_int(data.get('num_arms'), 5)
    epsilon = parse_float(data.get('epsilon'), 0.1)
    num_rounds = parse_int(data.get('num_rounds'), 100)
    seed = data.get('seed', None)
    seed = parse_int(seed, None)
    
    # Create simulator
    sim, env = create_simulator(num_arms, epsilon, seed)
    
    # Run simulation
    results = sim.run(num_rounds)

    best_arm_estimates = best_arm_estimates_for_algorithms(sim.algorithms)

    return jsonify({
        'success': True,
        'results': {
            **sanitize_simulation_results(results),
            'best_arm_estimates': best_arm_estimates
        }
    })


@app.route('/api/reset', methods=['POST'])
def reset():
    """Reset the interactive simulation."""
    data = request.json
    num_arms = parse_int(data.get('num_arms'), 5)
    epsilon = parse_float(data.get('epsilon'), 0.1)
    seed = data.get('seed', None)
    seed = parse_int(seed, None)
    if seed is None:
        seed = np.random.randint(0, 2**31)
    
    # Create new simulator (seed applied once per session)
    sim, env = create_simulator(num_arms, epsilon, seed)
    
    # Create user metrics tracker
    user_metrics = MetricsTracker(['User'], num_arms, env.get_max_reward())
    
    # Store state
    simulator_state['simulator'] = sim
    simulator_state['user_metrics'] = user_metrics
    simulator_state['environment'] = env
    simulator_state['num_arms'] = num_arms
    simulator_state['epsilon'] = epsilon
    simulator_state['seed'] = seed
    
    return jsonify({
        'success': True,
        'num_arms': num_arms,
        'seed': seed
    })


@app.route('/api/step', methods=['POST'])
def step():
    """Run a single step of the interactive simulation."""
    data = request.json
    user_arm = data.get('user_arm', None)
    
    if simulator_state['simulator'] is None:
        return jsonify({'success': False, 'error': 'Simulation not initialized. Please reset first.'}), 400
    
    sim = simulator_state['simulator']
    user_metrics = simulator_state['user_metrics']
    env = simulator_state['environment']
    
    # Run algorithms
    algo_results = sim.run_step()
    # Ensure step_results are JSON-serializable
    cleaned_step_results = {}
    for name, result in algo_results['step_results'].items():
        cleaned_step_results[name] = {
            'arm': int(result['arm']) if result['arm'] is not None else None,
            'reward': int(result['reward']) if result['reward'] is not None else None
        }
    
    # Handle user action
    user_reward = None
    user_arm_selected = None
    if user_arm is not None:
        user_arm_selected = int(user_arm)
        if 0 <= user_arm_selected < env.num_arms:
            user_reward = env.pull_arm(user_arm_selected)
            user_metrics.update('User', user_arm_selected, user_reward)
    
    # Finish round for user metrics (even if no arm selected)
    user_metrics.finish_round()
    
    # Combine results
    all_cumulative_rewards = algo_results['cumulative_rewards'].copy()
    all_cumulative_rewards['User'] = user_metrics.get_cumulative_rewards()['User']
    
    all_cumulative_regrets = algo_results['cumulative_regrets'].copy()
    all_cumulative_regrets['User'] = user_metrics.get_cumulative_regrets()['User']
    
    all_arm_counts = algo_results['arm_counts'].copy()
    all_arm_counts['User'] = user_metrics.get_arm_counts()['User']
    
    # Get best arm estimates
    best_arm_estimates = best_arm_estimates_for_algorithms(sim.algorithms)
    best_arm_estimates['User'] = best_arm_estimate_for_user(user_metrics, simulator_state['num_arms'])
    
    return jsonify({
        'success': True,
        'user_reward': user_reward,
        'user_arm': user_arm_selected,
        'algorithms': cleaned_step_results,
        'cumulative_rewards': all_cumulative_rewards,
        'cumulative_regrets': all_cumulative_regrets,
        'arm_counts': all_arm_counts,
        'best_arm_estimates': best_arm_estimates,
        'current_round': algo_results['current_round']
    })


@app.route('/api/status', methods=['GET'])
def status():
    """Get current simulation status."""
    if simulator_state['simulator'] is None:
        return jsonify({
            'success': False,
            'initialized': False
        })
    
    sim = simulator_state['simulator']
    user_metrics = simulator_state['user_metrics']
    
    algo_state = sim.get_state()
    
    all_cumulative_rewards = algo_state['cumulative_rewards'].copy()
    all_cumulative_rewards['User'] = user_metrics.get_cumulative_rewards()['User']
    
    all_cumulative_regrets = algo_state['cumulative_regrets'].copy()
    all_cumulative_regrets['User'] = user_metrics.get_cumulative_regrets()['User']
    
    all_arm_counts = algo_state['arm_counts'].copy()
    all_arm_counts['User'] = user_metrics.get_arm_counts()['User']
    
    best_arm_estimates = best_arm_estimates_for_algorithms(sim.algorithms)
    best_arm_estimates['User'] = best_arm_estimate_for_user(user_metrics, simulator_state['num_arms'])
    
    return jsonify({
        'success': True,
        'initialized': True,
        'cumulative_rewards': all_cumulative_rewards,
        'cumulative_regrets': all_cumulative_regrets,
        'arm_counts': all_arm_counts,
        'best_arm_estimates': best_arm_estimates,
        'current_round': algo_state['current_round'],
        'num_arms': simulator_state['num_arms']
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
