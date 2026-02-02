# Multi-Armed Bandits Project

A complete Python + Flask web application implementing four multi-armed bandit algorithms with an interactive web interface where users can compete against the algorithms in real-time.

## Algorithms Implemented

1. **Greedy**: Always selects the arm with the highest empirical mean
2. **Epsilon-Greedy**: Balances exploration and exploitation with a configurable epsilon parameter
3. **UCB1**: Upper Confidence Bound algorithm using confidence intervals
4. **Thompson Sampling**: Bayesian approach with Beta priors for Bernoulli rewards

## Project Structure

```
Multi-armed-bandits/
├── algorithms/          # Bandit algorithm implementations
├── core/                # Environment, simulator, and metrics
├── utils/               # Plotting utilities
├── tests/               # Unit tests
├── web/                 # Flask web application
├── requirements.txt     # Python dependencies
└── run_web.py          # Web app entry point
```

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Web Application

```bash
python run_web.py
```

Then open your browser to `http://localhost:5000`

### Running Tests

```bash
pytest tests/
```

## Features

- **Core Algorithms**: Clean, modular implementations of four classic bandit algorithms
- **Deterministic Simulations**: Reproducible results via random seeds
- **Interactive Web Interface**: Compete against algorithms in real-time
- **Real-time Visualizations**: Plotly charts showing cumulative reward, regret, and arm selections
- **Comprehensive Metrics**: Track cumulative reward, cumulative regret, and arm-pull counts

## License

MIT
