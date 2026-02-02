# Multi-Armed Bandits Lab

A game-style, interactive simulator that demonstrates how different multi-armed bandit algorithms learn over time. You play as the **Human Player** and compete against the algorithms to maximize reward while the system tracks cumulative reward, regret, and arm-selection behavior in real time.

## Algorithms Implemented

- **Greedy**: Always selects the arm with the highest empirical mean
- **Epsilon-Greedy**: Explores with probability ε, otherwise exploits the current best arm
- **UCB1**: Upper Confidence Bound strategy balancing mean reward and uncertainty
- **Thompson Sampling**: Bayesian approach using Beta priors for Bernoulli rewards

## Game Mechanics

- The true reward probabilities for each arm are **hidden**.
- Each round, you choose one arm (or use Auto-Play for random user selections).
- Algorithms choose arms automatically in parallel.
- The dashboard shows cumulative reward and regret for all agents.

## Tech Stack

- **Backend**: Python + Flask
- **Frontend**: Vanilla JavaScript + Plotly.js
- **Testing**: Pytest

## Project Structure

```
Multi-armed-bandits/
├── algorithms/          # Bandit algorithm implementations
├── core/                # Environment, simulator, metrics
├── utils/               # Plotting utilities (optional)
├── tests/               # Unit tests
├── web/                 # Flask web app + UI
├── requirements.txt     # Python dependencies
└── run_web.py           # Web app entry point
```

## Setup

### Requirements

- Python 3.9+ (recommended: 3.11)

### Install

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Game

```bash
python run_web.py
```

Open `http://localhost:5000` in your browser.

### How to Play

1. Click **New Game**.
2. Choose the number of arms, ε, rounds, and optional seed.
3. Click an arm each round to play manually, or use **Auto-Play**.
4. Watch the live metrics and compare your performance against the algorithms.

## API Endpoints (Brief)

- `POST /api/reset`  
  Initializes a new game with the selected configuration.

- `POST /api/step`  
  Advances the game by one round (user picks an arm).

- `POST /api/simulate`  
  Runs a full simulation (no user interaction).

- `GET /api/status`  
  Returns current game state and metrics.

## Testing

```bash
pytest tests/
```

## Common Issues

- **macOS AirPlay port conflict (5000)**  
  If the server doesn’t start, macOS may be using port 5000.  
  Disable AirPlay Receiver in System Settings or run the server on another port.

## Screenshots

_Add screenshots of the UI here (game arena, performance dashboard, arm frequency panel)._

## License

MIT
