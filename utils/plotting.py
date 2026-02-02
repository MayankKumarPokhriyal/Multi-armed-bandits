import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List


def plot_cumulative_reward(cumulative_rewards: Dict[str, List[float]], title: str = "Cumulative Reward") -> dict:
    """
    Create a plot of cumulative rewards over time.
    
    Args:
        cumulative_rewards: Dictionary mapping algorithm names to lists of cumulative rewards
        title: Plot title
        
    Returns:
        Plotly figure as dictionary (JSON-serializable)
    """
    fig = go.Figure()
    
    for name, rewards in cumulative_rewards.items():
        rounds = list(range(1, len(rewards) + 1))
        fig.add_trace(go.Scatter(
            x=rounds,
            y=rewards,
            mode='lines',
            name=name,
            line=dict(width=2)
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Round",
        yaxis_title="Cumulative Reward",
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig.to_dict()


def plot_cumulative_regret(cumulative_regrets: Dict[str, List[float]], title: str = "Cumulative Regret") -> dict:
    """
    Create a plot of cumulative regrets over time.
    
    Args:
        cumulative_regrets: Dictionary mapping algorithm names to lists of cumulative regrets
        title: Plot title
        
    Returns:
        Plotly figure as dictionary (JSON-serializable)
    """
    fig = go.Figure()
    
    for name, regrets in cumulative_regrets.items():
        rounds = list(range(1, len(regrets) + 1))
        fig.add_trace(go.Scatter(
            x=rounds,
            y=regrets,
            mode='lines',
            name=name,
            line=dict(width=2)
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Round",
        yaxis_title="Cumulative Regret",
        hovermode='x unified',
        template='plotly_white'
    )
    
    return fig.to_dict()


def plot_arm_selections(arm_counts: Dict[str, List[int]], num_arms: int, title: str = "Arm Selection Frequencies") -> dict:
    """
    Create a bar chart showing arm selection frequencies for each algorithm.
    
    Args:
        arm_counts: Dictionary mapping algorithm names to lists of arm pull counts
        num_arms: Number of arms
        title: Plot title
        
    Returns:
        Plotly figure as dictionary (JSON-serializable)
    """
    fig = go.Figure()
    
    arm_labels = [f"Arm {i + 1}" for i in range(num_arms)]
    
    for name, counts in arm_counts.items():
        total_pulls = sum(counts)
        if total_pulls > 0:
            frequencies = [c / total_pulls for c in counts]
        else:
            frequencies = [0] * num_arms
        
        fig.add_trace(go.Bar(
            name=name,
            x=arm_labels,
            y=frequencies,
            text=[f"{c}" for c in counts],
            textposition='outside'
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Arm",
        yaxis_title="Selection Frequency",
        barmode='group',
        template='plotly_white'
    )
    
    return fig.to_dict()


def plot_comparison(cumulative_rewards: Dict[str, List[float]], 
                   cumulative_regrets: Dict[str, List[float]],
                   arm_counts: Dict[str, List[int]],
                   num_arms: int) -> dict:
    """
    Create a subplot comparison showing rewards, regrets, and arm selections.
    
    Args:
        cumulative_rewards: Dictionary mapping algorithm names to lists of cumulative rewards
        cumulative_regrets: Dictionary mapping algorithm names to lists of cumulative regrets
        arm_counts: Dictionary mapping algorithm names to lists of arm pull counts
        num_arms: Number of arms
        
    Returns:
        Plotly figure as dictionary (JSON-serializable)
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Cumulative Reward', 'Cumulative Regret', 'Arm Selection Frequencies', ''),
        specs=[[{"colspan": 2}, None],
               [{"type": "bar"}, {"type": "bar"}]]
    )
    
    # Cumulative rewards
    for name, rewards in cumulative_rewards.items():
        rounds = list(range(1, len(rewards) + 1))
        fig.add_trace(
            go.Scatter(x=rounds, y=rewards, mode='lines', name=name, line=dict(width=2)),
            row=1, col=1
        )
    
    # Cumulative regrets
    for name, regrets in cumulative_regrets.items():
        rounds = list(range(1, len(regrets) + 1))
        fig.add_trace(
            go.Scatter(x=rounds, y=regrets, mode='lines', name=name, line=dict(width=2), showlegend=False),
            row=2, col=1
        )
    
    # Arm selections (only show first algorithm for clarity)
    if arm_counts:
        first_alg = list(arm_counts.keys())[0]
        counts = arm_counts[first_alg]
        arm_labels = [f"Arm {i + 1}" for i in range(num_arms)]
        fig.add_trace(
            go.Bar(x=arm_labels, y=counts, name=f"{first_alg} - Pulls", showlegend=False),
            row=2, col=2
        )
    
    fig.update_xaxes(title_text="Round", row=1, col=1)
    fig.update_xaxes(title_text="Round", row=2, col=1)
    fig.update_xaxes(title_text="Arm", row=2, col=2)
    fig.update_yaxes(title_text="Cumulative Reward", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative Regret", row=2, col=1)
    fig.update_yaxes(title_text="Pulls", row=2, col=2)
    
    fig.update_layout(
        title_text="Algorithm Comparison",
        template='plotly_white',
        height=800
    )
    
    return fig.to_dict()
