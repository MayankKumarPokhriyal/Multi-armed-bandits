// ============================================
// MULTI-ARMED BANDITS LAB - GAME LOGIC
// ============================================

// Agent colors for visualizations
const AGENT_COLORS = {
    'User': '#00ff88',
    'Greedy': '#00d4ff',
    'Epsilon-Greedy (ε=0.1)': '#ff00ff',
    'UCB1': '#ffaa00',
    'Thompson Sampling': '#00ffff'
};

// Agent display names
const AGENT_DISPLAY_NAMES = {
    'User': '👤 You',
    'Greedy': '🤖 Greedy',
    'Epsilon-Greedy (ε=0.1)': '🎲 ε-Greedy',
    'UCB1': '📊 UCB1',
    'Thompson Sampling': '🎯 Thompson'
};

// Global state
let state = {
    isInitialized: false,
    currentRound: 0,
    isSimulating: false,
    isRequestInFlight: false,
    currentMode: 'reward', // 'reward' or 'regret'
    numArms: 5,
    maxRounds: 100,
    lastStepArms: {},
    data: {
        cumulative_rewards: {},
        cumulative_regrets: {},
        arm_counts: {},
        best_arm_estimates: {}
    }
};

// DOM Elements
const elements = {
    numArmsInput: document.getElementById('num-arms'),
    epsilonInput: document.getElementById('epsilon'),
    numRoundsInput: document.getElementById('num-rounds'),
    seedInput: document.getElementById('seed'),
    btnReset: document.getElementById('btn-reset'),
    btnSimulate: document.getElementById('btn-simulate'),
    btnAutoStep: document.getElementById('btn-auto-step'),
    armButtonsContainer: document.getElementById('arm-buttons'),
    roundNumber: document.getElementById('round-number'),
    lastReward: document.getElementById('last-reward'),
    totalReward: document.getElementById('total-reward'),
    unifiedPlot: document.getElementById('unified-plot'),
    armFreqPlot: document.getElementById('arm-freq-plot'),
    bestArmPanel: document.getElementById('best-arm-panel'),
    toggleButtons: document.querySelectorAll('.toggle-btn')
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    createArmButtons(parseInt(elements.numArmsInput.value));
});

// Event Listeners
function setupEventListeners() {
    elements.btnReset.addEventListener('click', resetGame);
    elements.btnSimulate.addEventListener('click', toggleAutoPlay);
    elements.btnAutoStep.addEventListener('click', stepOnce);
    
    elements.toggleButtons.forEach(btn => {
        btn.addEventListener('click', (e) => {
            const mode = e.target.dataset.mode;
            switchMode(mode);
        });
    });
    
    elements.numArmsInput.addEventListener('change', (e) => {
        const numArms = parseInt(e.target.value);
        createArmButtons(numArms);
    });
}

function getAgentOrder(agentKeys) {
    const preferredOrder = [
        'User',
        'Greedy',
        'Epsilon-Greedy (ε=0.1)',
        'UCB1',
        'Thompson Sampling'
    ];
    const ordered = preferredOrder.filter(name => agentKeys.includes(name));
    const remaining = agentKeys.filter(name => !ordered.includes(name)).sort();
    return ordered.concat(remaining);
}

// Create arm buttons
function createArmButtons(numArms) {
    elements.armButtonsContainer.innerHTML = '';
    for (let i = 0; i < numArms; i++) {
        const btn = document.createElement('button');
        btn.className = 'arm-btn';
        btn.textContent = `Arm ${i + 1}`;
        btn.dataset.arm = i;
        btn.onclick = () => selectArm(i, false);
        elements.armButtonsContainer.appendChild(btn);
    }
}

// Select arm (user action)
async function selectArm(armIndex, fromAuto) {
    if (!state.isInitialized) {
        alert('⚠️ Please start a new game first!');
        return;
    }
    
    if (state.isRequestInFlight) {
        return;
    }
    if (state.isSimulating && !fromAuto) {
        return;
    }
    state.isRequestInFlight = true;
    
    // Visual feedback
    const btn = elements.armButtonsContainer.querySelector(`[data-arm="${armIndex}"]`);
    btn.classList.add('selected');
    setTimeout(() => btn.classList.remove('selected'), 500);
    
    try {
        const response = await fetch('/api/step', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ user_arm: armIndex })
        });
        
        const data = await response.json();
        
        if (data.success) {
            updateState(data);
            updateUI();
        } else {
            alert('Error: ' + (data.error || 'Unknown error'));
        }
    } catch (error) {
        console.error('Error:', error);
        alert('❌ Error communicating with server');
    } finally {
        state.isRequestInFlight = false;
    }
}

// Reset game
async function resetGame() {
    stopAutoPlay();
    const numArms = parseInt(elements.numArmsInput.value);
    const epsilon = parseFloat(elements.epsilonInput.value);
    const seed = elements.seedInput.value ? parseInt(elements.seedInput.value) : null;
    const maxRounds = parseInt(elements.numRoundsInput.value);
    
    try {
        const response = await fetch('/api/reset', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                num_arms: numArms,
                epsilon: epsilon,
                seed: seed
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            state.isInitialized = true;
            state.currentRound = 0;
            state.numArms = numArms;
            state.maxRounds = maxRounds;
            state.data = {
                cumulative_rewards: {},
                cumulative_regrets: {},
                arm_counts: {},
                best_arm_estimates: {}
            };
            state.lastReward = '-';
            state.totalReward = 0;
            
            createArmButtons(numArms);
            updateUI();
            
            console.log(`🎮 Game initialized! Seed: ${data.seed}`);
        } else {
            alert('❌ Error resetting game');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('❌ Error communicating with server');
    }
}

// Auto-play logic
let autoPlayInterval = null;

function toggleAutoPlay() {
    if (autoPlayInterval) {
        stopAutoPlay();
        return;
    }

    if (!state.isInitialized) {
        resetGame().then(startAutoPlay).catch(() => {});
        return;
    }

    startAutoPlay();
}

function startAutoPlay() {
    const targetRounds = parseInt(elements.numRoundsInput.value);
    state.maxRounds = targetRounds;
    if (state.currentRound >= targetRounds) {
        return;
    }

    state.isSimulating = true;
    elements.btnSimulate.textContent = '⏸️ Stop';

    autoPlayInterval = setInterval(async () => {
        if (state.currentRound >= targetRounds) {
            stopAutoPlay();
            return;
        }
        await autoSelectArm();
        if (state.currentRound >= targetRounds) {
            stopAutoPlay();
        }
    }, 800);
}

function stopAutoPlay() {
    if (autoPlayInterval) {
        clearInterval(autoPlayInterval);
        autoPlayInterval = null;
    }
    state.isSimulating = false;
    elements.btnSimulate.textContent = '▶️ Auto-Play';
}

// Step once (single auto-selected arm)
async function stepOnce() {
    if (!state.isInitialized) {
        await resetGame();
    }
    if (state.currentRound >= state.maxRounds) {
        return;
    }
    if (state.isSimulating) {
        return;
    }
    await autoSelectArm();
}

async function autoSelectArm() {
    if (state.currentRound >= state.maxRounds) {
        return;
    }
    const randomArm = Math.floor(Math.random() * state.numArms);
    await selectArm(randomArm, true);
}

// Switch visualization mode
function switchMode(mode) {
    state.currentMode = mode;
    elements.toggleButtons.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.mode === mode);
    });
    updateUnifiedPlot();
}

// Update state from API response
function updateState(data) {
    state.currentRound = data.current_round || 0;
    state.data.cumulative_rewards = data.cumulative_rewards || {};
    state.data.cumulative_regrets = data.cumulative_regrets || {};
    state.data.arm_counts = data.arm_counts || {};
    state.lastStepArms = {};
    if (data.algorithms) {
        Object.keys(data.algorithms).forEach(name => {
            const arm = data.algorithms[name]?.arm;
            state.lastStepArms[name] = arm !== undefined && arm !== null ? arm : null;
        });
    }
    if (data.user_arm !== undefined) {
        state.lastStepArms['User'] = data.user_arm !== null ? data.user_arm : null;
    }
    
    state.data.best_arm_estimates = resolveBestArmEstimates(data.best_arm_estimates);
    
    // Update user stats
    const userRewards = state.data.cumulative_rewards['User'] || [];
    const lastReward = data.user_reward !== null && data.user_reward !== undefined ? data.user_reward : '-';
    const totalReward = userRewards.length > 0 ? userRewards[userRewards.length - 1] : 0;
    
    state.lastReward = lastReward;
    state.totalReward = totalReward;
}

function resolveBestArmEstimates(apiEstimates) {
    const estimates = apiEstimates && Object.keys(apiEstimates).length > 0
        ? { ...apiEstimates }
        : {};

    // Fallback: compute from arm counts if API doesn't provide
    if (Object.keys(estimates).length === 0) {
        Object.keys(state.data.arm_counts).forEach(agent => {
            const counts = state.data.arm_counts[agent] || [];
            if (sum(counts) > 0) {
                estimates[agent] = counts.indexOf(Math.max(...counts));
            } else {
                estimates[agent] = null;
            }
        });
    }

    return estimates;
}

function sum(arr) {
    return arr.reduce((a, b) => a + b, 0);
}

// Update UI
function updateUI() {
    elements.roundNumber.textContent = state.currentRound;
    
    if (state.lastReward !== undefined) {
        elements.lastReward.textContent = state.lastReward;
        elements.lastReward.style.color = state.lastReward === 1 ? '#00ff88' : '#ff6b6b';
    }
    
    if (state.totalReward !== undefined) {
        elements.totalReward.textContent = state.totalReward.toFixed(2);
    }
    
    updateUnifiedPlot();
    updateArmFreqPlot();
    updateBestArmPanel();
}

// Update unified plot
function updateUnifiedPlot() {
    const data = state.currentMode === 'reward' 
        ? state.data.cumulative_rewards 
        : state.data.cumulative_regrets;
    
    const traces = [];
    const agentNames = getAgentOrder(Object.keys(data));
    
    agentNames.forEach(agent => {
        const values = data[agent] || [];
        const rounds = Array.from({ length: values.length }, (_, i) => i + 1);
        
        traces.push({
            x: rounds,
            y: values,
            type: 'scatter',
            mode: 'lines',
            name: AGENT_DISPLAY_NAMES[agent] || agent,
            line: {
                color: AGENT_COLORS[agent] || '#ffffff',
                width: 3
            },
            hovertemplate: `<b>%{fullData.name}</b><br>` +
                          `Round: %{x}<br>` +
                          `${state.currentMode === 'reward' ? 'Reward' : 'Regret'}: %{y:.2f}<extra></extra>`
        });
    });
    
    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#ffffff', family: 'Segoe UI' },
        xaxis: {
            title: { text: 'Round', font: { size: 14 } },
            gridcolor: 'rgba(255,255,255,0.1)',
            color: '#b0b8d1'
        },
        yaxis: {
            title: { 
                text: state.currentMode === 'reward' ? 'Cumulative Reward' : 'Cumulative Regret',
                font: { size: 14 }
            },
            gridcolor: 'rgba(255,255,255,0.1)',
            color: '#b0b8d1'
        },
        legend: {
            font: { color: '#ffffff', size: 12 },
            bgcolor: 'rgba(26, 31, 58, 0.8)',
            bordercolor: '#2d3552',
            borderwidth: 1
        },
        margin: { l: 50, r: 20, t: 20, b: 40 },
        hovermode: 'x unified',
        autosize: true
    };
    
    Plotly.react(elements.unifiedPlot, traces, layout, { responsive: true, displayModeBar: false });
}

// Update arm frequency plot
function updateArmFreqPlot() {
    const traces = [];
    const agentNames = getAgentOrder(Object.keys(state.data.arm_counts));
    
    agentNames.forEach(agent => {
        const counts = state.data.arm_counts[agent] || [];
        const total = sum(counts);
        
        if (total > 0) {
            const frequencies = counts.map(c => c / total);
            const armLabels = counts.map((_, i) => `Arm ${i + 1}`);
            
            traces.push({
                x: armLabels,
                y: frequencies,
                type: 'bar',
                name: AGENT_DISPLAY_NAMES[agent] || agent,
                marker: {
                    color: AGENT_COLORS[agent] || '#ffffff',
                    opacity: 0.7
                },
                text: counts.map(c => c.toString()),
                textposition: 'auto',
                hovertemplate: `<b>%{fullData.name}</b><br>` +
                              `Arm: %{x}<br>` +
                              `Frequency: %{y:.2%}<br>` +
                              `Pulls: %{text}<extra></extra>`
            });
        }
    });
    
    const layout = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#ffffff', family: 'Segoe UI' },
        xaxis: {
            title: { text: 'Arm', font: { size: 12 } },
            gridcolor: 'rgba(255,255,255,0.1)',
            color: '#b0b8d1'
        },
        yaxis: {
            title: { text: 'Selection Frequency', font: { size: 12 } },
            gridcolor: 'rgba(255,255,255,0.1)',
            color: '#b0b8d1',
            tickformat: '.0%'
        },
        legend: {
            font: { color: '#ffffff', size: 10 },
            bgcolor: 'rgba(26, 31, 58, 0.8)',
            bordercolor: '#2d3552',
            borderwidth: 1
        },
        margin: { l: 50, r: 20, t: 20, b: 40 },
        barmode: 'group',
        autosize: true
    };
    
    Plotly.react(elements.armFreqPlot, traces, layout, { responsive: true, displayModeBar: false });
}

// Update best arm panel
function updateBestArmPanel() {
    const bestEstimates = resolveBestArmEstimates(state.data.best_arm_estimates);
    const agentNames = getAgentOrder(Object.keys(bestEstimates)).sort((a, b) => {
        const scoreA = getAgentScore(a);
        const scoreB = getAgentScore(b);
        if (scoreA === scoreB) return 0;
        return scoreB - scoreA;
    });
    
    if (agentNames.length === 0) {
        elements.bestArmPanel.innerHTML = '<p style="color: var(--text-muted); text-align: center; padding: 20px;">No data yet. Start playing!</p>';
        return;
    }
    
    elements.bestArmPanel.innerHTML = agentNames.map(agent => {
        const bestArm = bestEstimates[agent];
        const lastArm = state.lastStepArms[agent];
        const displayName = AGENT_DISPLAY_NAMES[agent] || agent;
        const score = getAgentScore(agent);
        const displayArm = lastArm !== undefined && lastArm !== null ? lastArm : bestArm;
        
        return `
            <div class="agent-best-arm">
                <span class="agent-name">${displayName}</span>
                <span class="agent-score">${score.toFixed(2)}</span>
                <span class="agent-arm ${displayArm === null || displayArm === undefined ? 'unknown' : ''}">
                    ${displayArm !== null && displayArm !== undefined ? `Arm ${displayArm + 1}` : '?'}
                </span>
            </div>
        `;
    }).join('');
}

function getAgentScore(agent) {
    const rewards = state.data.cumulative_rewards[agent];
    if (!rewards || rewards.length === 0) return 0;
    return rewards[rewards.length - 1];
}

// Export for debugging
window.banditState = state;
