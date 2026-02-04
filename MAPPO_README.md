# MAPPO (Multi-Agent PPO) Implementation

## Overview

This implementation extends the PPO algorithm to support multi-agent reinforcement learning with:

- **Decentralized Execution**: Each agent acts based on its own local observations
- **Centralized Training**: Value function can optionally access global state information
- **Parameter Sharing**: Agents can share actor parameters (recommended) or have independent policies

## Key Features

### 1. Centralized Critic (Default)
The critic network evaluates the global state, providing better value estimates by leveraging information from all agents. This is the core idea of MAPPO.

### 2. Shared Actor
All agents share the same policy parameters, which:
- Reduces the number of parameters to learn
- Enables better generalization
- Speeds up training

### 3. Compatibility
MAPPO inherits all PPO features:
- RND (Random Network Distillation) for exploration
- Observation normalization
- Recurrent policies (GRU/LSTM)
- Adaptive learning rate scheduling

## Usage

### Basic Example

```python
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

# Create multi-agent environment
# Your environment should return observations with shape: [num_envs, num_agents, obs_dim]
env = YourMultiAgentEnv(num_envs=4096, num_agents=4)

# Training configuration
train_cfg = {
    "algorithm": {
        "class_name": "MAPPO",
        "num_agents": 4,
        "centralized_critic": True,
        "share_actor": True,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,
        "learning_rate": 3e-4,
        "max_grad_norm": 1.0,
    },
    "policy": {
        "class_name": "ActorCritic",
        "actor_hidden_dims": [256, 256, 256],
        "critic_hidden_dims": [256, 256, 256],
        "activation": "elu",
    },
    "num_steps_per_env": 24,
    "save_interval": 50,
    "empirical_normalization": False,
}

# Create runner (no modification needed!)
runner = OnPolicyRunner(env, train_cfg, log_dir="./logs/mappo")

# Train
runner.learn(num_learning_iterations=1000)
```

### Configuration Options

#### Algorithm Parameters

- `num_agents` (int): Number of agents in the environment
- `centralized_critic` (bool): 
  - `True`: Critic uses global state (recommended for MAPPO)
  - `False`: Each agent has independent critic
- `share_actor` (bool):
  - `True`: All agents share policy parameters (recommended)
  - `False`: Each agent has independent policy

#### Standard PPO Parameters
All standard PPO parameters are supported (see PPO documentation).

## Environment Requirements

Your environment should follow these conventions:

### Observations
```python
# For actor (decentralized)
obs.shape = [num_envs, num_agents, obs_dim]

# For critic
# Centralized: global state
critic_obs.shape = [num_envs, state_dim]
# OR Decentralized: per-agent observations
critic_obs.shape = [num_envs, num_agents, obs_dim]
```

### Actions
```python
# Actions are returned per agent
actions.shape = [num_envs, num_agents, action_dim]
```

### Rewards
```python
# Rewards can be individual or shared
rewards.shape = [num_envs, num_agents, 1]
# OR shared reward
rewards.shape = [num_envs, 1]
```

## Example: Centralized vs Decentralized Critic

### Centralized Critic (Recommended)
```python
train_cfg = {
    "algorithm": {
        "class_name": "MAPPO",
        "num_agents": 4,
        "centralized_critic": True,  # Critic sees global state
        # ...
    }
}

# In your environment:
def get_observations(self):
    # Actor observations: per-agent
    obs = self.get_agent_observations()  # [num_envs, num_agents, obs_dim]
    
    # Critic observations: global state
    extras = {
        "observations": {
            "critic": self.get_global_state()  # [num_envs, state_dim]
        }
    }
    return obs, extras
```

### Decentralized Critic
```python
train_cfg = {
    "algorithm": {
        "class_name": "MAPPO",
        "num_agents": 4,
        "centralized_critic": False,  # Each agent has own critic
        # ...
    }
}

# In your environment:
def get_observations(self):
    # Both actor and critic use local observations
    obs = self.get_agent_observations()  # [num_envs, num_agents, obs_dim]
    extras = {"observations": {}}
    return obs, extras
```

## Comparison with Reference Implementation

This implementation is inspired by the MAPPO paper and similar implementations but adapted to the rsl_rl framework:

| Feature | This Implementation | Reference (mappo_ref.py) |
|---------|---------------------|--------------------------|
| Framework | rsl_rl (Isaac Gym style) | TorchRL (TensorDict) |
| Storage | RolloutStorage | TensorDict |
| Actor Sharing | Supported | Supported via vmap |
| Centralized Critic | Supported | Supported |
| RNN Policies | Supported (inherited from PPO) | Supported |
| Symmetry Loss | Supported (inherited from PPO) | Not included |

## Tips for Multi-Agent Training

1. **Start with Centralized Critic**: It generally performs better as agents can leverage global information during training.

2. **Use Shared Actor**: Parameter sharing reduces variance and improves sample efficiency.

3. **Tune Entropy Coefficient**: Multi-agent settings may need higher entropy to encourage exploration.

4. **Reward Shaping**: Consider using team rewards or a combination of individual and team rewards.

5. **Observation Design**: Make sure each agent's observation includes relevant information about nearby agents.

## Troubleshooting

### Actions not converging
- Increase entropy coefficient
- Try different learning rates
- Check if observations contain necessary information

### Value loss exploding
- Enable `use_clipped_value_loss`
- Reduce learning rate
- Enable observation normalization

### Agents not cooperating
- Use centralized critic
- Add team reward component
- Include other agents in observations

## References

1. Yu et al. "The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games" (2021)
2. Original PPO: Schulman et al. "Proximal Policy Optimization Algorithms" (2017)
