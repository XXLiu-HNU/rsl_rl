# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage import RolloutStorage


class MAPPO(PPO):
    """Multi-Agent Proximal Policy Optimization (MAPPO) algorithm.
    
    Extension of PPO for multi-agent settings with:
    - Decentralized execution: Each agent acts based on its own observation
    - Centralized training: Value function can access global state information
    """

    def __init__(
        self,
        actor_critic,
        num_agents: int = 1,
        centralized_critic: bool = True,
        share_actor: bool = True,
        **kwargs
    ):
        """Initialize MAPPO algorithm.
        
        Args:
            actor_critic: The actor-critic network
            num_agents: Number of agents in the environment
            centralized_critic: If True, critic uses centralized state information;
                              if False, each agent has independent critic
            share_actor: If True, all agents share the same actor parameters;
                        if False, each agent has independent actor
            **kwargs: Additional arguments passed to PPO
        """
        super().__init__(actor_critic, **kwargs)
        self.num_agents = num_agents
        self.centralized_critic = centralized_critic
        self.share_actor = share_actor

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape):
        """Initialize storage for multi-agent rollouts.
        
        For multi-agent scenarios:
        - We flatten agents across environments: treat E*A as independent samples
        - Actor observations: [obs_dim] per agent (after flattening)
        - Actions: [action_dim] per agent (after flattening)
        - Critic observations: 
            * Centralized: [state_dim] (repeated for each agent)
            * Decentralized: [obs_dim] per agent
        """
        # Adjust for multi-agent setting by treating agents as separate environments
        if self.num_agents > 1:
            # Multiply num_envs by num_agents to treat each agent independently
            num_envs = num_envs * self.num_agents
            # Don't modify shapes - they should already be per-agent
            # actor_obs_shape is already [obs_dim], action_shape is already [action_dim]

        # Create RND state shape if needed
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None

        # Initialize rollout storage
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            rnd_state_shape,
            self.device,
        )

    def act(self, obs, critic_obs):
        """Sample actions for all agents.
        
        Args:
            obs: Observations for each agent, shape [num_envs, num_agents, obs_dim]
            critic_obs: Critic observations
                - Centralized: shape [num_envs, state_dim]
                - Decentralized: shape [num_envs, num_agents, obs_dim]
        
        Returns:
            Actions for all agents, shape [num_envs, num_agents, action_dim]
        """
        if self.num_agents > 1:
            # Store hidden states for recurrent policies
            if self.actor_critic.is_recurrent:
                self.transition.hidden_states = self.actor_critic.get_hidden_states()

            # Process each agent
            if self.share_actor:
                # Shared actor: process all agents together
                # Reshape: [num_envs, num_agents, obs_dim] -> [num_envs * num_agents, obs_dim]
                batch_size = obs.shape[0]
                obs_flat = obs.reshape(-1, obs.shape[-1])
                
                # Get actions for all agents
                actions_flat = self.actor_critic.act(obs_flat).detach()
                actions = actions_flat.reshape(batch_size, self.num_agents, -1)
                
                # Get action log probs
                actions_log_prob_flat = self.actor_critic.get_actions_log_prob(actions_flat).detach()
                actions_log_prob = actions_log_prob_flat.reshape(batch_size, self.num_agents, -1)
                
                # Get action mean and std
                action_mean = self.actor_critic.action_mean.reshape(batch_size, self.num_agents, -1).detach()
                action_sigma = self.actor_critic.action_std.reshape(batch_size, self.num_agents, -1).detach()
            else:
                # Independent actors: process each agent separately
                actions_list = []
                actions_log_prob_list = []
                action_mean_list = []
                action_sigma_list = []
                
                for i in range(self.num_agents):
                    agent_obs = obs[:, i, :]
                    agent_action = self.actor_critic.act(agent_obs).detach()
                    actions_list.append(agent_action)
                    actions_log_prob_list.append(
                        self.actor_critic.get_actions_log_prob(agent_action).detach()
                    )
                    action_mean_list.append(self.actor_critic.action_mean.detach())
                    action_sigma_list.append(self.actor_critic.action_std.detach())
                
                actions = torch.stack(actions_list, dim=1)
                actions_log_prob = torch.stack(actions_log_prob_list, dim=1)
                action_mean = torch.stack(action_mean_list, dim=1)
                action_sigma = torch.stack(action_sigma_list, dim=1)

            # Evaluate critic (centralized or decentralized)
            if self.centralized_critic:
                # Centralized critic: single value for all agents
                values = self.actor_critic.evaluate(critic_obs).detach()
                # Expand to match per-agent shape: [num_envs, 1] -> [num_envs, num_agents, 1]
                values = values.unsqueeze(1).expand(-1, self.num_agents, -1)
            else:
                # Decentralized critic: value per agent
                batch_size = critic_obs.shape[0]
                critic_obs_flat = critic_obs.reshape(-1, critic_obs.shape[-1])
                values_flat = self.actor_critic.evaluate(critic_obs_flat).detach()
                values = values_flat.reshape(batch_size, self.num_agents, -1)

            # Store transition data
            self.transition.actions = actions
            self.transition.values = values
            self.transition.actions_log_prob = actions_log_prob
            self.transition.action_mean = action_mean
            self.transition.action_sigma = action_sigma
            self.transition.observations = obs
            self.transition.critic_observations = critic_obs

            return actions
        else:
            # Single agent: use standard PPO behavior
            return super().act(obs, critic_obs)

    def process_env_step(self, rewards, dones, infos):
        """Process environment step and store transition data.
        
        Handles multi-agent rewards, dones, and timeouts properly.
        
        Args:
            rewards: shape [num_envs, num_agents]
            dones: shape [num_envs, num_agents]
            infos: dict with 'time_outs' of shape [num_envs, num_agents]
        """
        if self.num_agents > 1:
            # Multi-agent processing
            # rewards: [E, A], dones: [E, A]
            # For storage, we need to flatten to [E*A] since storage treats each agent independently
            batch_size = rewards.shape[0]
            
            # Flatten: [E, A] -> [E*A]
            rewards_flat = rewards.reshape(-1)
            dones_flat = dones.reshape(-1)
            
            # Handle timeouts for multi-agent case
            if 'time_outs' in infos:
                time_outs = infos['time_outs']  # [E, A]
                time_outs_flat = time_outs.reshape(-1, 1)  # [E*A, 1]
                # values shape is [E, A, 1], flatten to [E*A, 1]
                values_flat = self.transition.values.reshape(-1, 1)
                # Add bootstrap value for timeout episodes
                rewards_flat = rewards_flat + self.gamma * torch.squeeze(values_flat * time_outs_flat.to(self.device), -1)
            
            # Update transition with flattened data
            self.transition.rewards = rewards_flat
            self.transition.dones = dones_flat
            
            # Flatten other transition data to match [E*A] format
            # observations: [E, A, obs_dim] -> [E*A, obs_dim]
            self.transition.observations = self.transition.observations.reshape(-1, self.transition.observations.shape[-1])
            # actions: [E, A, action_dim] -> [E*A, action_dim]
            self.transition.actions = self.transition.actions.reshape(-1, self.transition.actions.shape[-1])
            # values: [E, A, 1] -> [E*A, 1]
            self.transition.values = self.transition.values.reshape(-1, 1)
            # actions_log_prob: [E, A, 1] -> [E*A, 1]
            self.transition.actions_log_prob = self.transition.actions_log_prob.reshape(-1, 1)
            # action_mean: [E, A, action_dim] -> [E*A, action_dim]
            self.transition.action_mean = self.transition.action_mean.reshape(-1, self.transition.action_mean.shape[-1])
            # action_sigma: [E, A, action_dim] -> [E*A, action_dim]
            self.transition.action_sigma = self.transition.action_sigma.reshape(-1, self.transition.action_sigma.shape[-1])
            
            # Critic observations handling
            if self.centralized_critic:
                # Centralized: [E, critic_dim], need to repeat for each agent -> [E*A, critic_dim]
                self.transition.critic_observations = self.transition.critic_observations.unsqueeze(1).expand(
                    -1, self.num_agents, -1
                ).reshape(-1, self.transition.critic_observations.shape[-1])
            else:
                # Decentralized: [E, A, critic_dim] -> [E*A, critic_dim]
                self.transition.critic_observations = self.transition.critic_observations.reshape(
                    -1, self.transition.critic_observations.shape[-1]
                )
            
            # Store transition
            self.storage.add_transitions(self.transition)
            self.transition.clear()
        else:
            # Single agent: use standard PPO behavior
            super().process_env_step(rewards, dones, infos)

    def compute_returns(self, last_critic_obs):
        """Compute returns and advantages for all agents.
        
        For centralized critic: compute returns using shared value function
        For decentralized critic: compute returns per agent
        
        Args:
            last_critic_obs: shape [E, critic_dim] for centralized or [E, A, critic_dim] for decentralized
        """
        if self.num_agents > 1:
            if self.centralized_critic:
                # Centralized: single value prediction per env, need to repeat for each agent
                # last_critic_obs: [E, critic_dim]
                last_values = self.actor_critic.evaluate(last_critic_obs).detach()  # [E, 1]
                # Repeat for each agent: [E, 1] -> [E, A, 1] -> [E*A, 1]
                last_values = last_values.unsqueeze(1).expand(-1, self.num_agents, -1).reshape(-1, 1)
            else:
                # Decentralized: value per agent
                # last_critic_obs: [E, A, critic_dim]
                batch_size = last_critic_obs.shape[0]
                critic_obs_flat = last_critic_obs.reshape(-1, last_critic_obs.shape[-1])  # [E*A, critic_dim]
                last_values = self.actor_critic.evaluate(critic_obs_flat).detach()  # [E*A, 1]

            # Compute returns using GAE
            self.storage.compute_returns(
                last_values, self.gamma, self.lam, 
                normalize_advantage=not self.normalize_advantage_per_mini_batch
            )
        else:
            # Single agent: use standard PPO behavior
            super().compute_returns(last_critic_obs)

    def update(self):
        """Update actor and critic networks using collected rollouts.
        
        In MAPPO:
        - Actor update: per-agent policy gradient with shared or independent parameters
        - Critic update: centralized or decentralized value function learning
        """
        if self.num_agents == 1:
            # Single agent: use standard PPO update
            return super().update()

        # Multi-agent update
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        
        # RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
            
        # Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # Generate mini batches
        if self.actor_critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )
        else:
            generator = self.storage.mini_batch_generator(
                self.num_mini_batches, self.num_learning_epochs
            )

        # Iterate over mini batches
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
        ) in generator:

            # Normalize advantages per mini batch if needed
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                        advantages_batch.std() + 1e-8
                    )

            # Data is already flattened ([batch_size, dim]) since we treat E*A as num_envs
            # No need to reshape - use directly
            obs_flat = obs_batch
            actions_flat = actions_batch
            old_actions_log_prob_flat = old_actions_log_prob_batch
            old_mu_flat = old_mu_batch
            old_sigma_flat = old_sigma_batch
            advantages_flat = advantages_batch

            # Compute new action log probs and values
            if self.share_actor:
                # Shared actor: process all agents together (already flattened)
                self.actor_critic.act(obs_flat, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_flat = self.actor_critic.get_actions_log_prob(actions_flat)
                mu_flat = self.actor_critic.action_mean
                sigma_flat = self.actor_critic.action_std
                entropy_flat = self.actor_critic.entropy
            else:
                # Independent actors would require separate forward passes per agent
                raise NotImplementedError("Independent actors not yet implemented in update()")

            # Critic evaluation
            if self.centralized_critic:
                # Centralized critic - critic_obs_batch is already [batch_size, critic_dim]
                # where batch_size = mini_batch_size (subset of E*A)
                # We need to de-flatten to get per-env indices, then evaluate
                # But since critic_obs was already replicated in process_env_step, we can use it directly
                value_flat = self.actor_critic.evaluate(
                    critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
                )
                returns_flat = returns_batch
            else:
                # Decentralized critic
                value_flat = self.actor_critic.evaluate(
                    critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
                )
                returns_flat = returns_batch

            # Surrogate loss (policy loss)
            ratio = torch.exp(actions_log_prob_flat - torch.squeeze(old_actions_log_prob_flat))
            surrogate = -torch.squeeze(advantages_flat) * ratio
            surrogate_clipped = -torch.squeeze(advantages_flat) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                target_values_flat = target_values_batch  # Already flat
                value_clipped = target_values_flat + (value_flat - target_values_flat).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_flat - returns_flat).pow(2)
                value_losses_clipped = (value_clipped - returns_flat).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_flat - value_flat).pow(2).mean()

            # Total loss
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_flat.mean()

            # RND loss
            if self.rnd:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch)
                mseloss = nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding.detach())

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # RND optimizer step
            if self.rnd_optimizer:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()
                self.rnd_optimizer.step()

            # Accumulate losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_flat.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()

        # Average losses
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear storage
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_entropy, mean_rnd_loss, mean_symmetry_loss