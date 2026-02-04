# rsl_rl/runners/multi_agent_runner.py
import os
import torch
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent, EmpiricalNormalization
from rsl_rl.algorithms import PPO, MAPPO

class MultiAgentRunner(OnPolicyRunner):
    """Multi-agent training runner with MAPPO support.
    
    Handles multi-agent environments where:
    - Observations: [num_envs, num_agents, obs_dim]
    - Actions: [num_envs, num_agents, action_dim]
    - Rewards/Dones: [num_envs, num_agents]
    """
    
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        """Initialize multi-agent runner.
        
        Overrides parent to correctly handle multi-agent observation dimensions.
        For multi-agent: obs.shape = [num_envs, num_agents, obs_dim]
        """
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        
        # Extract num_agents from config
        self.num_agents = self.alg_cfg.get("num_agents", 1)

        # resolve dimensions of observations - MULTI-AGENT VERSION
        obs, extras = self.env.get_observations()
        # For multi-agent: obs.shape = [num_envs, num_agents, obs_dim]
        if len(obs.shape) == 3:
            num_obs = obs.shape[2]  # Get obs_dim from third dimension
        else:
            num_obs = obs.shape[1]  # Fallback for single-agent
            
        if "critic" in extras["observations"]:
            critic_obs = extras["observations"]["critic"]
            # Critic obs is [num_envs, critic_obs_dim] (already aggregated)
            num_critic_obs = critic_obs.shape[1]
        else:
            num_critic_obs = num_obs
            
        # Create actor-critic
        actor_critic_class = eval(self.policy_cfg.pop("class_name"))
        actor_critic = actor_critic_class(
            num_obs, num_critic_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # Initialize algorithm (rest is same as parent)
        import rsl_rl
        if self.alg_cfg.get("rnd_cfg") is not None:
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for key 'rnd_state' not found in infos['observations'].")
            num_rnd_state = rnd_state.shape[1]
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        if self.alg_cfg.get("symmetry_cfg") is not None:
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # init algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg = alg_class(actor_critic, device=self.device, **self.alg_cfg)

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.critic_obs_normalizer = EmpiricalNormalization(shape=[num_critic_obs], until=1.0e8).to(self.device)
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)
            self.critic_obs_normalizer = torch.nn.Identity().to(self.device)
            
        # init storage and model
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_critic_obs],
            [self.env.num_actions],
        )

        # Log
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]
        self.logger_type = train_cfg.get("logger", "tensorboard")
    
    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        """Override learn to handle multi-agent reward aggregation during logging."""
        # If single agent, use parent's learn
        if self.num_agents == 1:
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        
        # Multi-agent learning loop with reward aggregation
        # Import here to avoid circular imports
        import time
        from collections import deque
        
        # Initialize logging
        if self.log_dir is not None and self.writer is None:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        
        # Initialize tracking variables
        obs, extras = self.env.get_observations()
        obs = obs.to(self.device)
        if "critic" in extras["observations"]:
            critic_obs = extras["observations"]["critic"].to(self.device)
        else:
            critic_obs = obs
        obs = self.obs_normalizer(obs)
        critic_obs = self.critic_obs_normalizer(critic_obs)
        
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        done_reason_counts = torch.zeros(8, dtype=torch.long, device=self.device)
        
        tot_iter = self.current_learning_iteration + num_learning_iterations
        start_iter = self.current_learning_iteration
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            done_reason_counts.zero_()
            
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    
                    obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                    obs = self.obs_normalizer(obs)
                    if "critic" in infos["observations"]:
                        critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"].to(self.device))
                    else:
                        critic_obs = obs
                    
                    self.alg.process_env_step(rewards, dones, infos)
                    
                    if "log" in infos:
                        ep_infos.append(infos["log"])
                    
                    # Aggregate rewards across agents: [E, A] -> [E]
                    rewards_aggregated = rewards.mean(dim=1)
                    cur_reward_sum += rewards_aggregated
                    cur_episode_length += 1

                    # Track done reasons for logging (count each agent termination and timeout)
                    time_outs = infos.get("time_outs")
                    done_reasons = infos.get("done_reasons")
                    mask = (dones > 0)

                    if time_outs is not None:
                        if time_outs.dim() == 1:
                            time_outs = time_outs.unsqueeze(1).expand_as(dones)
                        mask = mask | (time_outs > 0)
                        if done_reasons is None:
                            done_reasons = torch.zeros_like(dones, dtype=torch.long)
                        else:
                            done_reasons = done_reasons.clone()
                        timeout_mask = time_outs > 0
                        if timeout_mask.any():
                            done_reasons[timeout_mask] = torch.where(
                                done_reasons[timeout_mask] == 0,
                                torch.full_like(done_reasons[timeout_mask], 7, dtype=torch.long),
                                done_reasons[timeout_mask],
                            )

                    if done_reasons is not None and mask.any():
                        dr = done_reasons[mask].to(torch.long).to(self.device)
                        if dr.numel() > 0:
                            binc = torch.bincount(dr, minlength=done_reason_counts.numel())
                            done_reason_counts += binc
                    
                    # Handle episode completion: check if any agent is done
                    dones_any = (dones > 0).any(dim=1)  # [E]
                    new_ids = dones_any.nonzero(as_tuple=False).squeeze(-1)
                    if len(new_ids) > 0:
                        rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                
                stop = time.time()
                collection_time = stop - start
                
                # Learning step
                start = stop
                self.alg.compute_returns(critic_obs)
            
            mean_value_loss, mean_surrogate_loss, mean_entropy, mean_rnd_loss, mean_symmetry_loss = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            
            # Log
            if self.log_dir is not None:
                self.log(locals())
            
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f'model_{it}.pt'))
            
            ep_infos.clear()
        
        self.current_learning_iteration += num_learning_iterations
        self.save(os.path.join(self.log_dir, f'model_{self.current_learning_iteration}.pt'))
        
        return rewbuffer, lenbuffer