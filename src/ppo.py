from numpy import float32
import numpy as np
from tqdm import tqdm
import torch
import gymnasium as gym
from network import FeedForwardNetwork
from torch.distributions import MultivariateNormal
from torch.optim import Adam


class PPO:
    def __init__(self, policy_class, env, **hyperparameters):
        super(PPO, self).__init__()

        assert type(env.observation_space) is gym.spaces.Box
        assert type(env.action_space) is gym.spaces.Box

        self.env = env

        self.hyperparameters(hyperparameters)

        # for training
        self.obs_dim = env.observation_space.shape[0]
        self.act_dim = env.action_space.shape[0]

        # for testing
        # self.obs_dim = env.single_observation_space.shape[0]
        # self.act_dim = env.single_action_space.shape[0]

        # self.obs_dim = env.observation_space
        # self.act_dim = env.action_space

        self.actor = FeedForwardNetwork(self.obs_dim, self.act_dim)
        self.critic = FeedForwardNetwork(self.obs_dim, 1)

        self.cov = torch.full(size=(self.act_dim,), fill_value=0.5)
        self.cov_mat = torch.diag(self.cov)

        self.actor_optim = Adam(self.actor.parameters(), self.lr)
        self.critic_optim = Adam(self.critic.parameters(), self.lr)

    def get_action(self, obs):
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs).float()
        mean = self.actor(obs)
        dist = MultivariateNormal(mean, self.cov_mat)

        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.detach().numpy(), log_prob.detach().numpy()

    def rollout(self):
        batch_obs = []
        batch_act = []
        batch_log_prob = []
        batch_rewards = []
        batch_rewards_to_go = []
        batch_dones = []

        obs, info = self.env.reset()

        for ep_t in range(self.steps_per_env):
            batch_obs.append(obs)

            action, log_prob = self.get_action(obs)
            obs, rew, terminated, truncated, info = self.env.step(action)

            done = terminated | truncated

            batch_rewards.append(rew)
            batch_act.append(action)
            batch_log_prob.append(log_prob)
            batch_dones.append(done)

            # if done:
            # break

        batch_obs = torch.tensor(np.array(batch_obs), dtype=torch.float32).reshape(
            -1, self.obs_dim
        )
        batch_act = torch.tensor(np.array(batch_act), dtype=torch.float32).reshape(
            -1, self.act_dim
        )

        batch_rewards_to_go = self.compute_batch_rtgs(
            batch_rewards, np.array(batch_dones).reshape(-1)
        )

        batch_log_prob = torch.tensor(
            np.array(batch_log_prob), dtype=torch.float32
        ).reshape(-1)

        batch_rewards = np.array(batch_rewards).reshape(-1)

        # batch_log_prob = torch.tensor(batch_log_prob).reshape(-1)

        return (
            batch_obs,
            batch_act,
            batch_rewards_to_go,
            batch_rewards,
            batch_log_prob,
            [self.timesteps_per_batch],
        )

    def compute_batch_rtgs(self, batch_rews, batch_dones):

        rewards_grid = np.array(batch_rews)
        dones_grid = np.array(batch_dones)

        rtgs_grid = np.zeros_like(rewards_grid, dtype=float32)

        disc_rews = np.zeros(rewards_grid.shape[1], dtype=float32)

        for i in reversed(range(rewards_grid.shape[0])):

            disc_rews = rewards_grid[i] + (
                self.gamma * disc_rews * (1.0 - dones_grid[i])
            )

            rtgs_grid[i] = disc_rews

        return torch.tensor(rtgs_grid.reshape(-1), dtype=torch.float32)

    def evaluate(self, batch_obs, batch_act):
        V = torch.squeeze(self.critic(batch_obs))

        mean = self.actor(batch_obs)
        dist = MultivariateNormal(mean, self.cov_mat)
        log_prob = dist.log_prob(batch_act)

        return V, log_prob

    def hyperparameters(self, hyperparameters):
        self.timesteps_per_batch = hyperparameters.get("timesteps_per_batch", 4800)
        self.gamma = hyperparameters.get("gamma", 0.98)
        self.lr = hyperparameters.get("lr", 0.0005)
        self.updates_per_iter = 5
        self.clip = 0.2

        self.steps_per_env = self.timesteps_per_batch // self.env.num_envs
        #       self.render = True

    # self.render_every_i = 10
    #       self.save_freq = 10
    #       self.seed = None
    # for param, val in hyperparameters.items():
    # 	exec('self.' + param + ' = ' + str(val))
    #
    # if self.seed != None:
    # 	assert(type(self.seed) == int)
    # 	torch.manual_seed(self.seed)
    # 	print(f"Successfully set seed to {self.seed}")

    def learn(self, total_timesteps: int):

        pbar = tqdm(total=total_timesteps, desc="training ppo", unit="steps")

        curr_timestep = 0

        while curr_timestep < total_timesteps:
            (
                batch_obs,
                batch_act,
                batch_rewards_to_go,
                batch_rewards,
                batch_log_prob,
                batch_lens,
            ) = self.rollout()

            timesteps_collected = np.sum(batch_lens)

            curr_timestep += timesteps_collected

            pbar.update(timesteps_collected)

            V, _ = self.evaluate(batch_obs, batch_act)

            A_k = batch_rewards_to_go - V.detach()

            A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)

            for _ in range(self.updates_per_iter):
                V, curr_log_prob = self.evaluate(batch_obs, batch_act)
                ratios = torch.exp(curr_log_prob - batch_log_prob)

                surrogate_loss_1 = ratios * A_k
                surrogate_loss_2 = (
                    torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * A_k
                )

                actor_loss = -torch.min(surrogate_loss_1, surrogate_loss_2).mean()

                self.actor_optim.zero_grad()
                actor_loss.backward(retain_graph=True)
                self.actor_optim.step()

                critic_loss = torch.nn.MSELoss()(V, batch_rewards_to_go)

                self.critic_optim.zero_grad()
                critic_loss.backward()
                self.critic_optim.step()

        return 0
