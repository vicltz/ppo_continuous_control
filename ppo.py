import numpy as np
import random
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim

LR = 2e-4  # learning rate
NUM_ITERATIONS = 150  # number of iterations of training
NUM_STEPS = 1000  # number of timesteps per iteration
NUM_EPOCHS = 4  # number of epochs per iteration
MINIBATCH_SIZE = 64  # minibatch size
GAMMA = 0.99  # discount factor
LAMBDA = 0.95  # GAE lambda
EPS_CLIP = 0.2  # clip parameter for PPO
ENTROPY_COEF = 0.01  # entropy coefficient
MAX_GRAD_NORM = 0.5  # gradient clipping

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
device = "cpu"  # Force CPU due to incompatibility between Unity ML-Agents and PyTorch on new GPU


class PPOAgent(nn.Module):
    def __init__(self, state_size, action_size, seed):
        super().__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)

        # Actor-Critic Networks
        self.policy_mean = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size),
        )
        # Policy Standard Deviation
        # saving the log is a common trick to ensure std is always positive
        # it is also convenient when reused, and numerically better.

        self.policy_std_log = nn.Parameter(torch.zeros(action_size))
        self.critic = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, state, action=None, deterministic=False):
        mean = self.policy_mean(state)
        # FIX ; clamp the std to prevent it from becoming too small or too large
        std_log = torch.clamp(self.policy_std_log, -2.0, 0.5)
        std = torch.exp(std_log)
        dist = torch.distributions.Normal(mean, std)
        # for robotics task on deployment, we want to use the mean action (deterministic)
        # but during training we want to explore, so we sample from the distribution (stochastic)
        # if action is provided, we use it to compute log_prob and value, otherwise we sample from the distribution
        # (useful after we have collected a batch of data, we can compute the log_prob and value for the actions we took in the environment)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.get_value(state)
        # entropy is used to encourage exploration, it measures the randomness of the policy
        # formula: H = -sum(p(x) * log(p(x))) where p(x) is the probability of action x under the policy
        # sum over action dimensions to get the total entropy of the action distribution -> scalar
        entropy = dist.entropy().sum(1)
        return action, log_prob, entropy, value

    def forward(self, x, deterministic=True):
        action, _, _, _ = self.get_action_and_value(x, deterministic)
        return action


def ppo(env):
    brain_name = env.brain_names[0]
    brain = env.brains[brain_name]
    env_info = env.reset(train_mode=True)[brain_name]
    num_agents = len(env_info.agents)
    states = env_info.vector_observations
    state_size = states.shape[1]
    action_size = brain.vector_action_space_size

    agent = PPOAgent(state_size=state_size, action_size=action_size, seed=0).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=LR)

    obs = torch.zeros((NUM_STEPS, num_agents, state_size), device=device)
    actions = torch.zeros((NUM_STEPS, num_agents, action_size), device=device)
    log_probs = torch.zeros((NUM_STEPS, num_agents), device=device)
    rewards = torch.zeros((NUM_STEPS, num_agents), device=device)
    dones = torch.zeros((NUM_STEPS, num_agents), device=device)
    values = torch.zeros((NUM_STEPS, num_agents), device=device)

    next_obs = torch.Tensor(states).to(device)
    next_dones = torch.zeros((num_agents,), device=device)
    episode_scores = np.zeros(num_agents)


    logs = {
    'policy_loss': [],
    'value_loss': [],
    'entropy_loss': [],
    'score': [],
    }

    scores_window = deque(maxlen=100)

    print(f"Starting training for {NUM_ITERATIONS} iterations...")
    print(f"Device: {device}, Agents: {num_agents}")

    for iteration in range(1, NUM_ITERATIONS + 1):
        # Rollout phase: collecting data by interacting with the environment using the current policy
        # steps correspond to time steps in the environment, not gradient update steps
        for step in range(NUM_STEPS):
            obs[step] = next_obs
            dones[step] = next_dones
            with torch.no_grad():
                action, log_prob, _, value = agent.get_action_and_value(obs[step])
                values[step] = value.flatten()
            actions[step] = action
            log_probs[step] = log_prob
            action_np = np.clip(action.cpu().numpy(), -1, 1)
            env_info = env.step(action_np)[brain_name]
            next_obs = torch.Tensor(env_info.vector_observations).to(device)
            next_dones = torch.Tensor(env_info.local_done).to(device)
            rewards[step] = torch.Tensor(env_info.rewards).to(device)
            episode_scores += env_info.rewards
            if np.any(env_info.local_done):
                for i, done in enumerate(env_info.local_done):
                    if done:
                        scores_window.append(episode_scores[i])
                        episode_scores[i] = 0

        # Compute advantages and returns using GAE
        with torch.no_grad():
            next_value = agent.get_value(next_obs).flatten()
            advantages = torch.zeros_like(rewards)
            last_advantage = 0
            for t in reversed(range(NUM_STEPS)):
                mask = 1.0 - dones[t]
                delta = rewards[t] + GAMMA * next_value * mask - values[t]
                advantages[t] = last_advantage = (
                    delta + GAMMA * LAMBDA * mask * last_advantage
                )
                next_value = values[t]
            returns = advantages + values

        
        # Now, we have all the data we need to perform multiple epochs of optimization on the collected batch of data
        # We will use mini-batches to update the policy and value networks

        batch_obs = obs.reshape(-1, state_size)
        batch_actions = actions.reshape(-1, action_size)
        batch_log_probs = log_probs.reshape(-1)
        batch_returns = returns.reshape(-1)
        batch_advantages = advantages.reshape(-1)
        BATCHSIZE = int(num_agents * NUM_STEPS)

        sum_policy_loss = sum_value_loss = sum_entropy_loss = 0

        for epoch in range(NUM_EPOCHS):
            # remove temporal correlation by shuffling the batch indices before creating mini-batches
            # avoid gradient bias
            batch_shuffled_indices = torch.randperm(BATCHSIZE, device=device)
            for start in range(0, BATCHSIZE, MINIBATCH_SIZE):
                end = start + MINIBATCH_SIZE
                minibatch_indices = batch_shuffled_indices[start:end]
                _, new_log_prob, entropy, new_value = agent.get_action_and_value(
                    batch_obs[minibatch_indices], batch_actions[minibatch_indices]
                )
                log_ratio = new_log_prob - batch_log_probs[minibatch_indices]
                ratio = log_ratio.exp()
                minibatch_advantages = batch_advantages[minibatch_indices]

                # we could normalize the advantages here, but it is not strictly necessary   
                # max and -1 come from the fact that pytorch minimize the loss, but we want to maximize the objective
                # so we take the negative of the objective as the loss
                pg_loss1 = -minibatch_advantages * ratio
                pg_loss2 = -minibatch_advantages * torch.clamp(
                    ratio, 1 - EPS_CLIP, 1 + EPS_CLIP
                )
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()
                # we could use value clipping here as well, but it is not strictly necessary
                value_loss = (
                    0.5
                    * (
                        (new_value.squeeze() - batch_returns[minibatch_indices]) ** 2
                    ).mean()
                )
                entropy_loss = -entropy.mean()
                loss = policy_loss + value_loss + ENTROPY_COEF * entropy_loss

                sum_policy_loss += policy_loss.item()
                sum_value_loss += value_loss.item()
                sum_entropy_loss += entropy_loss.item()

                optimizer.zero_grad()
                loss.backward()
                # we choose to clip gradients here to prevent them from exploding
                # which can destabilize training
                torch.nn.utils.clip_grad_norm_(
                    agent.parameters(), MAX_GRAD_NORM
                )  
                optimizer.step()

        # Print statistics after all epochs
        num_updates = (BATCHSIZE // MINIBATCH_SIZE) * NUM_EPOCHS
        avg_score = np.mean(scores_window) if len(scores_window) > 0 else 0.0

        # Store metrics for plotting
        avg_policy_loss = sum_policy_loss / num_updates
        avg_value_loss = sum_value_loss / num_updates
        avg_entropy_loss = sum_entropy_loss / num_updates

        logs['policy_loss'].append(avg_policy_loss)
        logs['value_loss'].append(avg_value_loss)
        logs['entropy_loss'].append(avg_entropy_loss)
        logs['score'].append(avg_score)

        if iteration % 10 == 0:
            std = torch.exp(torch.clamp(agent.policy_std_log, -2.0, 0.5)).mean().item()
            print(f"Iter {iteration}, Score: {avg_score:.2f}, Std: {std:.3f}")
        if iteration % 50 == 0:
            torch.save(agent.state_dict(), f"ppo_iter_{iteration}.pth")

    return agent, scores_window, logs
