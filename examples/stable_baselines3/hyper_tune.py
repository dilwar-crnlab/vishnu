import gym
import os
import optuna
import pickle
import shutil
import torch
import numpy as np
from tqdm import tqdm
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import MlpPolicy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback


class ActionMaskingWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-100.0):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        valid_actions = self.env.get_action_mask()
        if valid_actions[action] == 0:
            obs = self.env.observation()
            reward = self.penalty
            done = False
            info = {'invalid_action': True}
            return obs, reward, done, info
        obs, reward, done, info = self.env.step(action)
        info['invalid_action'] = False
        return obs, reward, done, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class EpisodeProgressCallback(BaseCallback):
    def __init__(self, total_timesteps: int = 200_00, verbose=0):
        super().__init__(verbose)
        self.eval_rewards = []
        self.episode_count = 0
        self.pbar = None
        self.max_episodes = None
        self.total_timesteps = total_timesteps

    def _on_training_start(self) -> None:
        # Estimate maximum episodes (very rough)
        self.max_episodes = self.total_timesteps // 1000
        self.pbar = tqdm(total=self.max_episodes, desc="Trial Episode Progress", leave=False)

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        if "episode" in info:
            self.episode_count += 1
            self.eval_rewards.append(info["episode"]["r"])
            self.pbar.update(1)
        return True

    def _on_training_end(self) -> None:
        self.pbar.close()

    def get_mean_reward(self):
        return np.mean(self.eval_rewards[-20:]) if self.eval_rewards else -1e6


def make_env(topology_path, log_dir, env_args, monitor_keywords):
    base_env = gym.make('DeepRMSA-v0', **env_args)
    masked_env = ActionMaskingWrapper(base_env, penalty=-100.0)
    return Monitor(masked_env, log_dir, info_keywords=monitor_keywords)


def sample_net_arch(trial):
    n_layers = trial.suggest_int("n_layers", 1, 4)
    return [trial.suggest_categorical(f"layer_{i}", [64, 128, 256, 512]) for i in range(n_layers)]


def optimize_dqn(trial):
    # Sample hyperparameters
    learning_rate = trial.suggest_loguniform("learning_rate", 1e-5, 1e-3)
    gamma = trial.suggest_uniform("gamma", 0.90, 0.999)
    tau = trial.suggest_uniform("tau", 0.8, 1.0)
    buffer_size = trial.suggest_categorical("buffer_size", [50000, 100000, 200000])
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    train_freq = trial.suggest_categorical("train_freq", [1, 4, 8])
    gradient_steps = trial.suggest_categorical("gradient_steps", [1, 4, 8])
    target_update_interval = trial.suggest_categorical("target_update_interval", [250, 500, 1000])
    exploration_fraction = trial.suggest_uniform("exploration_fraction", 0.1, 0.4)
    exploration_final_eps = trial.suggest_uniform("exploration_final_eps", 0.01, 0.1)
    net_arch = sample_net_arch(trial)

    # Topology
    topology_name = 'nsfnet_chen'
    k_paths = 5
    topology_path = f'../topologies/{topology_name}_{k_paths}-paths_new.h5'
    with open(topology_path, 'rb') as f:
        topology = pickle.load(f)

    env_args = dict(
        topology=topology,
        seed=10,
        allow_rejection=False,
        j=5,
        mean_service_holding_time=15,
        mean_service_inter_arrival_time=0.1,
        episode_length=1000,
        num_bands=2
    )

    monitor_keywords = (
        'episode_service_blocking_rate',
        'blocking_reasons_count',
        'network_fragmentation',
        'band_fragmentation',
        'invalid_action',
        'invalid_action_rate',
    )

    log_dir = f"./optuna_trials/trial_{trial.number}/"
    os.makedirs(log_dir, exist_ok=True)
    env = make_env(topology_path, log_dir, env_args, monitor_keywords)

    policy_kwargs = dict(
        net_arch=net_arch,
        activation_fn=torch.nn.ReLU
    )

    model = DQN(
        policy=MlpPolicy,
        env=env,
        verbose=0,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=1000,
        batch_size=batch_size,
        gamma=gamma,
        tau=tau,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        target_update_interval=target_update_interval,
        exploration_fraction=exploration_fraction,
        exploration_initial_eps=1.0,
        exploration_final_eps=exploration_final_eps,
        policy_kwargs=policy_kwargs
    )

    callback = EpisodeProgressCallback(total_timesteps=200_000)
    model.learn(total_timesteps=200_000, callback=callback)
    mean_reward = callback.get_mean_reward()

    env.close()
    shutil.rmtree(log_dir, ignore_errors=True)
    return mean_reward


if __name__ == "__main__":
    n_trials = 10
    study = optuna.create_study(direction="maximize")
    print("🔍 Starting full DQN hyperparameter tuning...\n")

    with tqdm(total=n_trials, desc="Trial Progress") as pbar:
        def wrapped_trial(trial):
            result = optimize_dqn(trial)
            pbar.update(1)
            return result

        study.optimize(wrapped_trial, n_trials=n_trials)

    print("\n✅ Best Trial Found:")
    print(f"  Value: {study.best_trial.value:.4f}")
    print("  Params:")
    for k, v in study.best_trial.params.items():
        print(f"    {k}: {v}")
