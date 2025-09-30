import os
import pickle
import time
from collections import defaultdict
from typing import Dict, Any

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm.auto import tqdm

# Deep RL libraries - Standard SB3 (requires version <= 1.8.0 for gym support)
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import MlpPolicy as DQNMlpPolicy
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import gym
import torch

print("=" * 60)
print("Stable Baselines3 DQN with Manual Action Masking")
print("=" * 60)

# Check versions
import stable_baselines3
print(f"SB3 version: {stable_baselines3.__version__}")
print(f"Gym version: {gym.__version__}")
print(f"PyTorch version: {torch.__version__}")

# Verify SB3 version compatibility
sb3_version = tuple(map(int, stable_baselines3.__version__.split('.')[:2]))
if sb3_version > (1, 8):
    print("\nWARNING: Your SB3 version may not be compatible with old gym!")
    print("Please run: pip install stable-baselines3==1.8.0")
    print("=" * 60)
else:
    print("SB3 version is compatible with gym")
    print("=" * 60)


class ActionMaskingWrapper(gym.Wrapper):
    """
    Wrapper that applies action masking by penalizing invalid actions.
    Compatible with both gym and gymnasium.
    """
    
    def __init__(self, env, penalty=-100.0):
        super().__init__(env)
        self.penalty = penalty
        self.invalid_action_count = 0
        self.total_action_count = 0
        self.last_action_mask = None
        
        # Ensure observation and action spaces are properly inherited
        self.observation_space = env.observation_space
        self.action_space = env.action_space
    
    def step(self, action):
        """Execute action with validity checking"""
        self.total_action_count += 1
        
        # Get valid action mask for current state
        valid_actions = self.env.get_action_mask()
        self.last_action_mask = valid_actions
        
        # Check if action is invalid
        if valid_actions[action] == 0:
            self.invalid_action_count += 1
            
            # Get current observation without changing state
            obs = self.env.observation()
            
            # Return large penalty
            reward = self.penalty
            done = False
            info = {
                'invalid_action': True,
                'invalid_action_rate': self.invalid_action_count / self.total_action_count,
                'valid_action_mask': valid_actions
            }
            
            # Don't progress environment state for invalid actions
            return obs, reward, done, info
        
        # Valid action - proceed normally
        obs, reward, done, info = self.env.step(action)
        
        # Ensure these keys are always present in info
        if 'invalid_action' not in info:
            info['invalid_action'] = False
        if 'invalid_action_rate' not in info:
            info['invalid_action_rate'] = self.invalid_action_count / self.total_action_count
        if 'valid_action_mask' not in info:
            info['valid_action_mask'] = valid_actions
        
        return obs, reward, done, info
    
    def reset(self, **kwargs):
        """Reset environment and counters"""
        self.invalid_action_count = 0
        self.total_action_count = 0
        self.last_action_mask = None
        return self.env.reset(**kwargs)
    
    def get_action_mask(self):
        """Get action mask from wrapped environment"""
        if hasattr(self.env, 'get_action_mask'):
            return self.env.get_action_mask()
        return np.ones(self.action_space.n)


class ComprehensiveTrainingCallback(BaseCallback):
    """
    Enhanced callback with real-time plotting, comprehensive monitoring, and invalid action tracking
    """
    def __init__(self, check_freq: int, log_dir: str, total_timesteps: int, verbose=1, 
                 show_plot: bool=True, plot_every_episode: bool=True, save_freq: int=10000):
        super(ComprehensiveTrainingCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.total_timesteps = total_timesteps
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf
        self.show_plot = show_plot
        self.plot_every_episode = plot_every_episode
        self.save_freq = save_freq
        
        # Metrics tracking
        self.episode_rewards = []
        self.episode_blocking_rates = []
        self.episode_lengths = []
        self.blocking_reasons_history = []
        self.recent_blocking_breakdown = defaultdict(list)
        
        # Fragmentation tracking
        self.network_fragmentation_history = []
        self.band_fragmentation_history = defaultdict(list)
        
        # Invalid action tracking
        self.invalid_action_count = 0
        self.total_action_count = 0
        
        # Progress bar
        self.pbar = None
        self.last_timestep = 0
        self.episode_count = 0
        
        # Live plotting setup
        if self.show_plot:
            plt.ion()
            self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 10))
            self.fig.suptitle('Deep RMSA DQN Training - Action Masking Enabled', fontsize=16)
        
    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
        
        self.pbar = tqdm(
            total=self.total_timesteps,
            desc="DQN Training (Masked)",
            unit="steps",
            ncols=180,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
        )
        
        self.metrics_file = os.path.join(self.log_dir, 'detailed_metrics.csv')
        with open(self.metrics_file, 'w') as f:
            f.write('timestep,episode,reward,blocking_rate,invalid_action_rate,'
                   'spectrum_unavailable_rate,osnr_threshold_rate,osnr_interference_rate,'
                   'path_length_rate,no_modulation_rate,episode_length,mean_reward_100,best_reward,'
                   'network_fragmentation,c_band_fragmentation,l_band_fragmentation\n')

    def _on_step(self) -> bool:
        self.total_action_count += 1
        
        # Track invalid actions from info
        info = self.locals.get('infos', [{}])[0]
        if info.get('invalid_action', False):
            self.invalid_action_count += 1
        
        # Update progress bar
        if self.pbar is not None:
            current_timestep = self.num_timesteps
            progress_delta = current_timestep - self.last_timestep
            self.last_timestep = current_timestep
            
            postfix_dict = {
                'Ep': self.episode_count,
                'BestRwrd': f'{self.best_mean_reward:.2f}',
            }
            
            if len(self.episode_rewards) > 0:
                postfix_dict['LastRwd'] = f'{self.episode_rewards[-1]:.2f}'
                postfix_dict['AvgRwd'] = f'{np.mean(self.episode_rewards[-10:]):.2f}'
            if len(self.episode_blocking_rates) > 0:
                postfix_dict['BP'] = f'{self.episode_blocking_rates[-1]:.4f}'
            if self.total_action_count > 0:
                invalid_rate = self.invalid_action_count / self.total_action_count
                postfix_dict['Inv%'] = f'{invalid_rate*100:.2f}'
            
            self.pbar.set_postfix(postfix_dict)
            self.pbar.update(progress_delta)
        
        # Collect episode data if episode just finished
        if self.locals.get('dones', [False])[0]:
            self.episode_count += 1
            
            if 'episode' in info:
                episode_info = info['episode']
                self.episode_rewards.append(episode_info['r'])
                self.episode_lengths.append(episode_info['l'])
            
            if 'network_fragmentation' in info:
                self.network_fragmentation_history.append(info['network_fragmentation'])
            
            if 'band_fragmentation' in info:
                band_frag = info['band_fragmentation']
                for band_id, frag_value in band_frag.items():
                    self.band_fragmentation_history[band_id].append(frag_value)
            
            if 'blocking_reasons_count' in info:
                self.blocking_reasons_history.append(info['blocking_reasons_count'].copy())
                
                total_processed = info['blocking_reasons_count'].get('total_blocked', 0) + \
                                info['blocking_reasons_count'].get('total_accepted', 0)
                
                if total_processed > 0:
                    for reason in ['invalid_action', 'spectrum_unavailable', 'osnr_threshold_violation', 
                                 'osnr_interference_violation', 'path_length_exceeded', 'no_modulation_available']:
                        rate = info['blocking_reasons_count'].get(reason, 0) / total_processed
                        self.recent_blocking_breakdown[reason].append(rate)
                        
                        if len(self.recent_blocking_breakdown[reason]) > 100:
                            self.recent_blocking_breakdown[reason].pop(0)
            
            if 'episode_service_blocking_rate' in info:
                self.episode_blocking_rates.append(info['episode_service_blocking_rate'])
            
            if self.plot_every_episode and self.show_plot and len(self.episode_rewards) > 5:
                self._update_real_time_plots()

        # Save model periodically
        if self.n_calls % self.save_freq == 0:
            model_path = os.path.join(self.log_dir, f'model_checkpoint_{self.n_calls}')
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"\nSaved checkpoint at timestep {self.n_calls}")

        if self.n_calls % self.check_freq == 0:
            self._check_and_save_best_model()
            self._log_detailed_metrics()

        return True
    
    def on_training_end(self) -> None:
        if self.pbar is not None:
            self.pbar.close()
        print("\nDQN Training completed!")
        if self.total_action_count > 0:
            print(f"Invalid action rate: {self.invalid_action_count/self.total_action_count*100:.2f}%")
        
        self._generate_final_analysis()
    
    def _update_real_time_plots(self):
        """Update plots in real-time after each episode"""
        try:
            for ax in self.axes.flat:
                ax.clear()
            
            num_episodes = len(self.episode_rewards)
            episodes_x = list(range(1, num_episodes + 1))
            
            if num_episodes >= 5:
                # Plot 1: Episode Reward
                self.axes[0, 0].plot(episodes_x, self.episode_rewards, 'b-', alpha=0.3, linewidth=1)
                
                if num_episodes > 20:
                    window = min(20, num_episodes // 5)
                    rewards_smooth = pd.Series(self.episode_rewards).rolling(window, min_periods=1).mean()
                    self.axes[0, 0].plot(episodes_x, rewards_smooth, 'b-', linewidth=2)
                
                self.axes[0, 0].set_title('Episode Reward', fontsize=12, fontweight='bold')
                self.axes[0, 0].set_xlabel('Episode')
                self.axes[0, 0].set_ylabel('Reward')
                self.axes[0, 0].grid(True, alpha=0.3)
                
                # Plot 2: Blocking rate
                if self.episode_blocking_rates:
                    self.axes[0, 1].plot(episodes_x[:len(self.episode_blocking_rates)], 
                                        self.episode_blocking_rates, 'r-', alpha=0.6, linewidth=1)
                    
                    if len(self.episode_blocking_rates) > 20:
                        window = min(20, len(self.episode_blocking_rates) // 5)
                        blocking_smooth = pd.Series(self.episode_blocking_rates).rolling(window, min_periods=1).mean()
                        self.axes[0, 1].plot(episodes_x[:len(self.episode_blocking_rates)], 
                                           blocking_smooth, 'r-', linewidth=2)
                    
                    self.axes[0, 1].set_title('Episode Blocking Rate', fontsize=12, fontweight='bold')
                    self.axes[0, 1].set_xlabel('Episode')
                    self.axes[0, 1].set_ylabel('Blocking Rate')
                    self.axes[0, 1].grid(True, alpha=0.3)
                
                # Plot 3: Network fragmentation
                if self.network_fragmentation_history:
                    frag_episodes = list(range(1, len(self.network_fragmentation_history) + 1))
                    self.axes[0, 2].plot(frag_episodes, self.network_fragmentation_history, 
                                        'purple', alpha=0.6, linewidth=1)
                    
                    if len(self.network_fragmentation_history) > 20:
                        window = min(20, len(self.network_fragmentation_history) // 5)
                        frag_smooth = pd.Series(self.network_fragmentation_history).rolling(window, min_periods=1).mean()
                        self.axes[0, 2].plot(frag_episodes, frag_smooth, 'purple', linewidth=2)
                    
                    self.axes[0, 2].set_title('Network Fragmentation', fontsize=12, fontweight='bold')
                    self.axes[0, 2].set_xlabel('Episode')
                    self.axes[0, 2].set_ylabel('RMS Fragmentation')
                    self.axes[0, 2].grid(True, alpha=0.3)
                
                # Plot 4: Blocking reasons
                if self.recent_blocking_breakdown:
                    reasons = list(self.recent_blocking_breakdown.keys())
                    recent_rates = [np.mean(self.recent_blocking_breakdown[reason][-50:]) 
                                  if len(self.recent_blocking_breakdown[reason]) >= 10 else 0 
                                  for reason in reasons]
                    
                    colors = plt.cm.Set3(np.linspace(0, 1, len(reasons)))
                    bars = self.axes[1, 0].bar(range(len(reasons)), recent_rates, color=colors, alpha=0.8)
                    self.axes[1, 0].set_title('Blocking Reasons (50 Ep)', fontsize=12, fontweight='bold')
                    self.axes[1, 0].set_xlabel('Reason')
                    self.axes[1, 0].set_ylabel('Rate')
                    self.axes[1, 0].set_xticks(range(len(reasons)))
                    self.axes[1, 0].set_xticklabels([r.replace('_', '\n') for r in reasons], 
                                                   rotation=45, ha='right', fontsize=8)
                    self.axes[1, 0].grid(True, alpha=0.3)
                
                # Plot 5: Per-band fragmentation
                if self.band_fragmentation_history:
                    for band_id, frag_history in self.band_fragmentation_history.items():
                        if frag_history:
                            band_episodes = list(range(1, len(frag_history) + 1))
                            band_name = 'C-band' if band_id == 0 else 'L-band'
                            color = 'blue' if band_id == 0 else 'orange'
                            
                            self.axes[1, 1].plot(band_episodes, frag_history, color=color, alpha=0.4, linewidth=1)
                            
                            if len(frag_history) > 20:
                                window = min(20, len(frag_history) // 5)
                                band_smooth = pd.Series(frag_history).rolling(window, min_periods=1).mean()
                                self.axes[1, 1].plot(band_episodes, band_smooth, 
                                                   label=band_name, linewidth=2, color=color)
                            else:
                                self.axes[1, 1].plot(band_episodes, frag_history, 
                                                   label=band_name, linewidth=2, color=color)
                    
                    self.axes[1, 1].set_title('Per-Band Fragmentation', fontsize=12, fontweight='bold')
                    self.axes[1, 1].set_xlabel('Episode')
                    self.axes[1, 1].set_ylabel('RMS Fragmentation')
                    self.axes[1, 1].legend(fontsize=10)
                    self.axes[1, 1].grid(True, alpha=0.3)
                
                # Plot 6: Performance summary
                if num_episodes > 10:
                    recent_window = min(100, num_episodes)
                    mean_reward = np.mean(self.episode_rewards[-recent_window:])
                    mean_blocking = np.mean(self.episode_blocking_rates[-recent_window:]) if self.episode_blocking_rates else 0
                    mean_frag = np.mean(self.network_fragmentation_history[-recent_window:]) if self.network_fragmentation_history else 0
                    invalid_rate = self.invalid_action_count / self.total_action_count if self.total_action_count > 0 else 0
                    
                    metrics = [f'Reward\n({recent_window})', f'Blocking\n({recent_window})', 
                              f'Frag\n({recent_window})', 'Invalid\nRate']
                    values = [mean_reward, mean_blocking, mean_frag, invalid_rate]
                    colors = ['green', 'red', 'purple', 'orange']
                    
                    bars = self.axes[1, 2].bar(metrics, values, color=colors, alpha=0.7)
                    self.axes[1, 2].set_title(f'Summary (Ep {num_episodes})', fontsize=12, fontweight='bold')
                    self.axes[1, 2].set_ylabel('Value')
                    
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        label = f'{value:.3f}' if abs(value) < 1 else f'{value:.1f}'
                        y_pos = height + abs(height)*0.02 if height >= 0 else height - abs(height)*0.02
                        va = 'bottom' if height >= 0 else 'top'
                        
                        self.axes[1, 2].text(bar.get_x() + bar.get_width()/2., y_pos, label, 
                                           ha='center', va=va, fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            if self.verbose > 0:
                print(f"\nPlotting error: {e}")
    
    def _check_and_save_best_model(self):
        try:
            if len(self.episode_rewards) > 0:
                recent_window = min(100, len(self.episode_rewards))
                mean_reward = np.mean(self.episode_rewards[-recent_window:])
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"\nNew best! Reward: {mean_reward:.4f}")
                    self.model.save(self.save_path)
        except Exception as e:
            if self.verbose > 0:
                print(f"Error saving model: {e}")
    
    def _log_detailed_metrics(self):
        try:
            if len(self.episode_rewards) > 0:
                current_reward = self.episode_rewards[-1]
                current_blocking = self.episode_blocking_rates[-1] if self.episode_blocking_rates else 0
                recent_window = min(100, len(self.episode_rewards))
                mean_reward_100 = np.mean(self.episode_rewards[-recent_window:])
                episode_length = self.episode_lengths[-1] if self.episode_lengths else 0
                
                current_network_frag = self.network_fragmentation_history[-1] if self.network_fragmentation_history else 0
                c_band_frag = self.band_fragmentation_history[0][-1] if self.band_fragmentation_history.get(0) else 0
                l_band_frag = self.band_fragmentation_history[1][-1] if self.band_fragmentation_history.get(1) else 0
                
                invalid_rate = self.invalid_action_count / self.total_action_count if self.total_action_count > 0 else 0
                
                blocking_rates = {}
                for reason in ['spectrum_unavailable', 'osnr_threshold_violation', 
                             'osnr_interference_violation', 'path_length_exceeded', 'no_modulation_available']:
                    if self.recent_blocking_breakdown.get(reason):
                        blocking_rates[f'{reason}_rate'] = np.mean(self.recent_blocking_breakdown[reason][-10:])
                    else:
                        blocking_rates[f'{reason}_rate'] = 0.0
                
                with open(self.metrics_file, 'a') as f:
                    f.write(f"{self.num_timesteps},{len(self.episode_rewards)},{current_reward:.6f},"
                           f"{current_blocking:.6f},{invalid_rate:.6f},"
                           f"{blocking_rates.get('spectrum_unavailable_rate', 0):.6f},"
                           f"{blocking_rates.get('osnr_threshold_violation_rate', 0):.6f},"
                           f"{blocking_rates.get('osnr_interference_violation_rate', 0):.6f},"
                           f"{blocking_rates.get('path_length_exceeded_rate', 0):.6f},"
                           f"{blocking_rates.get('no_modulation_available_rate', 0):.6f},"
                           f"{episode_length},{mean_reward_100:.6f},{self.best_mean_reward:.6f},"
                           f"{current_network_frag:.6f},{c_band_frag:.6f},{l_band_frag:.6f}\n")
        except Exception as e:
            if self.verbose > 0:
                print(f"Error logging: {e}")
    
    def _generate_final_analysis(self):
        """Generate final analysis plots"""
        try:
            if len(self.episode_rewards) < 10:
                return
                
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle('Final DQN Training Analysis (Action Masking)', fontsize=14)
            
            episodes = list(range(1, len(self.episode_rewards) + 1))
            window = max(20, len(self.episode_rewards) // 20)
            reward_smooth = pd.Series(self.episode_rewards).rolling(window, min_periods=1).mean()
            
            axes[0, 0].plot(episodes, self.episode_rewards, alpha=0.3, color='blue')
            axes[0, 0].plot(episodes, reward_smooth, 'b-', linewidth=2)
            axes[0, 0].set_title('Reward Evolution')
            axes[0, 0].set_xlabel('Episode')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True, alpha=0.3)
            
            if self.episode_blocking_rates:
                axes[0, 1].plot(self.episode_blocking_rates, 'r-', alpha=0.6)
                axes[0, 1].set_title('Blocking Rate')
                axes[0, 1].set_xlabel('Episode')
                axes[0, 1].set_ylabel('Rate')
                axes[0, 1].grid(True, alpha=0.3)
            
            final_perf = {
                'Mean Reward (100ep)': np.mean(self.episode_rewards[-100:]),
                'Best Reward': self.best_mean_reward,
                'Final Blocking': np.mean(self.episode_blocking_rates[-100:]) if self.episode_blocking_rates else 0,
                'Invalid Action %': (self.invalid_action_count / self.total_action_count * 100) if self.total_action_count > 0 else 0,
                'Episodes': len(self.episode_rewards)
            }
            
            axes[1, 0].axis('off')
            table_data = [[k, f"{v:.3f}" if isinstance(v, float) else str(v)] for k, v in final_perf.items()]
            table = axes[1, 0].table(cellText=table_data, colLabels=['Metric', 'Value'],
                                   cellLoc='left', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            axes[1, 0].set_title('Performance Summary')
            
            recent = self.episode_rewards[-200:] if len(self.episode_rewards) > 200 else self.episode_rewards
            axes[1, 1].hist(recent, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
            axes[1, 1].axvline(np.mean(recent), color='red', linestyle='--', linewidth=2)
            axes[1, 1].set_title('Recent Reward Distribution')
            axes[1, 1].set_xlabel('Reward')
            axes[1, 1].set_ylabel('Frequency')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, 'final_analysis.png'), dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Error in final analysis: {e}")


def create_environment(env_args: Dict[str, Any], log_dir: str, monitor_keywords: tuple):
    """
    Create environment with action masking wrapper.
    Compatible with gym (not gymnasium).
    """
    # Create base gym environment
    base_env = gym.make('DeepRMSA-v0', **env_args)
    
    # Apply action masking wrapper FIRST (before Monitor)
    masked_env = ActionMaskingWrapper(base_env, penalty=-100.0)
    
    # Apply Monitor wrapper on top - it will see keys added by ActionMaskingWrapper
    monitored_env = Monitor(
        masked_env, 
        log_dir + 'training', 
        info_keywords=monitor_keywords
    )
    
    return monitored_env


def train_dqn_agent(env, log_dir: str, total_timesteps: int = 5_000_000):
    """Train DQN agent with action masking"""
    print("Starting DQN Training with Action Masking...")
    
    callback = ComprehensiveTrainingCallback(
        check_freq=500, 
        log_dir=log_dir,
        total_timesteps=total_timesteps,
        show_plot=True,
        plot_every_episode=True,
        save_freq=50000
    )
    
    policy_args = dict(
        net_arch=[256, 256, 256, 256, 128],
        activation_fn=torch.nn.ReLU,
    )
    
    agent = DQN(
        DQNMlpPolicy,
        env,
        verbose=0,
        tensorboard_log=f"./tb/DQN-Masked-DeepRMSA/",
        policy_kwargs=policy_args,
        learning_rate=1e-4,
        buffer_size=100000,
        learning_starts=10000,
        batch_size=32,
        tau=1.0,
        gamma=0.95,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
    )
    
    start_time = time.time()
    print(f"Training for {total_timesteps:,} timesteps...")
    agent.learn(total_timesteps=total_timesteps, callback=callback)
    training_time = time.time() - start_time
    
    print(f"\nTraining completed in {training_time/3600:.2f} hours")
    return agent


def main():
    """Main training function"""
    print("=" * 60)
    print("Deep RMSA DQN Training with Manual Action Masking")
    print("=" * 60)
    
    topology_name = 'nsfnet_chen'
    k_paths = 5
    
    topology_path = f'../topologies/{topology_name}_{k_paths}-paths_new.h5'
    if not os.path.exists(topology_path):
        print(f"Topology file not found: {topology_path}")
        return
    
    with open(topology_path, 'rb') as f:
        topology = pickle.load(f)
    
    print(f"Loaded topology: {topology_name} with {k_paths} paths")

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
    
    expected_load = env_args['mean_service_holding_time'] / env_args['mean_service_inter_arrival_time']
    print(f"Expected load: {expected_load:.1f} Erlangs")

    monitor_keywords = (
        'episode_service_blocking_rate',
        'episode_bit_rate_blocking_rate', 
        'blocking_reasons_count',
        'blocking_reason',
        'network_fragmentation',
        'band_fragmentation',
        'invalid_action',
        'invalid_action_rate',
    )

    log_dir = "./logs/deeprmsa-dqn-masked/"
    os.makedirs(log_dir, exist_ok=True)
    print(f"Logging to: {log_dir}")
    
    env = create_environment(env_args, log_dir, monitor_keywords)
    print(f"Environment created: {env.observation_space.shape[0]} features")
    print(f"Action space: {env.action_space.n}")
    print(f"Action masking: ENABLED (manual wrapper)")
    
    total_timesteps = 2_000_000
    print(f"\nStarting training for {total_timesteps:,} timesteps...")
    
    agent = train_dqn_agent(env, log_dir, total_timesteps=total_timesteps)
    
    final_model_path = os.path.join(log_dir, 'final_model')
    agent.save(final_model_path)
    print(f"\nFinal model saved to {final_model_path}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()