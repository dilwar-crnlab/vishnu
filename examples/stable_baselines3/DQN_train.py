import os
import pickle
import time
from collections import deque, defaultdict
from typing import Dict, Any

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import clear_output, display
import seaborn as sns
from tqdm.auto import tqdm

# Deep RL libraries
import stable_baselines3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.dqn.policies import MlpPolicy as DQNMlpPolicy
from stable_baselines3.common import results_plotter
from stable_baselines3.common.vec_env import DummyVecEnv

import gym
import torch

print(f"Stable Baselines3 version: {stable_baselines3.__version__}")
print(f"Gym version: {gym.__version__}")
print(f"PyTorch version: {torch.__version__}")

class ComprehensiveTrainingCallback(BaseCallback):
    """
    Enhanced callback with real-time plotting after each episode and comprehensive monitoring
    """
    def __init__(self, check_freq: int, log_dir: str, total_timesteps: int, verbose=1, show_plot: bool=True, 
                 plot_every_episode: bool=True, save_freq: int=10000):
        super(ComprehensiveTrainingCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.total_timesteps = total_timesteps
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf
        self.show_plot = show_plot
        self.plot_every_episode = plot_every_episode
        self.save_freq = save_freq
        
        # Metrics tracking - store ALL episodes
        self.episode_rewards = []
        self.episode_blocking_rates = []
        self.episode_lengths = []
        self.blocking_reasons_history = []
        self.recent_blocking_breakdown = defaultdict(list)
        
        # Fragmentation tracking - store ALL episodes
        self.network_fragmentation_history = []
        self.band_fragmentation_history = defaultdict(list)
        
        # Progress bar
        self.pbar = None
        self.last_timestep = 0
        
        # Episode counter for plotting
        self.episode_count = 0
        
        # Live plotting setup
        if self.show_plot:
            plt.ion()
            self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 10))
            self.fig.suptitle('Deep RMSA DQN Training - Real-time Episode Updates', fontsize=16)
        
    def _init_callback(self) -> None:
        # Create folder if needed
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
        
        # Initialize tqdm progress bar
        self.pbar = tqdm(
            total=self.total_timesteps,
            desc="DQN Training Progress",
            unit="steps",
            ncols=180,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
        )
        
        # Initialize metrics file with fragmentation columns
        self.metrics_file = os.path.join(self.log_dir, 'detailed_metrics.csv')
        with open(self.metrics_file, 'w') as f:
            f.write('timestep,episode,reward,blocking_rate,bit_rate_blocking_rate,invalid_action_rate,'
                   'spectrum_unavailable_rate,osnr_threshold_rate,osnr_interference_rate,'
                   'path_length_rate,no_modulation_rate,episode_length,mean_reward_100,best_reward,'
                   'network_fragmentation,c_band_fragmentation,l_band_fragmentation\n')

    def _on_step(self) -> bool:
        # Update progress bar
        if self.pbar is not None:
            current_timestep = self.num_timesteps
            progress_delta = current_timestep - self.last_timestep
            self.last_timestep = current_timestep
            
            # Update progress bar with current metrics including fragmentation
            postfix_dict = {
                'Ep': self.episode_count,
                'BestRwrd': f'{self.best_mean_reward:.2f}',
            }
            
            if len(self.episode_rewards) > 0:
                postfix_dict['Last_Rwd'] = f'{self.episode_rewards[-1]:.2f}'
                postfix_dict['Avg_Rwd'] = f'{np.mean(self.episode_rewards[-10:]):.2f}'
            if len(self.episode_blocking_rates) > 0:
                postfix_dict['BP'] = f'{self.episode_blocking_rates[-1]:.4f}'
            if len(self.network_fragmentation_history) > 0:
                postfix_dict['Frag'] = f'{self.network_fragmentation_history[-1]:.3f}'
            
            self.pbar.set_postfix(postfix_dict)
            self.pbar.update(progress_delta)
        
        # Collect episode data if episode just finished
        if self.locals.get('dones', [False])[0]:
            info = self.locals.get('infos', [{}])[0]
            self.episode_count += 1
            
            # Store basic metrics
            if 'episode' in info:
                episode_info = info['episode']
                self.episode_rewards.append(episode_info['r'])
                self.episode_lengths.append(episode_info['l'])
            
            # Store fragmentation metrics
            if 'network_fragmentation' in info:
                self.network_fragmentation_history.append(info['network_fragmentation'])
            
            if 'band_fragmentation' in info:
                band_frag = info['band_fragmentation']
                for band_id, frag_value in band_frag.items():
                    self.band_fragmentation_history[band_id].append(frag_value)
            
            # Store blocking information if available
            if 'blocking_reasons_count' in info:
                self.blocking_reasons_history.append(info['blocking_reasons_count'].copy())
                
                # Calculate blocking rates for recent episodes
                total_processed = info['blocking_reasons_count'].get('total_blocked', 0) + \
                                info['blocking_reasons_count'].get('total_accepted', 0)
                
                if total_processed > 0:
                    for reason in ['invalid_action', 'spectrum_unavailable', 'osnr_threshold_violation', 
                                 'osnr_interference_violation', 'path_length_exceeded', 'no_modulation_available']:
                        rate = info['blocking_reasons_count'].get(reason, 0) / total_processed
                        self.recent_blocking_breakdown[reason].append(rate)
                        
                        # Keep only recent 100 episodes for breakdown analysis
                        if len(self.recent_blocking_breakdown[reason]) > 100:
                            self.recent_blocking_breakdown[reason].pop(0)
            
            # Store episode blocking rate
            if 'episode_service_blocking_rate' in info:
                self.episode_blocking_rates.append(info['episode_service_blocking_rate'])
            
            # Update plots after each episode if enabled and we have some data
            if self.plot_every_episode and self.show_plot and len(self.episode_rewards) > 5:
                self._update_real_time_plots()

        # Save model periodically
        if self.n_calls % self.save_freq == 0:
            model_path = os.path.join(self.log_dir, f'model_checkpoint_{self.n_calls}')
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"\n📀 Saved checkpoint at timestep {self.n_calls}")

        # Check for best model
        if self.n_calls % self.check_freq == 0:
            self._check_and_save_best_model()
            self._log_detailed_metrics_with_fragmentation()

        return True
    
    def on_training_end(self) -> None:
        """Called when training ends - close progress bar and create final plots"""
        if self.pbar is not None:
            self.pbar.close()
        print("\n✅ DQN Training completed!")
        
        # Generate final comprehensive analysis
        self._generate_final_analysis()
    
    def _update_real_time_plots(self):
        """Update plots in real-time after each episode with complete history"""
        try:
            # Clear previous plots
            for ax in self.axes.flat:
                ax.clear()
            
            num_episodes = len(self.episode_rewards)
            episodes_x = list(range(1, num_episodes + 1))
            
            if num_episodes >= 5:
                # Plot 1: Episode Reward - ALL episodes with optional smoothing
                self.axes[0, 0].plot(episodes_x, self.episode_rewards, 'b-', alpha=0.3, linewidth=1, label='Raw')
                
                # Add smoothing for trend visualization
                if num_episodes > 20:
                    window = min(20, num_episodes // 5)
                    rewards_smooth = pd.Series(self.episode_rewards).rolling(window, min_periods=1).mean()
                    self.axes[0, 0].plot(episodes_x, rewards_smooth, 'b-', linewidth=2, label=f'Smoothed ({window})')
                    self.axes[0, 0].legend(fontsize=9)
                
                self.axes[0, 0].set_title('Episode Reward - Complete History', fontsize=12, fontweight='bold')
                self.axes[0, 0].set_xlabel('Episode')
                self.axes[0, 0].set_ylabel('Reward')
                self.axes[0, 0].grid(True, alpha=0.3)
                
                # Plot 2: Blocking rate - ALL episodes
                if self.episode_blocking_rates:
                    self.axes[0, 1].plot(episodes_x[:len(self.episode_blocking_rates)], 
                                        self.episode_blocking_rates, 'r-', alpha=0.6, linewidth=1)
                    
                    # Add smoothing for blocking rate
                    if len(self.episode_blocking_rates) > 20:
                        window = min(20, len(self.episode_blocking_rates) // 5)
                        blocking_smooth = pd.Series(self.episode_blocking_rates).rolling(window, min_periods=1).mean()
                        self.axes[0, 1].plot(episodes_x[:len(self.episode_blocking_rates)], 
                                           blocking_smooth, 'r-', linewidth=2)
                    
                    self.axes[0, 1].set_title('Episode Blocking Rate - Complete History', fontsize=12, fontweight='bold')
                    self.axes[0, 1].set_xlabel('Episode')
                    self.axes[0, 1].set_ylabel('Blocking Rate')
                    self.axes[0, 1].grid(True, alpha=0.3)
                
                # Plot 3: Network fragmentation - ALL episodes  
                if self.network_fragmentation_history:
                    frag_episodes = list(range(1, len(self.network_fragmentation_history) + 1))
                    self.axes[0, 2].plot(frag_episodes, self.network_fragmentation_history, 
                                        'purple', alpha=0.6, linewidth=1)
                    
                    # Add smoothing for fragmentation
                    if len(self.network_fragmentation_history) > 20:
                        window = min(20, len(self.network_fragmentation_history) // 5)
                        frag_smooth = pd.Series(self.network_fragmentation_history).rolling(window, min_periods=1).mean()
                        self.axes[0, 2].plot(frag_episodes, frag_smooth, 'purple', linewidth=2)
                    
                    self.axes[0, 2].set_title('Network Fragmentation - Complete History', fontsize=12, fontweight='bold')
                    self.axes[0, 2].set_xlabel('Episode')
                    self.axes[0, 2].set_ylabel('RMS Fragmentation')
                    self.axes[0, 2].grid(True, alpha=0.3)
                
                # Plot 4: Blocking reasons breakdown (recent episodes)
                if self.recent_blocking_breakdown:
                    reasons = list(self.recent_blocking_breakdown.keys())
                    recent_rates = [np.mean(self.recent_blocking_breakdown[reason][-50:]) 
                                  if len(self.recent_blocking_breakdown[reason]) >= 10 else 0 
                                  for reason in reasons]
                    
                    colors = plt.cm.Set3(np.linspace(0, 1, len(reasons)))
                    bars = self.axes[1, 0].bar(range(len(reasons)), recent_rates, color=colors, alpha=0.8)
                    self.axes[1, 0].set_title('Blocking Reasons (Recent 50 Episodes)', fontsize=12, fontweight='bold')
                    self.axes[1, 0].set_xlabel('Blocking Reason')
                    self.axes[1, 0].set_ylabel('Rate')
                    self.axes[1, 0].set_xticks(range(len(reasons)))
                    self.axes[1, 0].set_xticklabels([r.replace('_', '\n') for r in reasons], 
                                                   rotation=45, ha='right', fontsize=9)
                    self.axes[1, 0].grid(True, alpha=0.3)
                    
                    # Add value labels on significant bars
                    for bar, rate in zip(bars, recent_rates):
                        height = bar.get_height()
                        if height > 0.01:  # Only show labels for rates > 1%
                            self.axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + height*0.05,
                                               f'{rate:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
                
                # Plot 5: Per-band fragmentation - ALL episodes
                if self.band_fragmentation_history:
                    for band_id, frag_history in self.band_fragmentation_history.items():
                        if frag_history:
                            band_episodes = list(range(1, len(frag_history) + 1))
                            band_name = 'C-band' if band_id == 0 else 'L-band'
                            color = 'blue' if band_id == 0 else 'orange'
                            
                            # Plot raw data
                            self.axes[1, 1].plot(band_episodes, frag_history, color=color, alpha=0.4, linewidth=1)
                            
                            # Add smoothing
                            if len(frag_history) > 20:
                                window = min(20, len(frag_history) // 5)
                                band_smooth = pd.Series(frag_history).rolling(window, min_periods=1).mean()
                                self.axes[1, 1].plot(band_episodes, band_smooth, 
                                                   label=band_name, linewidth=2, color=color)
                            else:
                                self.axes[1, 1].plot(band_episodes, frag_history, 
                                                   label=band_name, linewidth=2, color=color)
                    
                    self.axes[1, 1].set_title('Per-Band Fragmentation - Complete History', fontsize=12, fontweight='bold')
                    self.axes[1, 1].set_xlabel('Episode')
                    self.axes[1, 1].set_ylabel('RMS Fragmentation')
                    self.axes[1, 1].legend(fontsize=10)
                    self.axes[1, 1].grid(True, alpha=0.3)
                
                # Plot 6: Real-time performance summary
                if num_episodes > 10:
                    recent_window = min(100, num_episodes)
                    mean_reward_recent = np.mean(self.episode_rewards[-recent_window:])
                    mean_blocking_recent = np.mean(self.episode_blocking_rates[-recent_window:]) if self.episode_blocking_rates else 0
                    mean_fragmentation = np.mean(self.network_fragmentation_history[-recent_window:]) if self.network_fragmentation_history else 0
                    
                    # Calculate trend (improvement/degradation)
                    if num_episodes > 50:
                        early_reward = np.mean(self.episode_rewards[:25])
                        reward_trend = mean_reward_recent - early_reward
                    else:
                        reward_trend = 0
                    
                    metrics = [f'Mean Reward\n(Last {recent_window})', 
                              f'Mean Blocking\n(Last {recent_window})', 
                              f'Mean Fragmentation\n(Last {recent_window})',
                              'Reward Trend']
                    values = [mean_reward_recent, mean_blocking_recent, mean_fragmentation, reward_trend]
                    colors = ['green', 'red', 'purple', 'blue' if reward_trend >= 0 else 'darkred']
                    
                    bars = self.axes[1, 2].bar(metrics, values, color=colors, alpha=0.7)
                    self.axes[1, 2].set_title(f'Live Performance Summary (Episode {num_episodes})', 
                                            fontsize=12, fontweight='bold')
                    self.axes[1, 2].set_ylabel('Value')
                    
                    # Add value labels with improved formatting
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        # Format values appropriately
                        if abs(value) < 0.001:
                            label = f'{value:.4f}'
                        elif abs(value) < 1:
                            label = f'{value:.3f}'
                        else:
                            label = f'{value:.1f}'
                        
                        y_pos = height + abs(height)*0.02 if height >= 0 else height - abs(height)*0.02
                        va = 'bottom' if height >= 0 else 'top'
                        
                        self.axes[1, 2].text(bar.get_x() + bar.get_width()/2., y_pos, label, 
                                           ha='center', va=va, fontsize=10, fontweight='bold')
            
            plt.tight_layout()
            
            # Non-blocking plot update
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            if self.verbose > 0:
                print(f"\nPlotting error: {e}")
    
    def _check_and_save_best_model(self):
        """Check if current model is the best and save it"""
        try:
            if len(self.episode_rewards) > 0:
                # Mean training reward over the last 100 episodes
                recent_window = min(100, len(self.episode_rewards))
                mean_reward = np.mean(self.episode_rewards[-recent_window:])
                
                # New best model
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"\n🏆 New best model! Mean reward: {mean_reward:.4f} -> Saving to {self.save_path}")
                    self.model.save(self.save_path)
        except Exception as e:
            if self.verbose > 0:
                print(f"Error checking best model: {e}")
    
    def _log_detailed_metrics_with_fragmentation(self):
        """Log detailed metrics including fragmentation to CSV file"""
        try:
            if len(self.episode_rewards) > 0:
                # Calculate current metrics
                current_reward = self.episode_rewards[-1] if self.episode_rewards else 0
                current_blocking = self.episode_blocking_rates[-1] if self.episode_blocking_rates else 0
                recent_window = min(100, len(self.episode_rewards))
                mean_reward_100 = np.mean(self.episode_rewards[-recent_window:])
                episode_length = self.episode_lengths[-1] if self.episode_lengths else 0
                
                # Get fragmentation metrics
                current_network_frag = self.network_fragmentation_history[-1] if self.network_fragmentation_history else 0
                c_band_frag = self.band_fragmentation_history[0][-1] if self.band_fragmentation_history[0] else 0
                l_band_frag = self.band_fragmentation_history[1][-1] if self.band_fragmentation_history[1] else 0
                
                # Get blocking breakdown rates
                blocking_rates = {}
                if self.recent_blocking_breakdown:
                    for reason in ['invalid_action', 'spectrum_unavailable', 'osnr_threshold_violation', 
                                 'osnr_interference_violation', 'path_length_exceeded', 'no_modulation_available']:
                        if self.recent_blocking_breakdown[reason]:
                            blocking_rates[f'{reason}_rate'] = np.mean(self.recent_blocking_breakdown[reason][-10:])
                        else:
                            blocking_rates[f'{reason}_rate'] = 0.0
                
                # Write to CSV with fragmentation data
                with open(self.metrics_file, 'a') as f:
                    f.write(f"{self.num_timesteps},{len(self.episode_rewards)},{current_reward:.6f},"
                           f"{current_blocking:.6f},0.0,{blocking_rates.get('invalid_action_rate', 0):.6f},"
                           f"{blocking_rates.get('spectrum_unavailable_rate', 0):.6f},"
                           f"{blocking_rates.get('osnr_threshold_violation_rate', 0):.6f},"
                           f"{blocking_rates.get('osnr_interference_violation_rate', 0):.6f},"
                           f"{blocking_rates.get('path_length_exceeded_rate', 0):.6f},"
                           f"{blocking_rates.get('no_modulation_available_rate', 0):.6f},"
                           f"{episode_length},{mean_reward_100:.6f},{self.best_mean_reward:.6f},"
                           f"{current_network_frag:.6f},{c_band_frag:.6f},{l_band_frag:.6f}\n")
        except Exception as e:
            if self.verbose > 0:
                print(f"Error logging metrics: {e}")
    
    def _generate_final_analysis(self):
        """Generate comprehensive final analysis plots"""
        try:
            if len(self.episode_rewards) < 10:
                return
                
            # Create final analysis plots
            fig, axes = plt.subplots(3, 2, figsize=(15, 18))
            fig.suptitle('Final DQN Training Analysis', fontsize=16)
            
            # Load detailed metrics if available
            if os.path.exists(self.metrics_file):
                df = pd.read_csv(self.metrics_file)
                
                # Reward progression with confidence intervals
                episodes = list(range(1, len(self.episode_rewards) + 1))
                window = max(20, len(self.episode_rewards) // 20)
                reward_smooth = pd.Series(self.episode_rewards).rolling(window, min_periods=1).mean()
                
                axes[0, 0].fill_between(episodes, self.episode_rewards, alpha=0.3, color='blue', label='Raw Rewards')
                axes[0, 0].plot(episodes, reward_smooth, 'b-', linewidth=2, label=f'Smoothed ({window})')
                axes[0, 0].set_title('Training Progress - Reward Evolution')
                axes[0, 0].set_xlabel('Episode')
                axes[0, 0].set_ylabel('Reward')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
                
                # Performance metrics summary
                final_performance = {
                    'Final Mean Reward (100ep)': np.mean(self.episode_rewards[-100:]),
                    'Best Mean Reward': self.best_mean_reward,
                    'Final Blocking Rate': np.mean(self.episode_blocking_rates[-100:]) if self.episode_blocking_rates else 0,
                    'Final Fragmentation': np.mean(self.network_fragmentation_history[-100:]) if self.network_fragmentation_history else 0,
                    'Total Episodes': len(self.episode_rewards)
                }
                
                axes[0, 1].axis('off')
                table_data = [[k, f"{v:.4f}" if isinstance(v, float) else str(v)] for k, v in final_performance.items()]
                table = axes[0, 1].table(cellText=table_data, colLabels=['Metric', 'Value'],
                                       cellLoc='left', loc='center', bbox=[0, 0.2, 1, 0.6])
                table.auto_set_font_size(False)
                table.set_fontsize(12)
                table.scale(1.2, 2)
                axes[0, 1].set_title('Final Performance Summary')
                
                # Blocking and fragmentation correlation
                if self.episode_blocking_rates and self.network_fragmentation_history:
                    min_len = min(len(self.episode_blocking_rates), len(self.network_fragmentation_history))
                    if min_len > 10:
                        blocking_subset = self.episode_blocking_rates[-min_len:]
                        frag_subset = self.network_fragmentation_history[-min_len:]
                        
                        # Calculate correlation
                        correlation = np.corrcoef(blocking_subset, frag_subset)[0, 1]
                        
                        axes[1, 0].scatter(frag_subset, blocking_subset, alpha=0.6)
                        axes[1, 0].set_xlabel('Network Fragmentation')
                        axes[1, 0].set_ylabel('Blocking Rate')
                        axes[1, 0].set_title(f'Fragmentation vs Blocking Rate\n(Correlation: {correlation:.3f})')
                        axes[1, 0].grid(True, alpha=0.3)
                
                # Learning efficiency analysis
                if len(self.episode_rewards) > 100:
                    # Calculate improvement rate
                    early_rewards = np.mean(self.episode_rewards[:50])
                    late_rewards = np.mean(self.episode_rewards[-50:])
                    improvement = late_rewards - early_rewards
                    
                    # Plot learning phases
                    phase_size = len(self.episode_rewards) // 4
                    phases = ['Early', 'Mid-Early', 'Mid-Late', 'Late']
                    phase_rewards = [
                        np.mean(self.episode_rewards[:phase_size]),
                        np.mean(self.episode_rewards[phase_size:2*phase_size]),
                        np.mean(self.episode_rewards[2*phase_size:3*phase_size]),
                        np.mean(self.episode_rewards[3*phase_size:])
                    ]
                    
                    bars = axes[1, 1].bar(phases, phase_rewards, color=['red', 'orange', 'yellow', 'green'], alpha=0.7)
                    axes[1, 1].set_title(f'Learning Phases\n(Total Improvement: {improvement:.2f})')
                    axes[1, 1].set_ylabel('Average Reward')
                    
                    # Add value labels
                    for bar, reward in zip(bars, phase_rewards):
                        height = bar.get_height()
                        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                                       f'{reward:.1f}', ha='center', va='bottom', fontweight='bold')
                
                # Blocking reasons evolution
                if self.blocking_reasons_history:
                    # Aggregate blocking reasons over time
                    reasons = ['spectrum_unavailable', 'osnr_threshold_violation', 'invalid_action']
                    reason_evolution = {reason: [] for reason in reasons}
                    
                    window_size = max(10, len(self.blocking_reasons_history) // 20)
                    for i in range(0, len(self.blocking_reasons_history), window_size):
                        window_data = self.blocking_reasons_history[i:i+window_size]
                        
                        for reason in reasons:
                            total_reason = sum(entry.get(reason, 0) for entry in window_data)
                            total_processed = sum(entry.get('total_blocked', 0) + entry.get('total_accepted', 0) for entry in window_data)
                            rate = total_reason / total_processed if total_processed > 0 else 0
                            reason_evolution[reason].append(rate)
                    
                    # Plot evolution
                    x_windows = list(range(1, len(reason_evolution['spectrum_unavailable']) + 1))
                    for reason in reasons:
                        if reason_evolution[reason]:
                            axes[2, 0].plot(x_windows, reason_evolution[reason], 
                                          label=reason.replace('_', ' ').title(), linewidth=2)
                    
                    axes[2, 0].set_title('Blocking Reasons Evolution')
                    axes[2, 0].set_xlabel('Training Phase')
                    axes[2, 0].set_ylabel('Blocking Rate')
                    axes[2, 0].legend()
                    axes[2, 0].grid(True, alpha=0.3)
                
                # Final episode distribution
                recent_rewards = self.episode_rewards[-200:] if len(self.episode_rewards) > 200 else self.episode_rewards
                axes[2, 1].hist(recent_rewards, bins=20, alpha=0.7, edgecolor='black', color='skyblue')
                axes[2, 1].axvline(np.mean(recent_rewards), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(recent_rewards):.2f}')
                axes[2, 1].set_title('Recent Episode Reward Distribution')
                axes[2, 1].set_xlabel('Reward')
                axes[2, 1].set_ylabel('Frequency')
                axes[2, 1].legend()
                axes[2, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, 'final_training_analysis.png'), dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Error generating final analysis: {e}")

def create_environment(env_args: Dict[str, Any], log_dir: str, monitor_keywords: tuple):
    """Create and configure the environment with monitoring"""
    env = gym.make('DeepRMSA-v0', **env_args)
    env = Monitor(env, log_dir + 'training', info_keywords=monitor_keywords)
    return env

def train_dqn_agent(env, log_dir: str, total_timesteps: int = 5_000_000):
    """Train DQN agent with real-time episode plotting and comprehensive monitoring"""
    print("🚀 Starting DQN Training with Real-time Episode Plotting...")
    
    # Create callback with episode-based plotting
    callback = ComprehensiveTrainingCallback(
        check_freq=500, 
        log_dir=log_dir,
        total_timesteps=total_timesteps,
        show_plot=True,
        plot_every_episode=True,  # Plot after each episode
        save_freq=50000
    )
    
    # Policy network architecture  
    policy_args = dict(
        net_arch=[256, 256, 256, 256, 128],
        activation_fn=torch.nn.ReLU,
    )
    
    # Create DQN agent
    agent = DQN(
        DQNMlpPolicy,
        env,
        verbose=0,  # Set to 0 to avoid cluttering tqdm output
        tensorboard_log=f"./tb/DQN-DeepRMSA-v0/",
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
    
    # Train the agent
    start_time = time.time()
    print(f"Training DQN for {total_timesteps:,} timesteps with episode-based plotting...")
    agent.learn(total_timesteps=total_timesteps, callback=callback)
    training_time = time.time() - start_time
    
    print(f"\n✅ DQN Training completed in {training_time/3600:.2f} hours")
    return agent

def main():
    """Main training function"""
    print("=" * 60)
    print("Deep RMSA DQN Training with Real-time Monitoring")
    print("=" * 60)
    
    # Load topology
    topology_name = 'nsfnet_chen'
    k_paths = 5
    
    topology_path = f'../topologies/{topology_name}_{k_paths}-paths_new.h5'
    if not os.path.exists(topology_path):
        print(f"❌ Topology file not found: {topology_path}")
        print("Please ensure the topology file exists or update the path.")
        return
    
    with open(topology_path, 'rb') as f:
        topology = pickle.load(f)
    
    print(f"📡 Loaded topology: {topology_name} with {k_paths} paths")

    # Environment configuration with improved load settings
    env_args = dict(
        topology=topology, 
        seed=10, 
        allow_rejection=False,
        j=5,
        mean_service_holding_time=15,
        mean_service_inter_arrival_time=0.1,  # Adjusted for reasonable load
        episode_length=1000,
        num_bands=2
    )
    
    # Calculate expected load
    expected_load = env_args['mean_service_holding_time'] / env_args['mean_service_inter_arrival_time']
    print(f"📊 Expected network load: {expected_load:.1f} Erlangs")

    # Monitor keywords - include all metrics
    monitor_keywords = (
        'episode_service_blocking_rate',
        'episode_bit_rate_blocking_rate', 
        'blocking_reasons_count',
        'episode_blocking_reasons_count',
        'blocking_reason',
        'network_fragmentation',           # Network fragmentation metrics
        'band_fragmentation',              # Per-band fragmentation dict
        'invalid_action_rate',
        'spectrum_unavailable_rate',
        'osnr_threshold_violation_rate',
        'osnr_interference_violation_rate',
        'path_length_exceeded_rate',
        'no_modulation_available_rate'
    )

    # Setup logging directory
    log_dir = "./logs/deeprmsa-dqn/"
    os.makedirs(log_dir, exist_ok=True)
    print(f"📁 Logging to: {log_dir}")
    
    # Create environment
    env = create_environment(env_args, log_dir, monitor_keywords)
    print(f"🌐 Environment created with {env.observation_space.shape[0]} observation features")
    print(f"🎯 Action space size: {env.action_space.n}")
    
    # Train DQN agent
    total_timesteps = 2_000_000  # Reduced for demonstration
    print(f"🎓 Starting training for {total_timesteps:,} timesteps...")
    
    agent = train_dqn_agent(env, log_dir, total_timesteps=total_timesteps)
    
    # Save final model
    final_model_path = os.path.join(log_dir, 'final_model')
    agent.save(final_model_path)
    print(f"💾 Final model saved to {final_model_path}")
    
    print("\n" + "=" * 60)
    print("🎉 Training completed successfully!")
    print("📈 Check the plots for training progress analysis")
    print("📊 Detailed metrics saved to CSV for further analysis")
    print("=" * 60)

if __name__ == "__main__":
    main()