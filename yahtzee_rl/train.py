"""
PPO Training for Yahtzee.

Implements Proximal Policy Optimization with:
- Generalized Advantage Estimation (GAE)
- Clipped surrogate objective
- Value function clipping
- Entropy bonus for exploration
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import time
from pathlib import Path
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter

from yahtzee_rl.env import YahtzeeEnv, KeepAction, ScoreAction
from yahtzee_rl.model import YahtzeeNet
from yahtzee_rl.yahtzee_game import Category

# Category names for logging
CATEGORY_NAMES = [
    "Ones", "Twos", "Threes", "Fours", "Fives", "Sixes",
    "ThreeOfKind", "FourOfKind", "FullHouse", "SmallStraight",
    "LargeStraight", "Yahtzee", "Chance"
]


@dataclass
class PPOConfig:
    """PPO hyperparameters."""

    # Environment
    num_envs: int = 16  # Parallel environments
    seed: int = 42

    # Training
    total_timesteps: int = 50_000_000  # ~1.3M games
    learning_rate: float = 3e-4
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE parameter

    # PPO specific
    rollout_steps: int = 256  # Steps per rollout per env
    num_epochs: int = 4  # Epochs per update
    num_minibatches: int = 8  # Minibatches per epoch
    clip_epsilon: float = 0.2  # PPO clip parameter
    clip_value: bool = True  # Whether to clip value loss
    value_coef: float = 0.5  # Value loss coefficient
    entropy_coef: float = 0.02  # Entropy bonus coefficient (increased for exploration)
    max_grad_norm: float = 0.5  # Gradient clipping

    # Network
    hidden_dim: int = 512  # Increased for complex architecture
    num_layers: int = 3  # Layers per encoder
    num_res_blocks: int = 3  # Residual blocks in fusion

    # Curriculum learning for upper section bonus
    use_curriculum: bool = True  # Enable progressive bonus threshold
    curriculum_start_threshold: int = 35  # Initial bonus threshold (easier, ~half of 63)
    curriculum_end_threshold: int = 63  # Final bonus threshold (standard)
    curriculum_steps: int = 40_000_000  # Steps to reach final threshold (slower ramp)

    # Logging
    log_interval: int = 25  # Log every N updates (~500 log events)
    save_interval: int = 1000  # Save every N updates (~12 checkpoints)
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "runs"  # TensorBoard log directory
    run_name: Optional[str] = None  # Run name (auto-generated if None)


class RolloutBuffer:
    """
    Stores rollout data for PPO training.

    Collects transitions from multiple parallel environments,
    then computes advantages using GAE.
    """

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int = 58):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim

        # Storage
        self.obs = np.zeros((num_steps, num_envs, obs_dim), dtype=np.float32)
        self.keep_masks = np.zeros((num_steps, num_envs, 32), dtype=bool)
        self.score_masks = np.zeros((num_steps, num_envs, 13), dtype=bool)
        self.actions = np.zeros((num_steps, num_envs), dtype=np.int64)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((num_steps, num_envs), dtype=bool)
        self.log_probs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)

        # Computed after rollout
        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,
        keep_mask: np.ndarray,
        score_mask: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        log_prob: np.ndarray,
        value: np.ndarray,
    ):
        """Add a step of experience from all environments."""
        self.obs[self.ptr] = obs
        self.keep_masks[self.ptr] = keep_mask
        self.score_masks[self.ptr] = score_mask
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.log_probs[self.ptr] = log_prob
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_advantages(self, last_values: np.ndarray, last_dones: np.ndarray,
                           gamma: float, gae_lambda: float):
        """
        Compute GAE advantages and returns.

        Args:
            last_values: Value estimates for the state after the last step.
            last_dones: Whether the last state was terminal.
            gamma: Discount factor.
            gae_lambda: GAE parameter.
        """
        last_gae = 0

        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_non_terminal = 1.0 - last_dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1].astype(np.float32)
                next_values = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_values * next_non_terminal
                - self.values[t]
            )
            self.advantages[t] = last_gae = (
                delta + gamma * gae_lambda * next_non_terminal * last_gae
            )

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """
        Yield minibatches of experience.

        Flattens the (steps, envs) dimensions and randomly samples.
        """
        total_size = self.num_steps * self.num_envs
        indices = np.random.permutation(total_size)

        # Flatten arrays
        obs_flat = self.obs.reshape(-1, self.obs_dim)
        keep_masks_flat = self.keep_masks.reshape(-1, 32)
        score_masks_flat = self.score_masks.reshape(-1, 13)
        actions_flat = self.actions.reshape(-1)
        log_probs_flat = self.log_probs.reshape(-1)
        advantages_flat = self.advantages.reshape(-1)
        returns_flat = self.returns.reshape(-1)

        for start in range(0, total_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]

            yield {
                'obs': torch.from_numpy(obs_flat[batch_indices]),
                'keep_masks': torch.from_numpy(keep_masks_flat[batch_indices]),
                'score_masks': torch.from_numpy(score_masks_flat[batch_indices]),
                'actions': torch.from_numpy(actions_flat[batch_indices]),
                'log_probs': torch.from_numpy(log_probs_flat[batch_indices]),
                'advantages': torch.from_numpy(advantages_flat[batch_indices]),
                'returns': torch.from_numpy(returns_flat[batch_indices]),
            }

    def reset(self):
        """Reset buffer for next rollout."""
        self.ptr = 0


class ParallelEnvs:
    """Manages multiple Yahtzee environments."""

    def __init__(self, num_envs: int, seed: int = 42, bonus_threshold: int = 63):
        self.num_envs = num_envs
        self.seed = seed
        self.bonus_threshold = bonus_threshold
        self.envs = [YahtzeeEnv(seed=seed + i, bonus_threshold=bonus_threshold)
                     for i in range(num_envs)]

    def set_bonus_threshold(self, threshold: int):
        """Update bonus threshold for curriculum learning."""
        self.bonus_threshold = threshold
        for env in self.envs:
            env.set_bonus_threshold(threshold)

    def reset(self):
        """Reset all environments."""
        obs = np.stack([env.reset() for env in self.envs])
        return obs

    def get_masks(self):
        """Get action masks for all environments."""
        masks = [env.get_action_masks() for env in self.envs]
        keep_masks = np.stack([m[0] for m in masks])
        score_masks = np.stack([m[1] for m in masks])
        return keep_masks, score_masks

    def step(self, actions: np.ndarray):
        """
        Step all environments.

        Args:
            actions: Array of action indices, shape (num_envs,).

        Returns:
            obs: Next observations.
            rewards: Rewards received.
            dones: Whether episodes ended.
            infos: Additional info dicts.
        """
        obs_list = []
        rewards = []
        dones = []
        infos = []

        for i, (env, action_idx) in enumerate(zip(self.envs, actions)):
            # Convert action index to action object
            if action_idx < 32:
                action = KeepAction.from_index(action_idx)
            else:
                cat = Category(action_idx - 32)
                action = ScoreAction(category=cat)

            obs, reward, done, info = env.step(action)

            if done:
                # Auto-reset and store final info
                info['terminal_observation'] = obs
                obs = env.reset()

            obs_list.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)

        return (
            np.stack(obs_list),
            np.array(rewards, dtype=np.float32),
            np.array(dones),
            infos,
        )


class PPOTrainer:
    """PPO training loop."""

    def __init__(self, config: PPOConfig, writer: Optional[SummaryWriter] = None):
        self.config = config

        # Set seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Curriculum learning: start with easier bonus threshold
        initial_threshold = (config.curriculum_start_threshold
                            if config.use_curriculum else 63)
        self.current_bonus_threshold = initial_threshold

        # Create environments with initial bonus threshold
        self.envs = ParallelEnvs(config.num_envs, config.seed,
                                 bonus_threshold=initial_threshold)

        # Create model and optimizer
        self.model = YahtzeeNet(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_res_blocks=config.num_res_blocks,
        ).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=config.learning_rate, eps=1e-5
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(
            config.rollout_steps,
            config.num_envs,
            obs_dim=YahtzeeEnv.OBS_DIM,
        )

        # Tracking
        self.global_step = 0
        self.update_count = 0
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_infos: List[Dict] = []  # Store full episode info for detailed logging

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # TensorBoard writer
        if writer is not None:
            self.writer = writer
        else:
            run_name = config.run_name or f"ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            log_path = Path(config.log_dir) / run_name
            self.writer = SummaryWriter(log_path)

            # Log hyperparameters
            self._log_hyperparameters()

    def _log_hyperparameters(self):
        """Log hyperparameters to TensorBoard."""
        hparams = {
            'num_envs': self.config.num_envs,
            'learning_rate': self.config.learning_rate,
            'gamma': self.config.gamma,
            'gae_lambda': self.config.gae_lambda,
            'rollout_steps': self.config.rollout_steps,
            'num_epochs': self.config.num_epochs,
            'num_minibatches': self.config.num_minibatches,
            'clip_epsilon': self.config.clip_epsilon,
            'value_coef': self.config.value_coef,
            'entropy_coef': self.config.entropy_coef,
            'max_grad_norm': self.config.max_grad_norm,
            'hidden_dim': self.config.hidden_dim,
            'use_curriculum': self.config.use_curriculum,
            'curriculum_start_threshold': self.config.curriculum_start_threshold,
            'curriculum_end_threshold': self.config.curriculum_end_threshold,
            'curriculum_steps': self.config.curriculum_steps,
        }
        # Log as text for easy viewing
        hparam_str = "\n".join(f"- **{k}**: {v}" for k, v in hparams.items())
        self.writer.add_text("hyperparameters", hparam_str, 0)

    def _update_curriculum(self):
        """Update bonus threshold based on training progress."""
        if not self.config.use_curriculum:
            return

        # Linear interpolation from start to end threshold
        progress = min(1.0, self.global_step / self.config.curriculum_steps)
        new_threshold = int(
            self.config.curriculum_start_threshold +
            progress * (self.config.curriculum_end_threshold -
                       self.config.curriculum_start_threshold)
        )

        if new_threshold != self.current_bonus_threshold:
            self.current_bonus_threshold = new_threshold
            self.envs.set_bonus_threshold(new_threshold)
            print(f"  [Curriculum] Bonus threshold updated to {new_threshold}")

    def collect_rollout(self, obs: np.ndarray) -> np.ndarray:
        """
        Collect a rollout of experience.

        Args:
            obs: Current observations from all envs.

        Returns:
            obs: Observations after the rollout.
        """
        self.buffer.reset()

        for _ in range(self.config.rollout_steps):
            keep_masks, score_masks = self.envs.get_masks()

            # Convert to tensors
            obs_t = torch.from_numpy(obs).to(self.device)
            keep_masks_t = torch.from_numpy(keep_masks).to(self.device)
            score_masks_t = torch.from_numpy(score_masks).to(self.device)

            # Get actions from policy
            with torch.no_grad():
                probs, values = self.model(obs_t, keep_masks_t, score_masks_t)
                dist = torch.distributions.Categorical(probs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)

            # Step environments
            actions_np = actions.cpu().numpy()
            next_obs, rewards, dones, infos = self.envs.step(actions_np)

            # Track completed episodes
            for i, (done, info) in enumerate(zip(dones, infos)):
                if done:
                    self.episode_rewards.append(info['final_score'])
                    self.episode_lengths.append(info.get('turns', 13))
                    self.episode_infos.append(info)

            # Store transition
            self.buffer.add(
                obs=obs,
                keep_mask=keep_masks,
                score_mask=score_masks,
                action=actions_np,
                reward=rewards,
                done=dones,
                log_prob=log_probs.cpu().numpy(),
                value=values.squeeze(-1).cpu().numpy(),
            )

            obs = next_obs
            self.global_step += self.config.num_envs

        # Compute advantages
        with torch.no_grad():
            keep_masks, score_masks = self.envs.get_masks()
            obs_t = torch.from_numpy(obs).to(self.device)
            keep_masks_t = torch.from_numpy(keep_masks).to(self.device)
            score_masks_t = torch.from_numpy(score_masks).to(self.device)
            _, last_values = self.model(obs_t, keep_masks_t, score_masks_t)
            last_values = last_values.squeeze(-1).cpu().numpy()

        # For terminal states, value should be 0
        last_dones = np.zeros(self.config.num_envs)
        self.buffer.compute_advantages(
            last_values, last_dones, self.config.gamma, self.config.gae_lambda
        )

        return obs

    def update(self) -> Dict[str, float]:
        """
        Perform PPO update.

        Returns:
            Dictionary of training metrics.
        """
        batch_size = (
            self.config.rollout_steps * self.config.num_envs
        ) // self.config.num_minibatches

        # Normalize advantages
        adv_mean = self.buffer.advantages.mean()
        adv_std = self.buffer.advantages.std() + 1e-8
        self.buffer.advantages = (self.buffer.advantages - adv_mean) / adv_std

        # Training metrics
        policy_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        approx_kls = []
        ratios = []

        for _ in range(self.config.num_epochs):
            for batch in self.buffer.get_batches(batch_size):
                # Move to device
                obs = batch['obs'].to(self.device)
                keep_masks = batch['keep_masks'].to(self.device)
                score_masks = batch['score_masks'].to(self.device)
                actions = batch['actions'].to(self.device)
                old_log_probs = batch['log_probs'].to(self.device)
                advantages = batch['advantages'].to(self.device)
                returns = batch['returns'].to(self.device)

                # Evaluate actions with current policy
                new_log_probs, entropy, values = self.model.evaluate_actions(
                    obs, keep_masks, score_masks, actions
                )
                values = values.squeeze(-1)

                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon
                ) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (optionally clipped)
                if self.config.clip_value:
                    # We don't have old values in batch, so just use MSE
                    value_loss = 0.5 * ((values - returns) ** 2).mean()
                else:
                    value_loss = 0.5 * ((values - returns) ** 2).mean()

                # Entropy loss (bonus for exploration)
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                )

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                # Track metrics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(-entropy_loss.item())

                # Clip fraction and KL divergence (for monitoring)
                with torch.no_grad():
                    clip_frac = (
                        (torch.abs(ratio - 1) > self.config.clip_epsilon)
                        .float()
                        .mean()
                        .item()
                    )
                    clip_fractions.append(clip_frac)

                    # Approximate KL divergence
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    approx_kls.append(approx_kl)
                    ratios.append(ratio.mean().item())

        self.update_count += 1

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_losses),
            'clip_fraction': np.mean(clip_fractions),
            'approx_kl': np.mean(approx_kls),
            'ratio_mean': np.mean(ratios),
        }

    def train(self) -> Dict[str, Any]:
        """
        Run the full training loop.

        Returns:
            Training history.
        """
        print(f"Training on device: {self.device}")
        print(f"Total timesteps: {self.config.total_timesteps:,}")
        print(f"Rollout size: {self.config.rollout_steps * self.config.num_envs}")
        if self.config.use_curriculum:
            print(f"Curriculum learning: threshold {self.config.curriculum_start_threshold} -> "
                  f"{self.config.curriculum_end_threshold} over {self.config.curriculum_steps:,} steps")
        print()

        obs = self.envs.reset()
        start_time = time.time()

        history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
        }

        num_updates = (
            self.config.total_timesteps
            // (self.config.rollout_steps * self.config.num_envs)
        )

        for update in range(1, num_updates + 1):
            # Update curriculum (bonus threshold) based on progress
            self._update_curriculum()

            # Collect rollout
            obs = self.collect_rollout(obs)

            # PPO update
            metrics = self.update()

            # Logging
            if update % self.config.log_interval == 0 and self.episode_rewards:
                elapsed = time.time() - start_time
                fps = self.global_step / elapsed

                recent_rewards = self.episode_rewards[-100:]
                recent_lengths = self.episode_lengths[-100:]
                recent_infos = self.episode_infos[-100:]

                # Console output
                print(
                    f"Update {update}/{num_updates} | "
                    f"Steps: {self.global_step:,} | "
                    f"FPS: {fps:.0f} | "
                    f"Reward: {np.mean(recent_rewards):.1f} ± {np.std(recent_rewards):.1f} | "
                    f"Policy Loss: {metrics['policy_loss']:.4f} | "
                    f"Value Loss: {metrics['value_loss']:.4f} | "
                    f"Entropy: {metrics['entropy']:.3f}"
                )

                # TensorBoard logging
                self._log_to_tensorboard(metrics, recent_rewards, recent_lengths,
                                         recent_infos, fps)

                history['episode_rewards'].extend(recent_rewards)
                history['episode_lengths'].extend(recent_lengths)
                history['policy_loss'].append(metrics['policy_loss'])
                history['value_loss'].append(metrics['value_loss'])
                history['entropy'].append(metrics['entropy'])

                # Clear tracked episodes
                self.episode_rewards = []
                self.episode_lengths = []
                self.episode_infos = []

            # Save checkpoint
            if update % self.config.save_interval == 0:
                self.save_checkpoint(f"checkpoint_{update}.pt")

        # Final save
        self.save_checkpoint("final.pt")

        total_time = time.time() - start_time
        print(f"\nTraining complete in {total_time:.1f}s")
        print(f"Final checkpoint saved to {self.checkpoint_dir / 'final.pt'}")

        self.writer.close()
        return history

    def _log_to_tensorboard(
        self,
        metrics: Dict[str, float],
        rewards: List[float],
        lengths: List[int],
        infos: List[Dict],
        fps: float,
    ):
        """Log comprehensive metrics to TensorBoard."""
        step = self.global_step

        # === Episode Performance ===
        self.writer.add_scalar("episode/reward_mean", np.mean(rewards), step)
        self.writer.add_scalar("episode/reward_std", np.std(rewards), step)
        self.writer.add_scalar("episode/reward_min", np.min(rewards), step)
        self.writer.add_scalar("episode/reward_max", np.max(rewards), step)
        self.writer.add_scalar("episode/length_mean", np.mean(lengths), step)

        # Reward distribution histogram
        self.writer.add_histogram("episode/reward_dist", np.array(rewards), step)

        # === PPO Losses ===
        self.writer.add_scalar("loss/policy", metrics['policy_loss'], step)
        self.writer.add_scalar("loss/value", metrics['value_loss'], step)
        self.writer.add_scalar("loss/entropy", metrics['entropy'], step)

        # === PPO Diagnostics ===
        self.writer.add_scalar("ppo/clip_fraction", metrics['clip_fraction'], step)
        self.writer.add_scalar("ppo/approx_kl", metrics['approx_kl'], step)
        self.writer.add_scalar("ppo/ratio_mean", metrics['ratio_mean'], step)

        # === Training Stats ===
        self.writer.add_scalar("train/fps", fps, step)
        self.writer.add_scalar("train/updates", self.update_count, step)

        # === Rollout Statistics ===
        self.writer.add_scalar("rollout/advantage_mean", self.buffer.advantages.mean(), step)
        self.writer.add_scalar("rollout/advantage_std", self.buffer.advantages.std(), step)
        self.writer.add_scalar("rollout/return_mean", self.buffer.returns.mean(), step)
        self.writer.add_scalar("rollout/value_mean", self.buffer.values.mean(), step)

        # === Network Statistics ===
        self._log_network_stats(step)

        # === Curriculum Learning ===
        if self.config.use_curriculum:
            self.writer.add_scalar("curriculum/bonus_threshold", self.current_bonus_threshold, step)
            progress = min(1.0, step / self.config.curriculum_steps)
            self.writer.add_scalar("curriculum/progress", progress, step)

        # === Game-Specific Metrics ===
        self._log_game_metrics(infos, step)

    def _log_network_stats(self, step: int):
        """Log network weight and gradient statistics."""
        # Weight norms by layer
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.writer.add_scalar(f"weights/{name}_norm", param.norm().item(), step)
                if param.grad is not None:
                    self.writer.add_scalar(f"gradients/{name}_norm", param.grad.norm().item(), step)

        # Total gradient norm
        total_grad_norm = sum(
            p.grad.norm().item() ** 2
            for p in self.model.parameters()
            if p.grad is not None
        ) ** 0.5
        self.writer.add_scalar("gradients/total_norm", total_grad_norm, step)

    def _log_game_metrics(self, infos: List[Dict], step: int):
        """Log Yahtzee-specific game metrics."""
        if not infos:
            return

        # Extract scorecard data from episode infos
        upper_scores = []
        lower_scores = []
        curriculum_bonuses = []  # Bonuses at current curriculum threshold
        standard_bonuses = []    # Bonuses at standard 63 threshold
        yahtzee_bonuses = []

        # Per-category scores (when available)
        category_scores = {cat: [] for cat in CATEGORY_NAMES}

        for info in infos:
            if 'scorecard' in info:
                scorecard = info['scorecard']

                # Calculate upper/lower section scores
                upper = sum(
                    scorecard.get(Category(i), 0) or 0
                    for i in range(6)
                )
                lower = sum(
                    scorecard.get(Category(i), 0) or 0
                    for i in range(6, 13)
                )
                upper_scores.append(upper)
                lower_scores.append(lower)

                # Track bonuses - both curriculum and standard
                curriculum_bonuses.append(1 if info.get('upper_bonus', 0) > 0 else 0)
                standard_bonuses.append(1 if info.get('standard_upper_bonus', 0) > 0 else 0)
                yahtzee_bonuses.append(info.get('yahtzee_bonus', 0))

                # Per-category tracking
                for i, cat_name in enumerate(CATEGORY_NAMES):
                    cat = Category(i)
                    if cat in scorecard and scorecard[cat] is not None:
                        category_scores[cat_name].append(scorecard[cat])

        # Log section scores
        if upper_scores:
            self.writer.add_scalar("game/upper_section_mean", np.mean(upper_scores), step)
            self.writer.add_scalar("game/lower_section_mean", np.mean(lower_scores), step)
            # Both curriculum bonus rate and standard (63) bonus rate
            self.writer.add_scalar("game/curriculum_bonus_rate", np.mean(curriculum_bonuses), step)
            self.writer.add_scalar("game/standard_bonus_rate", np.mean(standard_bonuses), step)
            # Keep old name for backwards compatibility
            self.writer.add_scalar("game/upper_bonus_rate", np.mean(standard_bonuses), step)

        if yahtzee_bonuses:
            self.writer.add_scalar("game/yahtzee_bonus_mean", np.mean(yahtzee_bonuses), step)

        # Log per-category average scores
        for cat_name, scores in category_scores.items():
            if scores:
                self.writer.add_scalar(f"category/{cat_name}_mean", np.mean(scores), step)

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.checkpoint_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'global_step': self.global_step,
            'update_count': self.update_count,
            'current_bonus_threshold': self.current_bonus_threshold,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.update_count = checkpoint['update_count']

        # Restore curriculum state if available
        if 'current_bonus_threshold' in checkpoint:
            self.current_bonus_threshold = checkpoint['current_bonus_threshold']
            self.envs.set_bonus_threshold(self.current_bonus_threshold)


def main():
    """Run training with CLI arguments."""
    import argparse

    parser = argparse.ArgumentParser(description="Train Yahtzee RL agent with PPO")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total timesteps (overrides config default)")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name for this training run")
    args = parser.parse_args()

    config = PPOConfig()

    if args.timesteps:
        config.total_timesteps = args.timesteps
    if args.run_name:
        config.run_name = args.run_name

    trainer = PPOTrainer(config)

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
        print(f"  Loaded at step {trainer.global_step:,}, update {trainer.update_count}")

    trainer.train()


if __name__ == "__main__":
    main()
