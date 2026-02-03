"""
Curriculum-Based PPO Training for Yahtzee.

Uses the 3-phase category-focused curriculum:
- Phase 1: Single-category mini-games
- Phase 2: Category group training
- Phase 3: Full game refinement
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import time
from pathlib import Path
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter

from yahtzee_rl.env import KeepAction, ScoreAction
from yahtzee_rl.model import YahtzeeNet
from yahtzee_rl.yahtzee_game import Category
from yahtzee_rl.curriculum import CurriculumManager, ParallelCurriculumEnvs

# Category names for logging
CATEGORY_NAMES = [
    "Ones", "Twos", "Threes", "Fours", "Fives", "Sixes",
    "ThreeOfKind", "FourOfKind", "FullHouse", "SmallStraight",
    "LargeStraight", "Yahtzee", "Chance"
]


@dataclass
class CurriculumPPOConfig:
    """PPO hyperparameters for curriculum training."""

    # Environment
    num_envs: int = 16
    seed: int = 42

    # Training
    total_timesteps: int = 300_000_000  # ~270M for full curriculum + buffer
    learning_rate: float = 1e-4         # Reduced from 2.5e-4 for stability
    lr_end_factor: float = 0.1          # LR decays to 10% by end of training
    gamma: float = 0.995
    gae_lambda: float = 0.97

    # PPO specific
    rollout_steps: int = 256  # Longer rollouts stabilize advantage estimates
    num_epochs: int = 4       # Reduced from 6 to prevent overfitting to recent rollouts
    num_minibatches: int = 8
    clip_epsilon: float = 0.1  # Reduced from 0.2 for more conservative updates
    clip_value: bool = True
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Exploration settings (adaptive entropy + epsilon-greedy)
    entropy_coef_base: float = 0.10      # Reduced from 0.15
    entropy_coef_min: float = 0.01       # Reduced from 0.03
    keep_exploration_epsilon: float = 0.3  # Reduced from 0.4
    keep_exploration_min: float = 0.02     # Reduced from 0.05

    # Network
    hidden_dim: int = 512
    num_layers: int = 3
    num_res_blocks: int = 3

    # Curriculum
    require_performance: bool = True  # Require performance threshold to advance

    # Logging
    log_interval: int = 50
    save_interval: int = 500
    checkpoint_dir: str = "checkpoints_curriculum"
    log_dir: str = "runs"
    run_name: Optional[str] = None


class RolloutBuffer:
    """Stores rollout data for PPO training."""

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int = 58):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_dim = obs_dim

        self.obs = np.zeros((num_steps, num_envs, obs_dim), dtype=np.float32)
        self.keep_masks = np.zeros((num_steps, num_envs, 32), dtype=bool)
        self.score_masks = np.zeros((num_steps, num_envs, 13), dtype=bool)
        self.actions = np.zeros((num_steps, num_envs), dtype=np.int64)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((num_steps, num_envs), dtype=bool)
        self.log_probs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.ptr = 0

    def add(self, obs, keep_mask, score_mask, action, reward, done, log_prob, value):
        self.obs[self.ptr] = obs
        self.keep_masks[self.ptr] = keep_mask
        self.score_masks[self.ptr] = score_mask
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.log_probs[self.ptr] = log_prob
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_advantages(self, last_values, last_dones, gamma, gae_lambda):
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
        total_size = self.num_steps * self.num_envs
        indices = np.random.permutation(total_size)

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
        self.ptr = 0


class CurriculumPPOTrainer:
    """PPO trainer with curriculum learning."""

    def __init__(self, config: CurriculumPPOConfig, writer: Optional[SummaryWriter] = None):
        self.config = config

        # Set seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Curriculum manager
        self.curriculum = CurriculumManager(require_performance=config.require_performance)

        # Create environments
        self.envs = ParallelCurriculumEnvs(
            config.num_envs,
            self.curriculum,
            seed=config.seed
        )

        # Create model and optimizer
        self.model = YahtzeeNet(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_res_blocks=config.num_res_blocks,
        ).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=config.learning_rate, eps=1e-5
        )

        # Learning rate scheduler - linear decay over training
        total_updates = config.total_timesteps // (config.rollout_steps * config.num_envs)
        self.scheduler = optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=1.0,
            end_factor=config.lr_end_factor,
            total_iters=total_updates
        )

        # Rollout buffer
        self.buffer = RolloutBuffer(config.rollout_steps, config.num_envs)

        # Tracking
        self.global_step = 0
        self.update_count = 0
        self.episode_rewards: List[float] = []
        self.episode_infos: List[Dict] = []

        # Adaptive exploration state
        self.current_entropy_coef = config.entropy_coef_base
        self.current_keep_epsilon = config.keep_exploration_epsilon
        self.forced_keep_count = 0  # Track epsilon-greedy interventions

        # Checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # TensorBoard writer
        if writer is not None:
            self.writer = writer
        else:
            run_name = config.run_name or f"curriculum_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            log_path = Path(config.log_dir) / run_name
            self.writer = SummaryWriter(log_path)
            self._log_hyperparameters()

    def _log_hyperparameters(self):
        """Log hyperparameters to TensorBoard."""
        hparams = {
            'num_envs': self.config.num_envs,
            'learning_rate': self.config.learning_rate,
            'gamma': self.config.gamma,
            'rollout_steps': self.config.rollout_steps,
            'hidden_dim': self.config.hidden_dim,
            'require_performance': self.config.require_performance,
            'entropy_coef_base': self.config.entropy_coef_base,
            'entropy_coef_min': self.config.entropy_coef_min,
            'keep_exploration_epsilon': self.config.keep_exploration_epsilon,
        }
        hparam_str = "\n".join(f"- **{k}**: {v}" for k, v in hparams.items())
        self.writer.add_text("hyperparameters", hparam_str, 0)

    def _update_exploration_params(self):
        """
        Update entropy coefficient and epsilon based on overall training progress.

        Uses smooth decay based on total steps rather than per-stage performance,
        which prevents exploration from spiking on stage transitions.
        """
        # Overall progress through entire training (0 to 1)
        overall_progress = min(self.global_step / self.config.total_timesteps, 1.0)

        # Smooth exponential-ish decay based on overall progress
        # This prevents exploration from resetting when curriculum advances
        decay_factor = 1.0 - overall_progress * 0.9  # Goes from 1.0 to 0.1

        self.current_entropy_coef = max(
            self.config.entropy_coef_min,
            self.config.entropy_coef_base * decay_factor
        )
        self.current_keep_epsilon = max(
            self.config.keep_exploration_min,
            self.config.keep_exploration_epsilon * decay_factor
        )

    def collect_rollout(self, obs: np.ndarray) -> np.ndarray:
        """Collect a rollout of experience."""
        self.buffer.reset()
        rollout_forced_keeps = 0

        for _ in range(self.config.rollout_steps):
            keep_masks, score_masks = self.envs.get_masks()

            obs_t = torch.from_numpy(obs).to(self.device)
            keep_masks_t = torch.from_numpy(keep_masks).to(self.device)
            score_masks_t = torch.from_numpy(score_masks).to(self.device)

            with torch.no_grad():
                probs, values = self.model(obs_t, keep_masks_t, score_masks_t)
                dist = torch.distributions.Categorical(probs)
                actions = dist.sample()
                log_probs = dist.log_prob(actions)

            actions_np = actions.cpu().numpy()

            # Epsilon-greedy exploration: force keep actions when rolls are available
            # This ensures the agent explores rerolling instead of always scoring
            # Convert log_probs to numpy for potential modification
            log_probs_np = log_probs.cpu().numpy()

            for i in range(self.config.num_envs):
                can_keep = keep_masks[i].any()  # Has rolls remaining
                chose_score = actions_np[i] >= 32  # Chose a score action

                if can_keep and chose_score and np.random.random() < self.current_keep_epsilon:
                    # Force a random keep action instead
                    valid_keep_indices = np.where(keep_masks[i])[0]
                    actions_np[i] = np.random.choice(valid_keep_indices)
                    # Recompute log_prob for the forced action (index into batch distribution)
                    log_probs_np[i] = torch.log(probs[i, actions_np[i]]).item()
                    rollout_forced_keeps += 1

            next_obs, rewards, dones, infos = self.envs.step(actions_np)

            # Track completed episodes
            for done, info in zip(dones, infos):
                if done:
                    score = info.get('final_score', info.get('points', 0))
                    self.episode_rewards.append(score)
                    self.episode_infos.append(info)

            self.buffer.add(
                obs=obs,
                keep_mask=keep_masks,
                score_mask=score_masks,
                action=actions_np,
                reward=rewards,
                done=dones,
                log_prob=log_probs_np,  # Use the potentially modified numpy array
                value=values.squeeze(-1).cpu().numpy(),
            )

            obs = next_obs
            self.global_step += self.config.num_envs

        # Track forced exploration
        self.forced_keep_count += rollout_forced_keeps

        # Update curriculum step count
        steps_this_rollout = self.config.rollout_steps * self.config.num_envs
        self.curriculum.add_steps(steps_this_rollout)

        # Compute advantages
        with torch.no_grad():
            keep_masks, score_masks = self.envs.get_masks()
            obs_t = torch.from_numpy(obs).to(self.device)
            keep_masks_t = torch.from_numpy(keep_masks).to(self.device)
            score_masks_t = torch.from_numpy(score_masks).to(self.device)
            _, last_values = self.model(obs_t, keep_masks_t, score_masks_t)
            last_values = last_values.squeeze(-1).cpu().numpy()

        last_dones = np.zeros(self.config.num_envs)
        self.buffer.compute_advantages(
            last_values, last_dones, self.config.gamma, self.config.gae_lambda
        )

        return obs

    def update(self) -> Dict[str, float]:
        """Perform PPO update."""
        batch_size = (
            self.config.rollout_steps * self.config.num_envs
        ) // self.config.num_minibatches

        # Normalize advantages
        adv_mean = self.buffer.advantages.mean()
        adv_std = self.buffer.advantages.std() + 1e-8
        self.buffer.advantages = (self.buffer.advantages - adv_mean) / adv_std

        policy_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        grad_norms = []

        for _ in range(self.config.num_epochs):
            for batch in self.buffer.get_batches(batch_size):
                obs = batch['obs'].to(self.device)
                keep_masks = batch['keep_masks'].to(self.device)
                score_masks = batch['score_masks'].to(self.device)
                actions = batch['actions'].to(self.device)
                old_log_probs = batch['log_probs'].to(self.device)
                advantages = batch['advantages'].to(self.device)
                returns = batch['returns'].to(self.device)

                new_log_probs, entropy, values = self.model.evaluate_actions(
                    obs, keep_masks, score_masks, actions
                )
                values = values.squeeze(-1)

                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(
                    ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon
                ) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = 0.5 * ((values - returns) ** 2).mean()
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    + self.current_entropy_coef * entropy_loss  # Use adaptive entropy
                )

                self.optimizer.zero_grad()
                loss.backward()

                # Calculate gradient norm before clipping (for monitoring)
                grad_norm = sum(
                    p.grad.norm().item() ** 2
                    for p in self.model.parameters()
                    if p.grad is not None
                ) ** 0.5
                grad_norms.append(grad_norm)

                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(-entropy_loss.item())

                with torch.no_grad():
                    clip_frac = (
                        (torch.abs(ratio - 1) > self.config.clip_epsilon)
                        .float()
                        .mean()
                        .item()
                    )
                    clip_fractions.append(clip_frac)

        # Step the learning rate scheduler
        self.scheduler.step()
        self.update_count += 1

        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_losses),
            'clip_fraction': np.mean(clip_fractions),
            'grad_norm': np.mean(grad_norms),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
        }

    def _check_curriculum_advance(self) -> np.ndarray | None:
        """Check if we should advance curriculum and do so if needed.

        Returns:
            New observations if curriculum advanced, None otherwise.
        """
        if self.curriculum.should_advance():
            progress = self.curriculum.get_progress_info()
            old_stage = progress['stage_name']

            advanced = self.curriculum.advance()
            if advanced:
                new_progress = self.curriculum.get_progress_info()
                print(f"\n{'='*60}")
                print(f"CURRICULUM ADVANCED!")
                print(f"  From: {old_stage}")
                print(f"  To:   {new_progress['stage_name']}")
                print(f"  Performance: {progress['avg_performance']:.1f} "
                      f"(threshold: {progress['performance_threshold']:.1f})")
                print(f"{'='*60}\n")

                # Recreate environments for new stage and get fresh observations
                new_obs = self.envs.update_curriculum_stage()

                # Log advancement
                self.writer.add_scalar("curriculum/advancement",
                                      new_progress['phase'] * 100 + new_progress['stage'],
                                      self.global_step)

                return new_obs
            else:
                print(f"\n{'='*60}")
                print("CURRICULUM COMPLETE!")
                print(f"Total steps: {self.global_step:,}")
                print(f"{'='*60}\n")

        return None

    def _log_to_tensorboard(self, metrics: Dict[str, float], fps: float):
        """Log metrics to TensorBoard - focused on what matters."""
        step = self.global_step
        progress = self.curriculum.get_progress_info()

        # =================================================================
        # 1. PERFORMANCE (most important - how well is the agent doing?)
        # =================================================================
        if self.episode_rewards:
            rewards = self.episode_rewards[-100:]
            self.writer.add_scalar("1_perf/score", np.mean(rewards), step)
            self.writer.add_scalar("1_perf/threshold", progress['performance_threshold'], step)

            # Key metric: how close to advancing? (1.0 = ready)
            if progress['performance_threshold'] > 0:
                ratio = np.mean(rewards) / progress['performance_threshold']
                self.writer.add_scalar("1_perf/pct_of_threshold", ratio * 100, step)

        # =================================================================
        # 2. CURRICULUM (where are we in training?)
        # =================================================================
        # Stage as "phase.stage" (e.g., 1.03 = Phase 1, Stage 3)
        stage_num = progress['phase'] + progress['stage'] / 100.0
        self.writer.add_scalar("2_curriculum/stage", stage_num, step)

        # How far through current stage (0-100%)
        self.writer.add_scalar("2_curriculum/stage_pct", progress['step_progress'] * 100, step)

        # =================================================================
        # 3. TRAINING HEALTH (is learning stable?)
        # =================================================================
        self.writer.add_scalar("3_health/policy_loss", metrics['policy_loss'], step)
        self.writer.add_scalar("3_health/value_loss", metrics['value_loss'], step)
        self.writer.add_scalar("3_health/clip_fraction", metrics['clip_fraction'], step)
        self.writer.add_scalar("3_health/grad_norm", metrics['grad_norm'], step)

        # =================================================================
        # 4. HYPERPARAMS (what's the current config?)
        # =================================================================
        self.writer.add_scalar("4_params/learning_rate", metrics['learning_rate'], step)
        self.writer.add_scalar("4_params/entropy_coef", self.current_entropy_coef, step)
        self.writer.add_scalar("4_params/keep_epsilon", self.current_keep_epsilon, step)

        # =================================================================
        # 5. THROUGHPUT
        # =================================================================
        self.writer.add_scalar("5_speed/fps", fps, step)

        # =================================================================
        # Phase-specific metrics (rerolls, category scores, etc.)
        # =================================================================
        self._log_phase_specific_metrics(step, progress)

    def _log_phase_specific_metrics(self, step: int, progress: Dict):
        """Log metrics specific to current curriculum phase."""
        phase = progress['phase']
        recent_infos = self.episode_infos[-100:] if self.episode_infos else []

        # Track reroll usage (important for all phases)
        rerolls = [info.get('rerolls_used', 0) for info in recent_infos if 'rerolls_used' in info]
        if rerolls:
            self.writer.add_scalar("1_perf/avg_rerolls", np.mean(rerolls), step)

        if phase == 1:
            self._log_single_category_metrics(step, recent_infos)
        elif phase == 2:
            self._log_section_metrics(step, recent_infos, upper=True)
        elif phase == 3:
            self._log_section_metrics(step, recent_infos, upper=False)
        elif phase == 4:
            self._log_full_game_metrics(step, recent_infos)

    def _log_single_category_metrics(self, step: int, infos: list):
        """Log single-category phase metrics."""
        if not infos:
            return

        points = [info.get('points') for info in infos if 'points' in info]
        if points:
            # Already logged as 1_perf/score, just add max for reference
            self.writer.add_scalar("1_perf/score_max", max(points), step)
    def _log_section_metrics(self, step: int, infos: list, upper: bool):
        """Log section metrics (upper or lower)."""
        if not infos:
            return

        totals = []
        for info in infos:
            scorecard = info.get('scorecard', {})
            if upper:
                total = sum(scorecard.get(name, 0) or 0
                           for name in ['ONES', 'TWOS', 'THREES', 'FOURS', 'FIVES', 'SIXES'])
            else:
                total = sum(scorecard.get(name, 0) or 0
                           for name in ['THREE_OF_KIND', 'FOUR_OF_KIND', 'FULL_HOUSE',
                                        'SMALL_STRAIGHT', 'LARGE_STRAIGHT', 'YAHTZEE', 'CHANCE'])
            totals.append(total)

        if totals:
            prefix = "upper" if upper else "lower"
            self.writer.add_scalar(f"6_section/{prefix}_avg", np.mean(totals), step)

            # For upper section, track bonus rate
            if upper:
                bonus_rate = sum(1 for t in totals if t >= 63) / len(totals)
                self.writer.add_scalar("6_section/bonus_rate", bonus_rate * 100, step)

    def _log_full_game_metrics(self, step: int, infos: list):
        """Log full game metrics."""
        if not infos:
            return

        upper_totals = []
        game_totals = []

        for info in infos:
            scorecard = info.get('scorecard', {})

            upper = sum(scorecard.get(Category(i).name, 0) or 0 for i in range(6))
            lower = sum(scorecard.get(Category(i).name, 0) or 0 for i in range(6, 13))
            bonus = 35 if upper >= 63 else 0

            upper_totals.append(upper)
            game_totals.append(upper + lower + bonus)

        if game_totals:
            # Main scores already logged as 1_perf/score
            # Just add bonus rate as key metric
            bonus_rate = sum(1 for u in upper_totals if u >= 63) / len(upper_totals)
            self.writer.add_scalar("6_section/bonus_rate", bonus_rate * 100, step)

    def train(self) -> Dict[str, Any]:
        """Run the full training loop."""
        print(f"Training on device: {self.device}")
        print(f"Total timesteps: {self.config.total_timesteps:,}")
        print(f"Starting curriculum: {self.curriculum.get_progress_info()['stage_name']}")
        print()

        obs = self.envs.reset()
        start_time = time.time()

        while self.global_step < self.config.total_timesteps:
            # Check for curriculum advancement
            new_obs = self._check_curriculum_advance()
            if new_obs is not None:
                # Curriculum advanced - use fresh observations from new environments
                obs = new_obs

            if self.curriculum.is_complete():
                print("Curriculum complete, continuing with full game training...")

            # Update adaptive exploration parameters based on performance
            self._update_exploration_params()

            # Collect rollout
            obs = self.collect_rollout(obs)

            # PPO update
            metrics = self.update()

            # Logging
            if self.update_count % self.config.log_interval == 0 and self.episode_rewards:
                elapsed = time.time() - start_time
                fps = self.global_step / elapsed

                recent_rewards = self.episode_rewards[-100:]
                progress = self.curriculum.get_progress_info()

                # Calculate avg rerolls for Phase 1
                recent_infos = self.episode_infos[-100:]
                rerolls = [info.get('rerolls_used', 0) for info in recent_infos if 'rerolls_used' in info]
                avg_rerolls = np.mean(rerolls) if rerolls else 0.0

                print(
                    f"Update {self.update_count} | "
                    f"Steps: {self.global_step:,} | "
                    f"FPS: {fps:.0f} | "
                    f"Stage: {progress['stage_name']} | "
                    f"Reward: {np.mean(recent_rewards):.1f} | "
                    f"Perf: {progress['avg_performance']:.1f}/{progress['performance_threshold']:.1f} | "
                    f"Rerolls: {avg_rerolls:.2f} | "
                    f"ε={self.current_keep_epsilon:.2f} H={self.current_entropy_coef:.3f}"
                )

                self._log_to_tensorboard(metrics, fps)

                # Clear tracked episodes (keep for curriculum tracking)
                self.episode_rewards = self.episode_rewards[-1000:]
                self.episode_infos = self.episode_infos[-1000:]

            # Save checkpoint
            if self.update_count % self.config.save_interval == 0:
                self.save_checkpoint(f"checkpoint_{self.update_count}.pt")

        # Final save
        self.save_checkpoint("final.pt")

        total_time = time.time() - start_time
        print(f"\nTraining complete in {total_time:.1f}s")

        self.writer.close()
        return {'total_steps': self.global_step}

    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.checkpoint_dir / filename
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'global_step': self.global_step,
            'update_count': self.update_count,
            'curriculum_state': {
                'phase': self.curriculum.state.phase,
                'stage': self.curriculum.state.stage,
                'steps_in_stage': self.curriculum.state.steps_in_stage,
                'total_steps': self.curriculum.state.total_steps,
                'recent_scores': self.curriculum.state.recent_scores,  # Save performance history
            },
        }, path)
        print(f"  Saved checkpoint: {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.update_count = checkpoint['update_count']

        # Restore curriculum state
        if 'curriculum_state' in checkpoint:
            cs = checkpoint['curriculum_state']
            self.curriculum.state.phase = cs['phase']
            self.curriculum.state.stage = cs['stage']
            self.curriculum.state.steps_in_stage = cs['steps_in_stage']
            self.curriculum.state.total_steps = cs['total_steps']
            # Restore performance history if available, otherwise seed with reasonable values
            if 'recent_scores' in cs and cs['recent_scores']:
                self.curriculum.state.recent_scores = cs['recent_scores']
            else:
                # Seed with estimated performance to prevent exploration spike
                # Phase 4 (full game) should have scores around 150-170
                if cs['phase'] == 4:
                    self.curriculum.state.recent_scores = [160.0] * 100
                elif cs['phase'] == 2:
                    self.curriculum.state.recent_scores = [100.0] * 100
                else:
                    self.curriculum.state.recent_scores = [55.0] * 100
            self.envs.update_curriculum_stage()


def main():
    """Run curriculum training."""
    import argparse

    parser = argparse.ArgumentParser(description="Train Yahtzee with curriculum learning")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total timesteps")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name for this training run")
    parser.add_argument("--no-performance-check", action="store_true",
                        help="Advance curriculum based on steps only, not performance")
    args = parser.parse_args()

    config = CurriculumPPOConfig()

    if args.timesteps:
        config.total_timesteps = args.timesteps
    if args.run_name:
        config.run_name = args.run_name
    if args.no_performance_check:
        config.require_performance = False

    trainer = CurriculumPPOTrainer(config)

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
        progress = trainer.curriculum.get_progress_info()
        print(f"  Loaded at step {trainer.global_step:,}")
        print(f"  Curriculum: {progress['stage_name']}")

    trainer.train()


if __name__ == "__main__":
    main()
