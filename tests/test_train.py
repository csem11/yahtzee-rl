"""Tests for PPO training components."""

import torch
import numpy as np
import pytest
from pathlib import Path
import tempfile

from yahtzee_rl.train import (
    PPOConfig,
    RolloutBuffer,
    ParallelEnvs,
    PPOTrainer,
)


class TestPPOConfig:
    """Tests for PPOConfig."""

    def test_default_values(self):
        """Config should have sensible defaults."""
        config = PPOConfig()

        assert config.num_envs > 0
        assert config.total_timesteps > 0
        assert 0 < config.learning_rate < 1
        assert 0 < config.gamma <= 1
        assert 0 < config.gae_lambda <= 1
        assert 0 < config.clip_epsilon < 1

    def test_custom_values(self):
        """Config should accept custom values."""
        config = PPOConfig(
            num_envs=4,
            total_timesteps=10000,
            learning_rate=1e-4,
        )

        assert config.num_envs == 4
        assert config.total_timesteps == 10000
        assert config.learning_rate == 1e-4


class TestRolloutBuffer:
    """Tests for RolloutBuffer."""

    @pytest.fixture
    def buffer(self):
        """Create a buffer for testing."""
        return RolloutBuffer(num_steps=10, num_envs=4)

    def test_initialization(self, buffer):
        """Buffer should initialize with correct shapes."""
        assert buffer.obs.shape == (10, 4, 45)
        assert buffer.keep_masks.shape == (10, 4, 32)
        assert buffer.score_masks.shape == (10, 4, 13)
        assert buffer.actions.shape == (10, 4)
        assert buffer.rewards.shape == (10, 4)

    def test_add_step(self, buffer):
        """Should add a step of experience."""
        obs = np.random.randn(4, 45).astype(np.float32)
        keep_mask = np.ones((4, 32), dtype=bool)
        score_mask = np.ones((4, 13), dtype=bool)
        action = np.array([0, 1, 2, 3])
        reward = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        done = np.array([False, False, True, False])
        log_prob = np.array([-0.5, -0.5, -0.5, -0.5], dtype=np.float32)
        value = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)

        buffer.add(obs, keep_mask, score_mask, action, reward, done, log_prob, value)

        assert buffer.ptr == 1
        np.testing.assert_array_equal(buffer.obs[0], obs)
        np.testing.assert_array_equal(buffer.actions[0], action)

    def test_compute_advantages(self, buffer):
        """Should compute GAE advantages."""
        # Fill buffer with dummy data
        for i in range(10):
            buffer.add(
                obs=np.random.randn(4, 45).astype(np.float32),
                keep_mask=np.ones((4, 32), dtype=bool),
                score_mask=np.ones((4, 13), dtype=bool),
                action=np.zeros(4, dtype=np.int64),
                reward=np.ones(4, dtype=np.float32),
                done=np.zeros(4, dtype=bool),
                log_prob=np.zeros(4, dtype=np.float32),
                value=np.ones(4, dtype=np.float32) * 10,
            )

        last_values = np.ones(4, dtype=np.float32) * 10
        last_dones = np.zeros(4)

        buffer.compute_advantages(last_values, last_dones, gamma=0.99, gae_lambda=0.95)

        # Advantages and returns should be computed
        assert buffer.advantages.shape == (10, 4)
        assert buffer.returns.shape == (10, 4)
        assert not np.allclose(buffer.advantages, 0)

    def test_get_batches(self, buffer):
        """Should yield minibatches."""
        # Fill buffer
        for i in range(10):
            buffer.add(
                obs=np.random.randn(4, 45).astype(np.float32),
                keep_mask=np.ones((4, 32), dtype=bool),
                score_mask=np.ones((4, 13), dtype=bool),
                action=np.zeros(4, dtype=np.int64),
                reward=np.ones(4, dtype=np.float32),
                done=np.zeros(4, dtype=bool),
                log_prob=np.zeros(4, dtype=np.float32),
                value=np.ones(4, dtype=np.float32),
            )

        buffer.compute_advantages(
            np.ones(4), np.zeros(4), gamma=0.99, gae_lambda=0.95
        )

        batch_size = 8
        batches = list(buffer.get_batches(batch_size))

        # Should have 40 / 8 = 5 batches
        assert len(batches) == 5

        # Each batch should have correct keys
        for batch in batches:
            assert 'obs' in batch
            assert 'actions' in batch
            assert 'advantages' in batch
            assert batch['obs'].shape[0] == batch_size

    def test_reset(self, buffer):
        """Reset should clear the pointer."""
        buffer.ptr = 5
        buffer.reset()
        assert buffer.ptr == 0


class TestParallelEnvs:
    """Tests for ParallelEnvs."""

    @pytest.fixture
    def envs(self):
        """Create parallel environments."""
        return ParallelEnvs(num_envs=4, seed=42)

    def test_reset(self, envs):
        """Reset should return observations from all envs."""
        obs = envs.reset()

        assert obs.shape == (4, 45)
        assert obs.dtype == np.float32

    def test_get_masks(self, envs):
        """Should return action masks for all envs."""
        envs.reset()
        keep_masks, score_masks = envs.get_masks()

        assert keep_masks.shape == (4, 32)
        assert score_masks.shape == (4, 13)
        assert keep_masks.dtype == bool
        assert score_masks.dtype == bool

    def test_step(self, envs):
        """Should step all environments."""
        envs.reset()

        # Take action 0 (keep nothing) in all envs
        actions = np.zeros(4, dtype=np.int64)
        obs, rewards, dones, infos = envs.step(actions)

        assert obs.shape == (4, 45)
        assert rewards.shape == (4,)
        assert dones.shape == (4,)
        assert len(infos) == 4

    def test_step_with_score_action(self, envs):
        """Should handle score actions correctly."""
        envs.reset()

        # Take score action (category 0 = ones)
        actions = np.array([32, 32, 32, 32], dtype=np.int64)
        obs, rewards, dones, infos = envs.step(actions)

        # Should get rewards for scoring
        assert obs.shape == (4, 45)

    def test_auto_reset_on_done(self, envs):
        """Should auto-reset environments when done."""
        envs.reset()

        # Play until at least one env is done
        done_seen = False
        for _ in range(200):  # Max iterations
            keep_masks, score_masks = envs.get_masks()

            # Always score to progress the game
            actions = np.array([32, 33, 34, 35], dtype=np.int64)
            # Only use valid score actions
            for i in range(4):
                for j in range(13):
                    if score_masks[i, j]:
                        actions[i] = 32 + j
                        break

            obs, rewards, dones, infos = envs.step(actions)

            if np.any(dones):
                done_seen = True
                # Check that done env has terminal info
                for i, (done, info) in enumerate(zip(dones, infos)):
                    if done:
                        assert 'terminal_observation' in info
                        assert 'final_score' in info
                break

        assert done_seen, "No environment completed in 200 steps"


class TestPPOTrainer:
    """Tests for PPOTrainer."""

    @pytest.fixture
    def config(self):
        """Create a minimal config for testing."""
        return PPOConfig(
            num_envs=2,
            total_timesteps=256,
            rollout_steps=16,
            num_epochs=2,
            num_minibatches=2,
            log_interval=1,
            save_interval=100,
        )

    @pytest.fixture
    def trainer(self, config, tmp_path):
        """Create a trainer with temporary checkpoint dir."""
        config.checkpoint_dir = str(tmp_path)
        return PPOTrainer(config)

    def test_initialization(self, trainer):
        """Trainer should initialize correctly."""
        assert trainer.model is not None
        assert trainer.optimizer is not None
        assert trainer.buffer is not None
        assert trainer.global_step == 0

    def test_collect_rollout(self, trainer):
        """Should collect a rollout of experience."""
        obs = trainer.envs.reset()

        new_obs = trainer.collect_rollout(obs)

        # Should have filled the buffer
        assert trainer.buffer.ptr == trainer.config.rollout_steps
        # Global step should have increased
        expected_steps = trainer.config.rollout_steps * trainer.config.num_envs
        assert trainer.global_step == expected_steps
        # Should return new observations
        assert new_obs.shape == (trainer.config.num_envs, 45)

    def test_update(self, trainer):
        """Should perform a PPO update."""
        obs = trainer.envs.reset()
        trainer.collect_rollout(obs)

        metrics = trainer.update()

        assert 'policy_loss' in metrics
        assert 'value_loss' in metrics
        assert 'entropy' in metrics
        assert 'clip_fraction' in metrics
        assert trainer.update_count == 1

    def test_save_and_load_checkpoint(self, trainer, tmp_path):
        """Should save and load checkpoints."""
        # Do one update
        obs = trainer.envs.reset()
        trainer.collect_rollout(obs)
        trainer.update()

        # Save checkpoint
        trainer.save_checkpoint("test.pt")

        # Create a new trainer and load
        new_trainer = PPOTrainer(trainer.config)
        new_trainer.load_checkpoint(tmp_path / "test.pt")

        assert new_trainer.global_step == trainer.global_step
        assert new_trainer.update_count == trainer.update_count

    def test_train_short(self, trainer):
        """Should complete a short training run."""
        history = trainer.train()

        assert 'episode_rewards' in history
        assert 'policy_loss' in history
        assert trainer.global_step >= trainer.config.total_timesteps

    def test_model_improves(self):
        """Model should show some learning over training."""
        # This is a smoke test - we just check training doesn't crash
        # and produces reasonable outputs

        config = PPOConfig(
            num_envs=4,
            total_timesteps=1024,
            rollout_steps=32,
            num_epochs=2,
            num_minibatches=4,
            log_interval=100,
            save_interval=1000,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            config.checkpoint_dir = tmpdir
            trainer = PPOTrainer(config)
            history = trainer.train()

        # Should have completed training
        assert trainer.global_step >= config.total_timesteps


class TestPPOTrainerGradients:
    """Tests for gradient flow in training."""

    def test_gradients_computed(self, tmp_path):
        """Gradients should be computed during update."""
        config = PPOConfig(
            num_envs=2,
            total_timesteps=64,
            rollout_steps=8,
            num_epochs=1,
            num_minibatches=1,
            checkpoint_dir=str(tmp_path),
        )
        trainer = PPOTrainer(config)

        obs = trainer.envs.reset()
        trainer.collect_rollout(obs)

        # Store initial weights
        initial_weights = {
            name: param.clone()
            for name, param in trainer.model.named_parameters()
        }

        trainer.update()

        # Weights should have changed
        weights_changed = False
        for name, param in trainer.model.named_parameters():
            if not torch.allclose(param, initial_weights[name]):
                weights_changed = True
                break

        assert weights_changed, "Model weights didn't change after update"
