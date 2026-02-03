"""Tests for the YahtzeeNet neural network."""

import torch
import numpy as np
import pytest

from yahtzee_rl.model import YahtzeeNet


class TestYahtzeeNetBasics:
    """Basic structure and initialization tests."""

    def test_initialization(self):
        """Model should initialize without error."""
        model = YahtzeeNet()
        assert isinstance(model, torch.nn.Module)

    def test_parameter_count(self):
        """Model should have reasonable number of parameters."""
        model = YahtzeeNet()
        num_params = sum(p.numel() for p in model.parameters())
        # Complex architecture with separate encoders, residual blocks, and deep heads
        # Should be around 900k-1.5M parameters
        assert 500000 < num_params < 2000000

    def test_custom_dimensions(self):
        """Should accept custom obs_dim and hidden_dim."""
        model = YahtzeeNet(obs_dim=50, hidden_dim=256)
        obs = torch.randn(50)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        probs, value = model(obs, keep_mask, score_mask)
        assert probs.shape == (45,)


class TestYahtzeeNetForward:
    """Tests for forward pass."""

    @pytest.fixture
    def model(self):
        """Create a model for testing."""
        return YahtzeeNet()

    @pytest.fixture
    def valid_inputs(self):
        """Create valid inputs."""
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)
        return obs, keep_mask, score_mask

    def test_output_shapes_unbatched(self, model, valid_inputs):
        """Unbatched input should return unbatched output."""
        obs, keep_mask, score_mask = valid_inputs
        probs, value = model(obs, keep_mask, score_mask)

        assert probs.shape == (45,)
        assert value.shape == (1,)

    def test_output_shapes_batched(self, model):
        """Batched input should return batched output."""
        batch_size = 16
        obs = torch.randn(batch_size, 45)
        keep_mask = torch.ones(batch_size, 32, dtype=torch.bool)
        score_mask = torch.ones(batch_size, 13, dtype=torch.bool)

        probs, value = model(obs, keep_mask, score_mask)

        assert probs.shape == (batch_size, 45)
        assert value.shape == (batch_size, 1)

    def test_probs_sum_to_one(self, model, valid_inputs):
        """Action probabilities should sum to 1."""
        obs, keep_mask, score_mask = valid_inputs
        probs, _ = model(obs, keep_mask, score_mask)

        assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)

    def test_probs_non_negative(self, model, valid_inputs):
        """All probabilities should be non-negative."""
        obs, keep_mask, score_mask = valid_inputs
        probs, _ = model(obs, keep_mask, score_mask)

        assert torch.all(probs >= 0)

    def test_masked_actions_zero_prob(self, model):
        """Masked (illegal) actions should have zero probability."""
        obs = torch.randn(45)
        # Only allow first 5 keep actions and first 3 score actions
        keep_mask = torch.zeros(32, dtype=torch.bool)
        keep_mask[:5] = True
        score_mask = torch.zeros(13, dtype=torch.bool)
        score_mask[:3] = True

        probs, _ = model(obs, keep_mask, score_mask)

        # Illegal keep actions (5-31) should be zero
        assert torch.all(probs[5:32] == 0)
        # Illegal score actions (35-44) should be zero
        assert torch.all(probs[35:] == 0)
        # Legal actions should have non-zero prob
        assert torch.all(probs[:5] > 0)
        assert torch.all(probs[32:35] > 0)

    def test_all_keep_masked(self, model):
        """When all keep actions masked, should only use score actions."""
        obs = torch.randn(45)
        keep_mask = torch.zeros(32, dtype=torch.bool)  # No keep allowed
        score_mask = torch.ones(13, dtype=torch.bool)

        probs, _ = model(obs, keep_mask, score_mask)

        assert torch.all(probs[:32] == 0)
        assert torch.isclose(probs[32:].sum(), torch.tensor(1.0), atol=1e-5)

    def test_all_score_masked_except_one(self, model):
        """With one score action, should concentrate probability."""
        obs = torch.randn(45)
        keep_mask = torch.zeros(32, dtype=torch.bool)
        score_mask = torch.zeros(13, dtype=torch.bool)
        score_mask[0] = True  # Only category 0 available

        probs, _ = model(obs, keep_mask, score_mask)

        # All probability should be on action 32 (score category 0)
        assert torch.isclose(probs[32], torch.tensor(1.0), atol=1e-5)


class TestYahtzeeNetGetActionAndValue:
    """Tests for get_action_and_value method."""

    @pytest.fixture
    def model(self):
        return YahtzeeNet()

    def test_returns_valid_action(self, model):
        """Should return a valid action index."""
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        action, log_prob, value = model.get_action_and_value(
            obs, keep_mask, score_mask
        )

        assert 0 <= action < 45
        assert isinstance(action, int)

    def test_respects_mask(self, model):
        """Sampled action should always be legal."""
        obs = torch.randn(45)
        # Only allow score actions 0-2
        keep_mask = torch.zeros(32, dtype=torch.bool)
        score_mask = torch.zeros(13, dtype=torch.bool)
        score_mask[:3] = True

        for _ in range(100):  # Sample many times
            action, _, _ = model.get_action_and_value(
                obs, keep_mask, score_mask
            )
            # Should be in range 32-34 (score actions 0-2)
            assert 32 <= action <= 34

    def test_log_prob_is_valid(self, model):
        """Log probability should be a finite negative number."""
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        _, log_prob, _ = model.get_action_and_value(
            obs, keep_mask, score_mask
        )

        assert torch.isfinite(log_prob)
        assert log_prob <= 0  # Log of probability is non-positive

    def test_value_is_finite(self, model):
        """Value should be a finite number."""
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        _, _, value = model.get_action_and_value(
            obs, keep_mask, score_mask
        )

        assert torch.isfinite(value)

    def test_deterministic_mode(self, model):
        """Deterministic mode should always return same action."""
        torch.manual_seed(42)
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        actions = [
            model.get_action_and_value(
                obs, keep_mask, score_mask, deterministic=True
            )[0]
            for _ in range(10)
        ]

        assert len(set(actions)) == 1  # All same action

    def test_stochastic_mode_varies(self, model):
        """Stochastic mode should sample different actions."""
        torch.manual_seed(42)
        obs = torch.randn(45)
        keep_mask = torch.ones(32, dtype=torch.bool)
        score_mask = torch.ones(13, dtype=torch.bool)

        actions = [
            model.get_action_and_value(
                obs, keep_mask, score_mask, deterministic=False
            )[0]
            for _ in range(100)
        ]

        # Should have some variety (very unlikely all same by chance)
        assert len(set(actions)) > 1


class TestYahtzeeNetEvaluateActions:
    """Tests for evaluate_actions method."""

    @pytest.fixture
    def model(self):
        return YahtzeeNet()

    def test_output_shapes(self, model):
        """Should return correctly shaped tensors."""
        batch_size = 16
        obs = torch.randn(batch_size, 45)
        keep_mask = torch.ones(batch_size, 32, dtype=torch.bool)
        score_mask = torch.ones(batch_size, 13, dtype=torch.bool)
        actions = torch.randint(0, 45, (batch_size,))

        log_probs, entropy, values = model.evaluate_actions(
            obs, keep_mask, score_mask, actions
        )

        assert log_probs.shape == (batch_size,)
        assert entropy.shape == (batch_size,)
        assert values.shape == (batch_size, 1)

    def test_log_probs_non_positive(self, model):
        """Log probabilities should be non-positive."""
        batch_size = 16
        obs = torch.randn(batch_size, 45)
        keep_mask = torch.ones(batch_size, 32, dtype=torch.bool)
        score_mask = torch.ones(batch_size, 13, dtype=torch.bool)
        actions = torch.randint(0, 45, (batch_size,))

        log_probs, _, _ = model.evaluate_actions(
            obs, keep_mask, score_mask, actions
        )

        assert torch.all(log_probs <= 0)

    def test_entropy_non_negative(self, model):
        """Entropy should be non-negative."""
        batch_size = 16
        obs = torch.randn(batch_size, 45)
        keep_mask = torch.ones(batch_size, 32, dtype=torch.bool)
        score_mask = torch.ones(batch_size, 13, dtype=torch.bool)
        actions = torch.randint(0, 45, (batch_size,))

        _, entropy, _ = model.evaluate_actions(
            obs, keep_mask, score_mask, actions
        )

        assert torch.all(entropy >= 0)

    def test_entropy_decreases_with_fewer_options(self, model):
        """Entropy should be lower when fewer actions are legal."""
        obs = torch.randn(1, 45)
        actions = torch.tensor([32])  # Score action 0

        # All actions legal
        keep_mask_full = torch.ones(1, 32, dtype=torch.bool)
        score_mask_full = torch.ones(1, 13, dtype=torch.bool)
        _, entropy_full, _ = model.evaluate_actions(
            obs, keep_mask_full, score_mask_full, actions
        )

        # Only a few actions legal
        keep_mask_few = torch.zeros(1, 32, dtype=torch.bool)
        score_mask_few = torch.zeros(1, 13, dtype=torch.bool)
        score_mask_few[0, :3] = True
        _, entropy_few, _ = model.evaluate_actions(
            obs, keep_mask_few, score_mask_few, actions
        )

        assert entropy_few < entropy_full


class TestYahtzeeNetGradients:
    """Tests for gradient computation."""

    def test_gradients_flow(self):
        """Gradients should flow through the network."""
        model = YahtzeeNet()
        obs = torch.randn(16, 45)
        keep_mask = torch.ones(16, 32, dtype=torch.bool)
        score_mask = torch.ones(16, 13, dtype=torch.bool)
        actions = torch.randint(0, 45, (16,))

        log_probs, entropy, values = model.evaluate_actions(
            obs, keep_mask, score_mask, actions
        )

        # Compute a dummy loss
        loss = -log_probs.mean() + 0.5 * values.mean() - 0.01 * entropy.mean()
        loss.backward()

        # Check gradients exist for all parameters
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"NaN/Inf gradient for {name}"


class TestYahtzeeNetIntegration:
    """Integration tests with actual environment observations."""

    def test_with_real_observation(self):
        """Should work with observations from the environment."""
        from yahtzee_rl.env import YahtzeeEnv

        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        keep_mask, score_mask = env.get_action_masks()

        # Convert to tensors
        obs_t = torch.from_numpy(obs)
        keep_mask_t = torch.from_numpy(keep_mask)
        score_mask_t = torch.from_numpy(score_mask)

        model = YahtzeeNet()
        probs, value = model(obs_t, keep_mask_t, score_mask_t)

        assert probs.shape == (45,)
        assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)

    def test_play_full_game(self):
        """Should be able to play a complete game."""
        from yahtzee_rl.env import YahtzeeEnv, KeepAction, ScoreAction
        from yahtzee_rl.yahtzee_game import Category

        env = YahtzeeEnv(seed=42)
        model = YahtzeeNet()

        obs = env.reset()
        done = False
        total_reward = 0

        while not done:
            keep_mask, score_mask = env.get_action_masks()

            obs_t = torch.from_numpy(obs)
            keep_mask_t = torch.from_numpy(keep_mask)
            score_mask_t = torch.from_numpy(score_mask)

            action, _, _ = model.get_action_and_value(
                obs_t, keep_mask_t, score_mask_t
            )

            # Convert action index to action object
            if action < 32:
                action_obj = KeepAction.from_index(action)
            else:
                cat = Category(action - 32)
                action_obj = ScoreAction(category=cat)

            obs, reward, done, info = env.step(action_obj)
            total_reward += reward

        # Game should end with a valid score
        assert done
        assert total_reward >= 0
        assert 'final_score' in info
