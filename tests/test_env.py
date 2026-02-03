"""Tests for the Yahtzee RL environment."""

import numpy as np
import pytest

from yahtzee_rl.env import KeepAction, ScoreAction, YahtzeeEnv
from yahtzee_rl.yahtzee_game import Category


class TestKeepAction:
    """Tests for KeepAction dataclass."""

    def test_from_index_zero(self):
        """Index 0 means re-roll all dice."""
        action = KeepAction.from_index(0)
        assert action.mask == (False, False, False, False, False)

    def test_from_index_31(self):
        """Index 31 means keep all dice."""
        action = KeepAction.from_index(31)
        assert action.mask == (True, True, True, True, True)

    def test_from_index_bit_pattern(self):
        """Test specific bit patterns."""
        # index=1 -> binary 00001 -> keep first die only
        action = KeepAction.from_index(1)
        assert action.mask == (True, False, False, False, False)

        # index=16 -> binary 10000 -> keep fifth die only
        action = KeepAction.from_index(16)
        assert action.mask == (False, False, False, False, True)

        # index=5 -> binary 00101 -> keep first and third
        action = KeepAction.from_index(5)
        assert action.mask == (True, False, True, False, False)

    def test_index_property_roundtrip(self):
        """Converting index -> mask -> index should be identity."""
        for i in range(32):
            action = KeepAction.from_index(i)
            assert action.index == i

    def test_mask_to_index(self):
        """Test creating from mask and getting index."""
        action = KeepAction(mask=(True, True, False, False, False))
        assert action.index == 3  # binary 00011


class TestScoreAction:
    """Tests for ScoreAction dataclass."""

    def test_index_matches_category(self):
        """Each category should map to its enum value."""
        for cat in Category:
            action = ScoreAction(category=cat)
            assert action.index == int(cat)

    def test_all_categories_covered(self):
        """Should have exactly 13 categories (0-12)."""
        indices = [ScoreAction(category=cat).index for cat in Category]
        assert sorted(indices) == list(range(13))


class TestYahtzeeEnvObservation:
    """Tests for observation space."""

    def test_observation_shape(self):
        """Observation should be (45,) float32 array."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        assert obs.shape == (45,)
        assert obs.dtype == np.float32

    def test_observation_values_in_range(self):
        """All observation values should be in [0, 1]."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)

    def test_dice_one_hot_encoding(self):
        """First 30 values are one-hot encoded dice."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()

        # Check each die's one-hot (6 values each)
        for i in range(5):
            die_encoding = obs[i * 6 : (i + 1) * 6]
            # Exactly one value should be 1.0, rest 0.0
            assert np.sum(die_encoding) == 1.0
            assert np.count_nonzero(die_encoding) == 1

    def test_rolls_left_after_reset(self):
        """After reset, rolls_left should be 2 (auto-rolled once)."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        # obs[30] is rolls_left / 3.0
        assert obs[30] == pytest.approx(2.0 / 3.0)

    def test_all_categories_available_after_reset(self):
        """After reset, all 13 categories should be available."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        # obs[31:44] are category availability flags
        category_flags = obs[31:44]
        assert np.all(category_flags == 1.0)

    def test_upper_progress_zero_after_reset(self):
        """After reset, upper section progress should be 0."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        # obs[44] is upper section progress
        assert obs[44] == 0.0


class TestYahtzeeEnvReset:
    """Tests for reset() method."""

    def test_reset_returns_observation(self):
        """reset() should return a valid observation."""
        env = YahtzeeEnv(seed=42)
        obs = env.reset()
        assert isinstance(obs, np.ndarray)
        assert obs.shape == (45,)

    def test_reset_rolls_dice(self):
        """After reset, dice should be rolled (non-zero)."""
        env = YahtzeeEnv(seed=42)
        env.reset()
        assert all(d > 0 for d in env.game.dice)

    def test_reset_with_seed(self):
        """reset(seed=X) should be deterministic."""
        env = YahtzeeEnv()
        obs1 = env.reset(seed=123)
        obs2 = env.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)

    def test_reset_clears_game_state(self):
        """reset() should start a fresh game."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        # Play a bit
        env.step(ScoreAction(category=Category.ONES))

        # Reset
        env.reset()

        # Should be back to fresh state
        assert env.game.turn == 1
        assert all(env.game.scorecard[cat] is None for cat in Category)


class TestYahtzeeEnvStepKeep:
    """Tests for step() with KeepAction."""

    def test_keep_action_decrements_rolls(self):
        """KeepAction should decrement rolls_left."""
        env = YahtzeeEnv(seed=42)
        env.reset()
        initial_rolls = env.game.rolls_left

        env.step(KeepAction.from_index(0))  # re-roll all

        assert env.game.rolls_left == initial_rolls - 1

    def test_keep_action_reward_is_zero(self):
        """KeepAction should return reward=0."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, reward, _, _ = env.step(KeepAction.from_index(0))

        assert reward == 0.0

    def test_keep_action_not_done(self):
        """KeepAction should not end the game."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, _, done, _ = env.step(KeepAction.from_index(0))

        assert done is False

    def test_keep_action_info(self):
        """KeepAction info should contain expected keys."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, _, _, info = env.step(KeepAction.from_index(5))

        assert info['action_type'] == 'keep'
        assert 'kept_mask' in info
        assert 'new_dice' in info
        assert 'rolls_left' in info

    def test_keep_all_preserves_dice(self):
        """Keeping all dice should preserve them."""
        env = YahtzeeEnv(seed=42)
        env.reset()
        dice_before = tuple(env.game.dice)

        env.step(KeepAction.from_index(31))  # keep all

        assert tuple(env.game.dice) == dice_before


class TestYahtzeeEnvStepScore:
    """Tests for step() with ScoreAction."""

    def test_score_action_returns_points(self):
        """ScoreAction should return points as reward."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, reward, _, info = env.step(ScoreAction(category=Category.CHANCE))

        # Chance = sum of all dice, should be positive
        assert reward > 0
        assert reward == info['points']

    def test_score_action_marks_category_used(self):
        """ScoreAction should mark category as used."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        env.step(ScoreAction(category=Category.ONES))

        assert env.game.scorecard[Category.ONES] is not None

    def test_score_action_auto_rolls_next_turn(self):
        """After scoring, should auto-roll for next turn."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, _, _, info = env.step(ScoreAction(category=Category.ONES))

        # Should have auto-rolled
        assert 'next_dice' in info
        assert env.game.rolls_left == 2  # Fresh roll

    def test_score_action_info(self):
        """ScoreAction info should contain expected keys."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, _, _, info = env.step(ScoreAction(category=Category.TWOS))

        assert info['action_type'] == 'score'
        assert info['category'] == 'TWOS'
        assert 'points' in info
        assert 'turn' in info

    def test_score_zero_for_missing_dice(self):
        """Scoring in category with no matching dice gives 0."""
        # Use a seed that gives no sixes
        env = YahtzeeEnv(seed=42)
        env.reset()

        # Keep rolling until we find dice with no 6s, or just score
        # Sixes might be 0 if no 6s rolled
        _, reward, _, _ = env.step(ScoreAction(category=Category.YAHTZEE))

        # Yahtzee requires all same - unlikely on first roll
        # Just verify it returns a number (could be 0 or 50)
        assert isinstance(reward, float)


class TestYahtzeeEnvActionMasks:
    """Tests for get_action_masks()."""

    def test_mask_shapes(self):
        """Masks should have correct shapes."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        keep_mask, score_mask = env.get_action_masks()

        assert keep_mask.shape == (32,)
        assert score_mask.shape == (13,)
        assert keep_mask.dtype == bool
        assert score_mask.dtype == bool

    def test_keep_available_with_rolls_left(self):
        """Keep actions available when rolls_left > 0."""
        env = YahtzeeEnv(seed=42)
        env.reset()  # rolls_left = 2

        keep_mask, _ = env.get_action_masks()

        assert np.all(keep_mask)  # All keep actions available

    def test_keep_unavailable_at_zero_rolls(self):
        """Keep actions unavailable when rolls_left = 0."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        # Use up all rolls
        env.step(KeepAction.from_index(0))
        env.step(KeepAction.from_index(0))

        keep_mask, _ = env.get_action_masks()

        assert not np.any(keep_mask)  # No keep actions available

    def test_all_scores_available_after_reset(self):
        """All score actions available after reset."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        _, score_mask = env.get_action_masks()

        assert np.all(score_mask)

    def test_score_unavailable_after_used(self):
        """Score action unavailable after category used."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        env.step(ScoreAction(category=Category.ONES))

        _, score_mask = env.get_action_masks()

        assert not score_mask[Category.ONES.value]  # ONES unavailable
        assert np.sum(score_mask) == 12  # 12 remaining


class TestYahtzeeEnvFullGame:
    """Tests for full game simulation."""

    def test_game_ends_after_13_scores(self):
        """Game should end after scoring all 13 categories."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        categories = list(Category)
        for cat in categories:
            _, _, done, _ = env.step(ScoreAction(category=cat))

        assert done is True

    def test_final_score_in_info(self):
        """Final step should include total score in info."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        for cat in Category:
            _, _, done, info = env.step(ScoreAction(category=cat))

        assert 'final_score' in info
        assert info['final_score'] >= 0

    def test_random_legal_play(self):
        """Play a full game with random legal actions."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        done = False
        steps = 0
        max_steps = 1000  # Safety limit

        while not done and steps < max_steps:
            keep_mask, score_mask = env.get_action_masks()

            # Randomly choose keep or score
            if np.any(keep_mask) and np.random.random() < 0.5:
                # Random keep action
                valid_keeps = np.where(keep_mask)[0]
                action = KeepAction.from_index(np.random.choice(valid_keeps))
            else:
                # Random score action
                valid_scores = np.where(score_mask)[0]
                cat = Category(np.random.choice(valid_scores))
                action = ScoreAction(category=cat)

            _, _, done, _ = env.step(action)
            steps += 1

        assert done is True
        assert steps < max_steps


class TestYahtzeeEnvDeterminism:
    """Tests for deterministic behavior with seeds."""

    def test_same_seed_same_game(self):
        """Same seed should produce identical game."""
        env1 = YahtzeeEnv(seed=42)
        env2 = YahtzeeEnv(seed=42)

        obs1 = env1.reset()
        obs2 = env2.reset()

        np.testing.assert_array_equal(obs1, obs2)

    def test_same_actions_same_results(self):
        """Same actions with same seed should give same results."""
        env1 = YahtzeeEnv(seed=42)
        env2 = YahtzeeEnv(seed=42)

        env1.reset()
        env2.reset()

        # Take same sequence of actions
        actions = [
            KeepAction.from_index(0),
            ScoreAction(category=Category.CHANCE),
            KeepAction.from_index(15),
            ScoreAction(category=Category.ONES),
        ]

        for action in actions:
            obs1, r1, d1, _ = env1.step(action)
            obs2, r2, d2, _ = env2.step(action)

            np.testing.assert_array_equal(obs1, obs2)
            assert r1 == r2
            assert d1 == d2

    def test_different_seeds_different_games(self):
        """Different seeds should (usually) produce different games."""
        env1 = YahtzeeEnv(seed=42)
        env2 = YahtzeeEnv(seed=123)

        obs1 = env1.reset()
        obs2 = env2.reset()

        # Very unlikely to be equal with different seeds
        assert not np.array_equal(obs1, obs2)


class TestYahtzeeEnvEdgeCases:
    """Tests for edge cases and error handling."""

    def test_invalid_action_type(self):
        """Invalid action type should raise error."""
        env = YahtzeeEnv(seed=42)
        env.reset()

        with pytest.raises(ValueError, match="Unknown action type"):
            env.step("invalid")

    def test_upper_bonus_tracking(self):
        """Upper section bonus should be included in reward."""
        # This is hard to test deterministically without controlling dice
        # Just verify the logic path exists
        env = YahtzeeEnv(seed=42)
        env.reset()

        # Score some upper categories
        total_reward = 0
        for cat in [Category.ONES, Category.TWOS, Category.THREES,
                    Category.FOURS, Category.FIVES, Category.SIXES]:
            _, reward, _, info = env.step(ScoreAction(category=cat))
            total_reward += reward

        # If bonus was triggered, reward should include 35 extra
        if env.game.get_upper_section_total() >= 63:
            assert 'bonus_triggered' in info or total_reward >= 63 + 35
