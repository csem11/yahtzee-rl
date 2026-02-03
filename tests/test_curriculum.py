"""Tests for curriculum learning components."""

import pytest
import numpy as np

from yahtzee_rl.yahtzee_game import Category
from yahtzee_rl.env import KeepAction, ScoreAction
from yahtzee_rl.curriculum import (
    SingleCategoryEnv,
    CategoryGroupEnv,
    CurriculumManager,
    ParallelCurriculumEnvs,
    PHASE1_CATEGORIES,
    PHASE2_GROUPS,
)


class TestSingleCategoryEnv:
    """Tests for Phase 1 single-category environment."""

    def test_initialization(self):
        """Test environment creates correctly."""
        env = SingleCategoryEnv(Category.ONES, seed=42)
        assert env.focus_category == Category.ONES
        assert env.NUM_KEEP_ACTIONS == 32
        assert env.NUM_SCORE_ACTIONS == 13

    def test_reset_returns_observation(self):
        """Test reset returns properly shaped observation."""
        env = SingleCategoryEnv(Category.THREES, seed=42)
        obs = env.reset()
        assert obs.shape == (58,)
        assert obs.dtype == np.float32

    def test_only_focus_category_available(self):
        """Test only the focus category is available for scoring."""
        env = SingleCategoryEnv(Category.FIVES, seed=42)
        env.reset()
        env.game.rolls_left = 0  # Force scoring to be allowed

        keep_mask, score_mask = env.get_action_masks()

        # Only FIVES should be available when scoring is allowed
        assert score_mask[Category.FIVES.value] == True
        assert score_mask.sum() == 1  # Only one category

    def test_keep_action_works(self):
        """Test keep/reroll actions work correctly."""
        env = SingleCategoryEnv(Category.ONES, seed=42)
        env.reset()

        action = KeepAction.from_index(0)  # Reroll all
        obs, reward, done, info = env.step(action)

        assert reward == info['shaping_reward']
        assert done == False
        assert info['action_type'] == 'keep'

    def test_score_action_ends_episode(self):
        """Test scoring ends the episode."""
        env = SingleCategoryEnv(Category.CHANCE, seed=42)
        env.reset()

        action = ScoreAction(Category.CHANCE)
        obs, reward, done, info = env.step(action)

        assert done == True
        assert info['action_type'] == 'score'
        assert 'final_score' in info
        assert reward == info['final_score']

    def test_wrong_category_raises_error(self):
        """Test scoring in wrong category raises error."""
        env = SingleCategoryEnv(Category.ONES, seed=42)
        env.reset()

        with pytest.raises(ValueError):
            env.step(ScoreAction(Category.TWOS))

    def test_determinism_with_seed(self):
        """Test same seed produces same results."""
        env1 = SingleCategoryEnv(Category.SIXES, seed=123)
        env2 = SingleCategoryEnv(Category.SIXES, seed=123)

        obs1 = env1.reset()
        obs2 = env2.reset()

        np.testing.assert_array_equal(obs1, obs2)

    def test_all_categories_work(self):
        """Test each category can be used as focus."""
        for cat in Category:
            env = SingleCategoryEnv(cat, seed=42)
            obs = env.reset()
            assert obs.shape == (58,)

            # Score in the category
            action = ScoreAction(cat)
            _, _, done, _ = env.step(action)
            assert done == True


class TestCategoryGroupEnv:
    """Tests for Phase 2 category group environment."""

    def test_initialization(self):
        """Test environment creates correctly."""
        categories = [Category.ONES, Category.TWOS, Category.THREES]
        env = CategoryGroupEnv(categories, seed=42)

        assert env.allowed_categories == set(categories)

    def test_reset_clears_used(self):
        """Test reset clears used categories."""
        categories = [Category.ONES, Category.TWOS]
        env = CategoryGroupEnv(categories, seed=42)
        env.reset()

        assert len(env.used_categories) == 0

    def test_only_allowed_categories_available(self):
        """Test only allowed categories show as available."""
        categories = [Category.FULL_HOUSE, Category.YAHTZEE]
        env = CategoryGroupEnv(categories, seed=42)
        env.reset()
        env.game.rolls_left = 0  # Force scoring to be allowed

        keep_mask, score_mask = env.get_action_masks()

        # Only allowed categories should be available when scoring is allowed
        for cat in Category:
            if cat in categories:
                assert score_mask[cat.value] == True
            else:
                assert score_mask[cat.value] == False

    def test_category_becomes_unavailable_after_use(self):
        """Test used categories become unavailable."""
        categories = [Category.ONES, Category.TWOS]
        env = CategoryGroupEnv(categories, seed=42)
        env.reset()

        # Score in ONES
        env.step(ScoreAction(Category.ONES))
        env.game.rolls_left = 0  # Force scoring to be allowed

        keep_mask, score_mask = env.get_action_masks()
        assert score_mask[Category.ONES.value] == False
        assert score_mask[Category.TWOS.value] == True

    def test_episode_ends_when_all_used(self):
        """Test episode ends when all allowed categories are used."""
        categories = [Category.ONES, Category.TWOS]
        env = CategoryGroupEnv(categories, seed=42)
        env.reset()

        # Score in ONES
        _, _, done1, _ = env.step(ScoreAction(Category.ONES))
        assert done1 == False

        # Score in TWOS
        _, _, done2, info = env.step(ScoreAction(Category.TWOS))
        assert done2 == True
        assert 'final_score' in info

    def test_full_upper_section(self):
        """Test full upper section group."""
        upper = [Category.ONES, Category.TWOS, Category.THREES,
                 Category.FOURS, Category.FIVES, Category.SIXES]
        env = CategoryGroupEnv(upper, seed=42)
        env.reset()

        # Play all 6 turns
        for i, cat in enumerate(upper):
            _, _, done, info = env.step(ScoreAction(cat))
            if i < 5:
                assert done == False
            else:
                assert done == True

    def test_keep_actions_work(self):
        """Test keep actions work within group env."""
        categories = [Category.YAHTZEE]
        env = CategoryGroupEnv(categories, seed=42)
        env.reset()

        # Reroll
        action = KeepAction.from_index(0)
        obs, reward, done, info = env.step(action)

        assert reward == info['shaping_reward']
        assert done == False


class TestCurriculumManager:
    """Tests for curriculum progression manager."""

    def test_starts_at_phase1_stage0(self):
        """Test curriculum starts at beginning."""
        cm = CurriculumManager()
        assert cm.state.phase == 1
        assert cm.state.stage == 0

    def test_get_current_config_phase1(self):
        """Test config returns single category for phase 1."""
        cm = CurriculumManager()
        config = cm.get_current_env_config()

        assert config['type'] == 'single_category'
        assert config['category'] == PHASE1_CATEGORIES[0]

    def test_record_episode_updates_performance(self):
        """Test recording episodes updates performance tracking."""
        cm = CurriculumManager()

        cm.record_episode(10.0)
        cm.record_episode(20.0)
        cm.record_episode(30.0)

        assert cm.get_average_performance() == 20.0

    def test_add_steps(self):
        """Test step counting works."""
        cm = CurriculumManager()
        cm.add_steps(1000)
        cm.add_steps(500)

        assert cm.state.steps_in_stage == 1500
        assert cm.state.total_steps == 1500

    def test_should_advance_requires_steps(self):
        """Test advancement requires minimum steps."""
        cm = CurriculumManager(require_performance=False)

        # Not enough steps
        cm.add_steps(100)
        assert cm.should_advance() == False

        # Add enough steps
        cm.add_steps(10_000_000)
        assert cm.should_advance() == True

    def test_advance_moves_to_next_stage(self):
        """Test advance increments stage."""
        cm = CurriculumManager()
        cm.state.steps_in_stage = 100_000_000  # Enough steps

        initial_stage = cm.state.stage
        cm.advance()

        assert cm.state.stage == initial_stage + 1
        assert cm.state.steps_in_stage == 0

    def test_advance_moves_to_next_phase(self):
        """Test advance moves to next phase when stages exhausted."""
        cm = CurriculumManager()

        # Set to last stage of phase 1
        cm.state.stage = len(PHASE1_CATEGORIES) - 1
        cm.state.steps_in_stage = 100_000_000

        cm.advance()

        assert cm.state.phase == 2
        assert cm.state.stage == 0

    def test_get_progress_info(self):
        """Test progress info is comprehensive."""
        cm = CurriculumManager()
        cm.add_steps(1000)
        cm.record_episode(15.0)

        info = cm.get_progress_info()

        assert 'phase' in info
        assert 'stage' in info
        assert 'stage_name' in info
        assert 'steps_in_stage' in info
        assert 'avg_performance' in info
        assert 'performance_threshold' in info

    def test_is_complete(self):
        """Test completion detection."""
        cm = CurriculumManager()
        assert cm.is_complete() == False

        # Manually set to past phase 4
        cm.state.phase = 5
        assert cm.is_complete() == True


class TestParallelCurriculumEnvs:
    """Tests for parallel curriculum environments."""

    def test_creates_correct_env_type(self):
        """Test creates single category envs for phase 1."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)

        # Should have 4 SingleCategoryEnv instances
        assert len(envs.envs) == 4
        assert all(isinstance(e, SingleCategoryEnv) for e in envs.envs)

    def test_reset_returns_stacked_obs(self):
        """Test reset returns properly stacked observations."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)

        obs = envs.reset()
        assert obs.shape == (4, 58)

    def test_get_masks_returns_stacked(self):
        """Test masks are properly stacked."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)
        envs.reset()

        keep_masks, score_masks = envs.get_masks()

        assert keep_masks.shape == (4, 32)
        assert score_masks.shape == (4, 13)

    def test_step_processes_all_envs(self):
        """Test step processes all environments."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)
        envs.reset()

        # All reroll actions
        actions = np.zeros(4, dtype=np.int64)
        obs, rewards, dones, infos = envs.step(actions)

        assert obs.shape == (4, 58)
        assert rewards.shape == (4,)
        assert dones.shape == (4,)
        assert len(infos) == 4

    def test_update_curriculum_stage(self):
        """Test environments recreate on stage change."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)

        # Get initial category
        initial_cat = envs.envs[0].focus_category

        # Advance curriculum
        cm.advance()
        envs.update_curriculum_stage()

        # Category should have changed
        new_cat = envs.envs[0].focus_category
        assert new_cat != initial_cat

    def test_records_episode_scores(self):
        """Test completed episodes update curriculum."""
        cm = CurriculumManager()
        envs = ParallelCurriculumEnvs(4, cm, seed=42)
        envs.reset()

        # Force score action (action 32+ is score)
        # For single category, only one score action is valid
        focus_cat = cm.get_current_env_config()['category']
        score_action = 32 + focus_cat.value

        actions = np.full(4, score_action, dtype=np.int64)
        envs.step(actions)

        # Should have recorded 4 episodes
        assert len(cm.state.recent_scores) == 4


class TestPhase2Groups:
    """Tests specific to Phase 2 category groups."""

    def test_upper_section_group(self):
        """Test upper section group has all upper categories."""
        upper_group = PHASE2_GROUPS[0]
        assert len(upper_group) == 6
        for cat in upper_group:
            assert cat.value < 6

    def test_lower_section_group(self):
        """Test lower section group has all lower categories."""
        lower_group = PHASE2_GROUPS[1]
        assert len(lower_group) == 7
        for cat in lower_group:
            assert cat.value >= 6


class TestIntegration:
    """Integration tests for full curriculum flow."""

    def test_phase1_to_phase2_transition(self):
        """Test transition from phase 1 to phase 2."""
        cm = CurriculumManager(require_performance=False)

        # Skip to end of phase 1
        for _ in range(len(PHASE1_CATEGORIES)):
            cm.state.steps_in_stage = 100_000_000
            cm.advance()

        assert cm.state.phase == 2
        config = cm.get_current_env_config()
        assert config['type'] == 'category_group'

    def test_full_curriculum_progression(self):
        """Test can progress through entire curriculum."""
        cm = CurriculumManager(require_performance=False)

        stages_visited = []
        while not cm.is_complete():
            stages_visited.append((cm.state.phase, cm.state.stage))
            cm.state.steps_in_stage = 100_000_000
            cm.advance()

        # Should have visited all stages
        phase1_stages = len(PHASE1_CATEGORIES)
        phase2_stages = 1
        phase3_stages = 1
        phase4_stages = 1

        expected_total = phase1_stages + phase2_stages + phase3_stages + phase4_stages
        assert len(stages_visited) == expected_total
