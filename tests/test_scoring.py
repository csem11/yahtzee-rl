"""Tests for scoring functions."""

import numpy as np
import pytest

from yahtzee_rl.yahtzee_game import scoring


class TestUpperSection:
    """Tests for upper section scoring (ones through sixes)."""
    
    def test_score_ones(self):
        """Test scoring ones."""
        assert scoring.score_ones(np.array([1, 1, 1, 2, 3])) == 3
        assert scoring.score_ones(np.array([1, 2, 3, 4, 5])) == 1
        assert scoring.score_ones(np.array([2, 3, 4, 5, 6])) == 0
        assert scoring.score_ones(np.array([1, 1, 1, 1, 1])) == 5
    
    def test_score_twos(self):
        """Test scoring twos."""
        assert scoring.score_twos(np.array([2, 2, 2, 3, 4])) == 6
        assert scoring.score_twos(np.array([1, 2, 3, 4, 5])) == 2
        assert scoring.score_twos(np.array([1, 3, 4, 5, 6])) == 0
        assert scoring.score_twos(np.array([2, 2, 2, 2, 2])) == 10
    
    def test_score_threes(self):
        """Test scoring threes."""
        assert scoring.score_threes(np.array([3, 3, 3, 4, 5])) == 9
        assert scoring.score_threes(np.array([1, 2, 3, 4, 5])) == 3
        assert scoring.score_threes(np.array([1, 2, 4, 5, 6])) == 0
        assert scoring.score_threes(np.array([3, 3, 3, 3, 3])) == 15
    
    def test_score_fours(self):
        """Test scoring fours."""
        assert scoring.score_fours(np.array([4, 4, 4, 5, 6])) == 12
        assert scoring.score_fours(np.array([1, 2, 3, 4, 5])) == 4
        assert scoring.score_fours(np.array([1, 2, 3, 5, 6])) == 0
        assert scoring.score_fours(np.array([4, 4, 4, 4, 4])) == 20
    
    def test_score_fives(self):
        """Test scoring fives."""
        assert scoring.score_fives(np.array([5, 5, 5, 6, 1])) == 15
        assert scoring.score_fives(np.array([1, 2, 3, 4, 5])) == 5
        assert scoring.score_fives(np.array([1, 2, 3, 4, 6])) == 0
        assert scoring.score_fives(np.array([5, 5, 5, 5, 5])) == 25
    
    def test_score_sixes(self):
        """Test scoring sixes."""
        assert scoring.score_sixes(np.array([6, 6, 6, 1, 2])) == 18
        assert scoring.score_sixes(np.array([1, 2, 3, 4, 6])) == 6
        assert scoring.score_sixes(np.array([1, 2, 3, 4, 5])) == 0
        assert scoring.score_sixes(np.array([6, 6, 6, 6, 6])) == 30


class TestThreeOfAKind:
    """Tests for three of a kind scoring."""
    
    def test_score_three_of_a_kind_valid(self):
        """Test three of a kind with valid combinations."""
        assert scoring.score_three_of_a_kind(np.array([3, 3, 3, 1, 2])) == 12
        assert scoring.score_three_of_a_kind(np.array([5, 5, 5, 2, 4])) == 21
        assert scoring.score_three_of_a_kind(np.array([1, 1, 1, 1, 2])) == 6  # Four of a kind also counts
        assert scoring.score_three_of_a_kind(np.array([6, 6, 6, 6, 6])) == 30  # Yahtzee also counts
    
    def test_score_three_of_a_kind_invalid(self):
        """Test three of a kind with invalid combinations."""
        assert scoring.score_three_of_a_kind(np.array([1, 2, 3, 4, 5])) == 0
        assert scoring.score_three_of_a_kind(np.array([1, 1, 2, 2, 3])) == 0
        assert scoring.score_three_of_a_kind(np.array([1, 2, 3, 4, 6])) == 0


class TestFourOfAKind:
    """Tests for four of a kind scoring."""
    
    def test_score_four_of_a_kind_valid(self):
        """Test four of a kind with valid combinations."""
        assert scoring.score_four_of_a_kind(np.array([4, 4, 4, 4, 2])) == 18
        assert scoring.score_four_of_a_kind(np.array([2, 2, 2, 2, 5])) == 13
        assert scoring.score_four_of_a_kind(np.array([6, 6, 6, 6, 6])) == 30  # Yahtzee also counts
    
    def test_score_four_of_a_kind_invalid(self):
        """Test four of a kind with invalid combinations."""
        assert scoring.score_four_of_a_kind(np.array([1, 2, 3, 4, 5])) == 0
        assert scoring.score_four_of_a_kind(np.array([3, 3, 3, 1, 2])) == 0
        assert scoring.score_four_of_a_kind(np.array([1, 1, 2, 2, 3])) == 0


class TestFullHouse:
    """Tests for full house scoring."""
    
    def test_score_full_house_valid(self):
        """Test full house with valid combinations."""
        assert scoring.score_full_house(np.array([3, 3, 3, 2, 2])) == 25
        assert scoring.score_full_house(np.array([5, 5, 1, 1, 1])) == 25
        assert scoring.score_full_house(np.array([6, 6, 6, 4, 4])) == 25
    
    def test_score_full_house_invalid(self):
        """Test full house with invalid combinations."""
        assert scoring.score_full_house(np.array([1, 2, 3, 4, 5])) == 0
        assert scoring.score_full_house(np.array([3, 3, 3, 1, 2])) == 0
        assert scoring.score_full_house(np.array([1, 1, 2, 2, 3])) == 0
        assert scoring.score_full_house(np.array([5, 5, 5, 5, 2])) == 0
        assert scoring.score_full_house(np.array([1, 1, 1, 1, 1])) == 0


class TestSmallStraight:
    """Tests for small straight scoring."""
    
    def test_score_small_straight_valid(self):
        """Test small straight with valid combinations."""
        assert scoring.score_small_straight(np.array([1, 2, 3, 4, 6])) == 30
        assert scoring.score_small_straight(np.array([2, 3, 4, 5, 1])) == 30
        assert scoring.score_small_straight(np.array([3, 4, 5, 6, 2])) == 30
        assert scoring.score_small_straight(np.array([1, 2, 3, 4, 5])) == 30  # Also a large straight
    
    def test_score_small_straight_with_duplicates(self):
        """Test small straight with duplicate numbers."""
        assert scoring.score_small_straight(np.array([1, 1, 2, 3, 4])) == 30
        assert scoring.score_small_straight(np.array([2, 3, 3, 4, 5])) == 30
        assert scoring.score_small_straight(np.array([3, 4, 5, 5, 6])) == 30
    
    def test_score_small_straight_invalid(self):
        """Test small straight with invalid combinations."""
        assert scoring.score_small_straight(np.array([1, 2, 3, 5, 6])) == 0
        assert scoring.score_small_straight(np.array([1, 2, 4, 5, 6])) == 0
        assert scoring.score_small_straight(np.array([1, 1, 1, 2, 3])) == 0
        assert scoring.score_small_straight(np.array([2, 4, 5, 6, 6])) == 0


class TestLargeStraight:
    """Tests for large straight scoring."""
    
    def test_score_large_straight_valid(self):
        """Test large straight with valid combinations."""
        assert scoring.score_large_straight(np.array([1, 2, 3, 4, 5])) == 40
        assert scoring.score_large_straight(np.array([2, 3, 4, 5, 6])) == 40
        assert scoring.score_large_straight(np.array([5, 4, 3, 2, 1])) == 40  # Unsorted
    
    def test_score_large_straight_invalid(self):
        """Test large straight with invalid combinations."""
        assert scoring.score_large_straight(np.array([1, 2, 3, 4, 6])) == 0
        assert scoring.score_large_straight(np.array([1, 2, 3, 5, 6])) == 0
        assert scoring.score_large_straight(np.array([1, 1, 2, 3, 4])) == 0
        assert scoring.score_large_straight(np.array([2, 3, 4, 5, 5])) == 0


class TestYahtzee:
    """Tests for yahtzee scoring."""
    
    def test_score_yahtzee_valid(self):
        """Test yahtzee with valid combinations."""
        assert scoring.score_yahtzee(np.array([1, 1, 1, 1, 1])) == 50
        assert scoring.score_yahtzee(np.array([5, 5, 5, 5, 5])) == 50
        assert scoring.score_yahtzee(np.array([6, 6, 6, 6, 6])) == 50
    
    def test_score_yahtzee_invalid(self):
        """Test yahtzee with invalid combinations."""
        assert scoring.score_yahtzee(np.array([1, 1, 1, 1, 2])) == 0
        assert scoring.score_yahtzee(np.array([1, 2, 3, 4, 5])) == 0
        assert scoring.score_yahtzee(np.array([3, 3, 3, 2, 2])) == 0
        assert scoring.score_yahtzee(np.array([4, 4, 4, 4, 2])) == 0


class TestChance:
    """Tests for chance scoring."""
    
    def test_score_chance(self):
        """Test chance scoring (sum of all dice)."""
        assert scoring.score_chance(np.array([1, 2, 3, 4, 5])) == 15
        assert scoring.score_chance(np.array([6, 6, 6, 6, 6])) == 30
        assert scoring.score_chance(np.array([1, 1, 1, 1, 1])) == 5
        assert scoring.score_chance(np.array([2, 3, 4, 5, 6])) == 20
        assert scoring.score_chance(np.array([3, 3, 3, 2, 2])) == 13
