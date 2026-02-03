
import numpy as np


#### Scorecard Upper Section
def score_ones(dice):
    return int(np.sum(dice == 1))

def score_twos(dice):
    return int(np.sum(dice == 2)) * 2

def score_threes(dice):
    return int(np.sum(dice == 3)) * 3

def score_fours(dice):
    return int(np.sum(dice == 4)) * 4

def score_fives(dice):
    return int(np.sum(dice == 5)) * 5

def score_sixes(dice):
    return int(np.sum(dice == 6)) * 6


#### Scorecard Lower Section
def score_three_of_a_kind(dice):
    counts = np.bincount(dice, minlength=7)[1:]
    
    return int(np.sum(dice)) if np.any(counts >= 3) else 0

def score_four_of_a_kind(dice):
    counts = np.bincount(dice, minlength=7)[1:]
    
    return int(np.sum(dice)) if np.any(counts >= 4) else 0

def score_full_house(dice):
    counts = np.bincount(dice, minlength=7)[1:]
    has_three = np.any(counts == 3)
    has_two = np.any(counts == 2)

    return 25 if (has_three and has_two) else 0

def score_small_straight(dice):
    sorted_dice = tuple(sorted(set(dice)))
    # Small straight is 4 consecutive numbers
    valid_straights = [(1,2,3,4), (2,3,4,5), (3,4,5,6)]
    for straight in valid_straights:
        if all(d in sorted_dice for d in straight):
            return 30
    return 0

def score_large_straight(dice):
    sorted_dice = tuple(sorted(dice))
    return 40 if sorted_dice in [(1,2,3,4,5), (2,3,4,5,6)] else 0

def score_yahtzee(dice):
    return 50 if len(set(dice)) == 1 else 0

def score_chance(dice):
    return int(np.sum(dice))