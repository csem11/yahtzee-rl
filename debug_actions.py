"""Debug script to check what actions are being chosen during a game."""

import sys
import pickle
import torch
import numpy as np
from yahtzee_rl.env import YahtzeeEnv, KeepAction, ScoreAction
from yahtzee_rl.yahtzee_game import Category
from yahtzee_rl.model import YahtzeeNet
from yahtzee_rl.train import PPOConfig

# Make PPOConfig available for unpickling
sys.modules['__main__'].PPOConfig = PPOConfig


def play_game_with_debug(model, seed=42):
    """Play a game and print detailed action information."""
    env = YahtzeeEnv(seed=seed)
    obs = env.reset()
    done = False

    keep_count = 0
    score_count = 0
    step_num = 0

    print("=" * 80)
    print(f"Starting game with seed {seed}")
    print("=" * 80)

    while not done:
        keep_mask, score_mask = env.get_action_masks()

        obs_t = torch.from_numpy(obs)
        keep_mask_t = torch.from_numpy(keep_mask)
        score_mask_t = torch.from_numpy(score_mask)

        # Get raw logits/probs for debugging
        with torch.no_grad():
            probs, value = model(obs_t, keep_mask_t, score_mask_t)

        # Check probabilities for keep vs score
        keep_probs = probs[:32].sum().item()
        score_probs = probs[32:].sum().item()

        action, _, _ = model.get_action_and_value(
            obs_t, keep_mask_t, score_mask_t
        )

        # Current dice
        dice = env.game.dice
        rolls_left = env.game.rolls_left

        print(f"\nStep {step_num}: Dice={dice}, Rolls left={rolls_left}")
        print(f"  Keep prob sum: {keep_probs:.4f}, Score prob sum: {score_probs:.4f}")
        print(f"  Can roll: {env.game.can_roll()}, Keep mask any true: {keep_mask.any()}")

        # Convert action index to action object
        if action < 32:
            action_obj = KeepAction.from_index(action)
            keep_count += 1
            print(f"  ACTION: KEEP mask={action_obj.mask} (action idx {action})")
            # Show which dice we're keeping
            kept_dice = [d for d, k in zip(dice, action_obj.mask) if k]
            rerolled = [d for d, k in zip(dice, action_obj.mask) if not k]
            print(f"    Keeping: {kept_dice}, Re-rolling: {rerolled}")
        else:
            cat = Category(action - 32)
            action_obj = ScoreAction(category=cat)
            score_count += 1
            print(f"  ACTION: SCORE category={cat.name} (action idx {action})")

        obs, reward, done, info = env.step(action_obj)

        if info.get('action_type') == 'score':
            print(f"    Points scored: {info['points']}")

        step_num += 1

    print("\n" + "=" * 80)
    print(f"Game Over! Final score: {info['final_score']}")
    print(f"Total keep actions: {keep_count}")
    print(f"Total score actions: {score_count}")
    print(f"Keep ratio: {keep_count / (keep_count + score_count) * 100:.1f}%")
    print("=" * 80)

    return keep_count, score_count, info['final_score']


def main():
    # Try with random model (untrained)
    print("\n" + "=" * 80)
    print("TESTING WITH RANDOM (UNTRAINED) MODEL")
    print("=" * 80)

    torch.manual_seed(0)
    random_model = YahtzeeNet()

    total_keeps = 0
    total_scores = 0
    for seed in range(3):
        k, s, _ = play_game_with_debug(random_model, seed=seed)
        total_keeps += k
        total_scores += s

    print(f"\nRandom model summary: {total_keeps} keeps, {total_scores} scores")
    print(f"Keep ratio: {total_keeps / (total_keeps + total_scores) * 100:.1f}%")

    # Try to load a trained model if one exists
    import os
    from yahtzee_rl.train import PPOConfig  # Needed for checkpoint loading
    model_paths = [
        "checkpoints/checkpoint_53000.pt",  # Most recent large checkpoint
        "checkpoints/final.pt",
    ]

    for path in model_paths:
        if os.path.exists(path):
            print(f"\n" + "=" * 80)
            print(f"TESTING WITH TRAINED MODEL: {path}")
            print("=" * 80)

            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            # Match model architecture to checkpoint
            trained_model = YahtzeeNet(hidden_dim=512, num_res_blocks=3)
            trained_model.load_state_dict(checkpoint['model_state_dict'])
            trained_model.eval()

            total_keeps = 0
            total_scores = 0
            for seed in range(3):
                k, s, _ = play_game_with_debug(trained_model, seed=seed)
                total_keeps += k
                total_scores += s

            print(f"\nTrained model summary: {total_keeps} keeps, {total_scores} scores")
            print(f"Keep ratio: {total_keeps / (total_keeps + total_scores) * 100:.1f}%")
            break


if __name__ == "__main__":
    main()
