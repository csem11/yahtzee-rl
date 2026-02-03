# Yahtzee RL

Teaching a neural network to play Yahtzee through reinforcement learning.

## The Challenge

Yahtzee is a deceptively complex game. With 13 scoring categories, 3 rolls per turn, and 252 possible dice combinations, the decision space is massive. A player must constantly balance:

- **Short-term vs long-term**: Do I take a mediocre score now or risk rerolling for something better?
- **Category prioritization**: Should I aim for the upper section bonus (63+ points) or go for high-value combinations like Yahtzee?
- **Risk assessment**: Is it worth sacrificing a guaranteed 15 points in Fives to chase a Large Straight?

Expert human players average around 250 points. Random play scores roughly 100. The goal: train an AI agent that learns these strategic tradeoffs from scratch.

## The Approach

### Curriculum Learning

Rather than throwing the agent into full games immediately (which leads to slow, unfocused learning), I use a **4-phase curriculum**:

1. **Single Categories** - Master one category at a time. Learn that keeping 6s helps score Sixes. Learn the dice patterns for Full House.

2. **Upper Section** - Play with just the upper 6 categories. Learn to balance "take what you have" vs "push for the bonus."

3. **Lower Section** - The trickier combinations: straights, full houses, Yahtzees. Learn when to cut losses.

4. **Full Game** - Put it all together. 13 turns, all categories, real scoring.

### Why This Works

The key insight: Yahtzee skills are hierarchical. You can't learn good full-game strategy if you don't know how to optimize individual categories. Curriculum learning lets the agent build up competence layer by layer.

Each phase has a **performance threshold** - the agent must demonstrate basic competence before moving on. This prevents "passing" a phase without actually learning anything.

### The Neural Network

The agent uses a neural network with separate "encoders" for:
- **Dice state**: What's currently showing on the 5 dice
- **Scorecard state**: Which categories are still available, progress toward bonuses

These feed into a policy that outputs 45 possible actions:
- 32 "keep" actions (which dice to hold before rerolling)
- 13 "score" actions (which category to record)

Training uses **PPO (Proximal Policy Optimization)**, a stable RL algorithm that prevents the policy from changing too drastically between updates.

## Results

*Training in progress* - The agent is currently working through Phase 1, learning individual category patterns.

## Running It Yourself

### Setup

```bash
pip install -e .
```

### Train

```bash
# Recommended: curriculum learning
python -m yahtzee_rl.train_curriculum

# Resume from checkpoint
python -m yahtzee_rl.train_curriculum --resume checkpoints_curriculum/checkpoint_1000.pt
```

### Monitor Progress

```bash
tensorboard --logdir runs
```

Key metrics to watch:
- `1_perf/score` - Current average score
- `1_perf/pct_of_threshold` - Progress toward advancing to next curriculum phase
- `2_curriculum/stage` - Which phase/stage (e.g., 1.03 = Phase 1, Stage 3)

## Project Structure

```
yahtzee_rl/
├── yahtzee_game/      # Core game logic (dice, scoring rules)
├── env.py             # RL environment wrapper
├── model.py           # Neural network architecture
├── curriculum.py      # Curriculum phases and progression
├── train_curriculum.py # Training loop with curriculum
└── train.py           # Standard (non-curriculum) training
```

## What I Learned

- **Threshold tuning is critical**: Initial thresholds were set too high (based on expert play), causing training to stall. Simulating baseline strategies helped set achievable targets.

- **Exploration needs care**: The agent would often learn to score immediately rather than reroll. Added epsilon-greedy exploration to force trying different keep patterns.

- **Curriculum transitions matter**: Performance would spike/crash when moving between phases. Smooth decay of exploration parameters (based on total progress, not per-phase) helped stabilize this.

## Technologies

- Python, PyTorch
- PPO (Proximal Policy Optimization)
- TensorBoard for visualization
- Curriculum learning for structured skill acquisition
