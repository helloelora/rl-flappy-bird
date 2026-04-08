# Text Flappy Bird — Reinforcement Learning

<p align="center">
  <img src="agent_playing.gif" alt="Trained agent playing Text Flappy Bird" width="320"/>
</p>

Tabular reinforcement learning agents for the
[`TextFlappyBird-v0`](https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym)
environment. We compare a Monte Carlo control agent and a Sarsa(λ) agent
with accumulating eligibility traces, following section 12.7 of Sutton
and Barto.

**Author:** Elora Drouilhet — CentraleSupélec, MSc AI, 3MD3220 Reinforcement Learning, 2026.

## Contents

| File | Description |
|---|---|
| `FB_last.ipynb` | Main notebook: training, evaluation, plots, λ sweep, generalisation, GIF recording |
| `report.tex` / `Assignment_RL.pdf` | Springer LNCS report (3 pages of text + figures) |
| `overleaf_figures/` | All figures used in the report |
| `agent_playing.gif` | Recording of the trained MC agent |

## Method in one paragraph

Both agents are tabular. The Q-table is stored as a dense `numpy` array
of shape `(width+1, 2*height+1, n_actions)` indexed by
`(Δx, Δy+height, a)`, which lets the Sarsa(λ) trace update become a
single vectorised operation and gives a roughly 10× speed-up over a
`defaultdict` implementation. Common hyper-parameters: α=0.01, γ=1,
ε-greedy from 1.0 to 0.05 with multiplicative decay 0.99997, λ=0.8,
1.75 × 10⁵ training episodes.

## Results

### Training dynamics

Sarsa(λ) reaches roughly **twice** the asymptotic reward of MC for the
same number of episodes, with much lower variance. The eligibility
trace propagates the TD error through the recent trajectory at every
step, while MC has to wait for the end of the episode and update each
state with a single noisy return sample.

<p align="center">
  <img src="overleaf_figures/training_comparison.png" alt="Training comparison" width="600"/>
</p>

### State-value functions

Both agents recover the same shape: V grows with the horizontal
distance to the next pipe and is highest along Δy ≈ 0 (bird aligned
with the gap). The Sarsa(λ) value function is visibly smoother and
reaches higher absolute values, consistent with its higher training
reward.

<p align="center">
  <img src="overleaf_figures/mc_value.png" alt="MC value function" width="380"/>
  <img src="overleaf_figures/sarsa_value.png" alt="Sarsa value function" width="380"/>
</p>

### Learnt policy

The agent flaps when the bird is below the gap and idles when it is
above, with a thin transition band that follows the natural gravity
arc. Both algorithms converge to the same qualitative policy.

<p align="center">
  <img src="overleaf_figures/mc_policy.png" alt="MC policy" width="380"/>
  <img src="overleaf_figures/sarsa_policy.png" alt="Sarsa policy" width="380"/>
</p>

### Effect of λ

Sweep over λ ∈ {0.3, 0.6, 0.9} with α=0.01 over 50 000 episodes. The
three curves are close on this horizon. λ ∈ [0.6, 0.8] gave the best
trade-off between speed and stability, hence the choice λ=0.8 for the
main runs.

<p align="center">
  <img src="overleaf_figures/lambda_sweep.png" alt="Lambda sweep" width="500"/>
</p>

### Final performance

| Agent | Mean | Best | Worst |
|---|---:|---:|---:|
| Monte Carlo control | 14 266 | 29 995 | 765 |
| Sarsa(λ) | 10 000* | 10 000* | 10 000* |

*Sarsa(λ) hits the 10 000-step evaluation cap on every test episode.*

### Generalisation across configurations

The MC policy trained on `(h=15, w=20, gap=4)` is transferred without
re-training to two unseen configurations:

| Configuration | Mean | Best | Worst |
|---|---:|---:|---:|
| Original (h=15, gap=4) | 8 483 | 10 000 | 1 495 |
| Harder (gap=3) | 28 | 83 | 13 |
| Shorter (h=10, gap=4) | 743 | 3 816 | 55 |

Performance collapses on the new configurations: the tabular
representation has no notion of generalisation, so any unseen state
falls back to a random action.

## Reproducing

The notebook is designed to run end-to-end on a Colab CPU runtime. A
GPU is not useful: the bottleneck is Python overhead in the inner
loops, not matrix multiplications.

```bash
pip install git+https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym.git
```

Then open `FB_last.ipynb` and run all cells. The full training takes
roughly 20–40 minutes on a Colab CPU.

## References

1. Sutton, R. S., Barto, A. G. *Reinforcement Learning: An Introduction*. 2nd edn. MIT Press, 2018.
2. Christodoulidis, S. *Text Flappy Bird Gym*. https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym
