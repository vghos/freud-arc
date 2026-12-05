# 46th of 4,923 on ARC-AGI-3: we beat the benchmark's hardest problem with plumbing, not prompts

**Silver medal. Private score 38.77. Public score 38.15 (38th).** Official results: <https://arcprize.org/blog/arc-prize-2026-results-analysis> · Code, lab notebook, media: <https://github.com/vghos/freud-arc>

![From 14.47 to 38.77](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/final_result.png)

## What ARC-AGI-3 is

ARC-AGI-3 is the interactive version of the ARC Prize benchmark, built to measure how efficiently an AI learns compared with a human. An agent is dropped into a small grid game it has never seen. Nobody tells it the rules. Nobody tells it what winning looks like. It has to press buttons, watch what changes, and work it out.

The agent is then scored on how few actions it needs to clear each level, compared with human players. Wasted moves cost points.

## The problems we set out to solve

- **Exploring with no instructions.** The agent starts blind, and every action it spends learning counts against it.
- **Finding the goal.** The objective of each game is never stated and has to be inferred from the screen.
- **Building a world model.** The agent has to predict what its actions will do, and fix that model when it is wrong.
- **Acting efficiently.** A level cleared in 300 moves is worth far less than one cleared in 30.
- **Doing all of it on a fixed budget.** One GPU, nine hours, no internet, 110 hidden games.
- **Knowing what actually helped.** A single score moves by about 3 points from run to run, so most "improvements" are noise.

## The competition in brief

ARC Prize 2026 is run on Kaggle with an $850,000 prize pool and 4,923 teams. The 110 games are hidden. Half of them score the public leaderboard during the competition; the other half decide the final ranking and stay unseen until the end. 25 of the games are public and can be studied.

![The 25 public ARC-AGI-3 games](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/public_games.png)

## Our system

![System architecture in three layers](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/architecture.png)

| Layer | Component | Why |
|---|---|---|
| Model | Qwen3.8-Flash-Next, a mixture-of-experts LLM, experts pruned 512 to 416, 4-bit weights | frees GPU memory for the KV cache |
| Serving | SGLang with radix prefix cache, NVFP4 KV cache, MTP speculative decoding | tokens per second |
| Agent | Duck harness (Tufa Labs) with Franzen's patch: the model writes its world model as Python and acts through `action([...])` | public base, +10 points over our own harness |

Our own harness peaked at 14.47. The public base gave 24.62 on the first try, so we dropped ours and spent three weeks making the public one run faster and waste less.

## What the score followed: throughput

We wrote the score as tokens per game, times levels per token, times value per level. Raising tokens per game by 1.47x raised the score by 1.40x. The other two factors barely moved.

![Saturated throughput and score](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/throughput.png)

| Submission | Change | Public score |
|---|---|---|
| Public base | Franzen notebook, unchanged | 24.62 |
| F8 | pruned experts, NVFP4 KV, cache repaired | 33.77 |
| F9 | F8 + BLANKFIX, 24 game slots | 31.01 |
| F10 | F9 with 25 slots | **38.15** |

| Configuration | Saturated throughput (tokens/s) |
|---|---|
| F5 | 620 |
| 448 experts | 646 |
| 416 experts (F8) | 907 to 923 |
| F9 (24 slots, Colab bench) | 1,064 |

## The two bugs that paid more than every prompt idea

Two prefix-cache defects were silently recomputing the context. A lock on the Mamba layers made one request in three lose its whole cache. And BLANKFIX, a one-line harness bug, stripped blank lines from the reasoning sent back to the model, so 48.9% of continuations missed the cache. Fresh prefill per generated token fell from 2.20 to 1.32 once it was fixed. The same line sits in the derivatives of the most-used public notebook.

![Prefix cache before and after](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/prefix_cache.png)

## What failed

- **Thinking less** (ThinkingCap): -31%. The model needs its tokens.
- **Naive LoRA post-training on our own game traces**: -28%.
- **Dropping past reasoning from the context**: the score collapsed. The conversation is the agent's memory.
- **Six prompt rewrites**: no measurable effect.
- **A 25-game bench as a selector**: it carries ±10 to 12 levels of noise. It rules out disasters; it cannot rank a 5% effect.

![Negative results](https://raw.githubusercontent.com/vghos/freud-arc/main/docs/figures/negative_results.png)

## Method

More than 140 experiments, each with its decision rule and forecast written before the result. We benched in the saturated regime, because a quiet bench hid the cache pressure of the real run. External model reviews were treated as hypotheses and checked against code and logs. Claude Opus coordinated and verified; Claude Sonnet read the code and built the benches.

## Public to private

| | Score | Rank |
|---|---|---|
| Public leaderboard | 38.15 | 38th of 5,048 |
| Private leaderboard | **38.77** | **46th of 4,923, Silver** |

The score went up slightly on the unseen half, and the rank moved by 8 places. That is what we would expect from gains that come from throughput and cache hygiene, not from tuning to the public games. One final score per team is one draw, so we do not claim more than that.

After the close, the top teams reported 1,700 to 3,400 tokens/s against our 1,060, and a plateau after five or six hours once only the hardest games remain. That is where we would start next time.

Everything is open: <https://github.com/vghos/freud-arc>
