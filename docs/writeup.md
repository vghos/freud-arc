# ARC-AGI-3: what moved our score, and what did not

**Final rank: 46th of 4,923 teams (top 0.93%), private score 38.77, Kaggle Silver medal.** Public rank on the first half of the games: 38th (38.15). Official results: <https://arcprize.org/blog/arc-prize-2026-results-analysis>. Code and lab notebook: <https://github.com/vghos/freud-arc>.

![Score progression and final result](figures/final_result.png) The full record is in [RESEARCH.md](RESEARCH.md); this page is the short version.

## The problem

ARC-AGI-3 drops an agent into grid games it has never seen, with no rules and no stated goal. The agent has to explore, work out what it is supposed to do, and then do it in few actions, because each level is scored against a human's action count. On Kaggle everything runs offline on one GPU (RTX PRO 6000, 96 GB) for nine hours, over 110 hidden games. Half of them count for the public leaderboard, the other half only for the final ranking.

## The system

![System architecture in three layers](figures/architecture.png)

| Layer | Component | Why |
|---|---|---|
| Model | Qwen3.8-Flash-Next, experts 512 to 416, 4-bit | frees memory for the KV cache |
| Serving | SGLang, radix prefix cache, NVFP4 KV, MTP speculative decoding | throughput |
| Agent | Duck harness + Franzen patch, world model as Python | public base, +10 points over our own harness |

Three layers.

1. **Model.** An open-weight mixture-of-experts LLM (Qwen3.8-Flash-Next) with its experts pruned from 512 to 416 and weights in 4 bits, so that it leaves room for the KV cache.
2. **Serving.** SGLang with a radix prefix cache, an NVFP4 KV cache and speculative decoding.
3. **Agent.** The public Duck harness from Tufa Labs with Franzen's patch. The model writes its own world model as Python code and acts through a single `action([...])` call. We added a level-cleared memory and a context flush at 72k tokens.

We started from our own harness, which peaked at 14.47. The public base gave 24.62 straight away, so we dropped ours and put the three weeks into making the public one run faster and waste less.

## What the score followed

Throughput. We wrote the score as tokens per game, times levels per token, times value per level. Raising tokens per game by 1.47x raised the score by 1.40x. The other two factors barely moved.

| Submission | Change | Public score |
|---|---|---|
| Public base | Franzen notebook, unchanged | 24.62 |
| F8 | pruned experts, NVFP4 KV, cache repaired | 33.77 |
| F9 | F8 plus BLANKFIX, 24 game slots | 31.01 |
| F10 | F9 with 25 slots | **38.15** |

A public score carries about 3 points of noise. We read these rows as a direction, not as a ranking of small effects.

![Saturated throughput and score](figures/throughput.png)

| Configuration | Saturated throughput (tokens/s) |
|---|---|
| F5 | 620 |
| 448 experts | 646 |
| 416 experts (F8) | 907 to 923 |
| F9 (24 slots, Colab bench) | 1,064 |

## The bugs that paid the most

Two prefix-cache defects were silently recomputing the context. In the first, a lock on Mamba layers made one request in three lose its whole cache. In the second, which we called BLANKFIX, the harness stripped blank lines from the reasoning it sent back, so 48.9% of continuations missed the cache. After the fix, fresh prefill per generated token fell from 2.20 to 1.32. The same line sits in the derivatives of the most-used public notebook.

![Prefix cache before and after](figures/prefix_cache.png)

## What failed

- **Thinking less** (ThinkingCap): -31%. The model needs its tokens.
- **Naive LoRA post-training on our own game traces**: -28%.
- **Dropping past reasoning from the context**: the score collapsed. The conversation is the agent's memory.
- **Six prompt rewrites**: no measurable effect.
- **A 25-game bench as a selector**: it carries ±10 to 12 levels of noise. It rules out disasters; it cannot rank a 5% effect.

![Negative results](figures/negative_results.png)

## Method

Every experiment, more than 140 of them, has its decision rule and a forecast written before the result. We benched in the saturated regime (many games in parallel), because a quiet bench hid the cache pressure that the real run had. External model reviews were treated as hypotheses and checked against code and logs, never as results. Claude Opus coordinated and verified, and Claude Sonnet read the code and built the benches.

## The private half

| | Score | Rank |
|---|---|---|
| Public leaderboard | 38.15 | 38th of 5,048 |
| Private leaderboard | **38.77** | **46th of 4,923, Silver** |

The rank moved from 38th (38.15) to 46th (38.77) when the unseen half of the games was scored: the score even went up slightly. That is a small move for a field of nearly 5,000 teams, and it is what we would expect from a system whose gains came from throughput and cache hygiene rather than from tuning to the 25 public games. It is not proof of generalization on its own; one final score per team is one draw.

After the close, the top teams reported throughputs of 1,700 to 3,400 tokens/s, against about 1,060 for us, and a plateau after five or six hours once only the hardest games remain. That is where we would start next time.

Code, logs and the lab notebook: <https://github.com/vghos/freud-arc>.
