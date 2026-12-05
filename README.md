# FREUD-ARC

**An agentic system for ARC-AGI-3, the interactive reasoning benchmark of the ARC Prize 2026.**
**Final rank: 46th of 4,923 teams (top 0.93%), private score 38.77, Kaggle Silver medal.** Official results: [ARC Prize 2026 results analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis).

![From 14.47 to 38.77](docs/figures/final_result.png)

Short technical write-up: [`docs/writeup.md`](docs/writeup.md). It was 38th of 5,048 on the public leaderboard (score 38.15), so the rank moved by only 8 places when the 50% of unseen games were scored.

ARC-AGI-3 measures what the ARC Prize Foundation calls the learning efficiency of humans. An agent is dropped into grid games it has never seen, with no rules and no stated goal. It must explore, infer the objective, build a world model and act efficiently. Each cleared level is scored against human performance.

This repository holds the complete research record. It covers the system, every experiment with its decision rule written before the result, the negative results, and the method.

<p align="center">
  <img src="docs/figures/public_games.png" width="420" alt="The 25 public ARC-AGI-3 games, rendered with the official palette">
  <img src="docs/figures/architecture.png" width="420" alt="System architecture in three layers">
</p>

▶ Real games played by our agent, eight public games: [`media/freud_arc_games_en.mp4`](media/freud_arc_games_en.mp4) (64 s) · [version française](media/freud_arc_games_fr.mp4)

<p align="center">
  <img src="media/poster_en.png" width="236" alt="FREUD-ARC poster: ARC-AGI-3, 38.15, 39th of 5,070, top 1%">
  <img src="media/carousel_en.png" width="560" alt="The research in 15 slides: problem, constraints, architecture, throughput, cache, progression, negative results, method, lessons">
</p>
<p align="center"><sub>The research in 15 slides (<a href="media/carousel_en.png">full size</a> · <a href="media/carousel_fr.png">français</a>) · poster (<a href="media/poster_en.png">EN</a> · <a href="media/poster_fr.png">FR</a>)</sub></p>

---

## Result

| | |
|---|---|
| Competition | ARC Prize 2026, ARC-AGI-3 track, on Kaggle |
| Constraints | 1 GPU (RTX PRO 6000 Blackwell, 96 GB), 9 hours, offline, 110 hidden games |
| Best public score | **38.15** (submission F10, Nov 2, 2026) |
| Public rank | 38th of 5,048 (Nov 2, 2026) |
| Final rank (private leaderboard) | **46th of 4,923** (top 0.93%), score **38.77**, **Silver medal** |
| Duration | three weeks, Oct 11 to Nov 2, 2026 |

## System

| Layer | Component |
|---|---|
| Agent | Duck harness (Tufa Labs) with Franzen's patch: the model writes its world model as Python and acts through `action([...])`; D′ game priority, cleared-level memory, context flush at 72k, **BLANKFIX** |
| Serving | SGLang 0.5.19: 25 concurrent slots for 27 games, radix prefix cache, NVFP4 KV cache, MTP speculative decoding (3 steps, ≈ 2.7 accepted tokens per step) |
| Model | Qwen3.8-Flash-Next: MoE with 512 experts pruned to 416 (REAP), 10 active; hybrid attention; W4A16 weights (Intel AutoRound); ≈ 150B parameters |

Sampling settings: temperature 0.3, xhigh reasoning effort, 12,288 tokens per reply at most. At startup the engine loads 185 GB from disk.

## Key findings

**Throughput was the lever.** We wrote the score as `tokens per game × levels per token × value per level`. Multiplying tokens per game by 1.47 multiplied the score by 1.40. The measured elasticity of the score to throughput ranges from 0.7 to 0.87. After the close, the top teams reported from 1,700 to 3,400 tokens/s, against our 1,064, with all 110 games played at once for the fastest. They also report a plateau once only the hardest games remain ([section 9b](docs/RESEARCH.md#9b-after-the-close-what-the-top-teams-reported)).

**Two prefix-cache bugs recomputed everything.**
- *Mamba lock skip*: one request in three lost its entire cache. Removing the option raised the bench from 39 to 48.1.
- *BLANKFIX*: one line in the harness stripped blank lines from the reasoning sent back to the model, so 48.9% of continuations missed the cache. After the fix, fresh prefill per generated token fell from 2.20 to 1.32. The defect sits in every derivative of the most-used public notebook.

**Negative results, all measured.**
- Six prompt rewrites had no measurable effect.
- Thinking less (ThinkingCap) cost 31%.
- Naive LoRA post-training on our own games cost 28%.
- Removing past reasoning from the context collapsed the score.

<p align="center">
  <img src="docs/figures/throughput.png" width="420" alt="Score against saturated throughput">
  <img src="docs/figures/progression.png" width="420" alt="Public score of each submission">
</p>

## Method

- **Decide before measuring.** More than 140 experiments are logged, each with its decision rule and forecast written before the result.
- **Measure in the real regime.** Benches run under saturation and concurrency, and compare levels at equal token budgets.
- **Experimental design.** Factorial benches with antithetic assignment and a reference baseline hazard.
- **Independent review.** 23 review dossiers were sent to six external models. Their proposals were treated as hypotheses and checked against code and logs.
- **Agent team.** Claude Opus coordinated and verified; Claude Sonnet read the code in depth and built the benches.

The full account, with every hypothesis, test and decision, is in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## Repository map

| Path | Contents |
|---|---|
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | The research record: problem, architecture, hypotheses, measurements, breakthroughs, lessons |
| [`lab-notebook/EXPERIMENT_LOG.md`](lab-notebook/EXPERIMENT_LOG.md) | The original lab notebook: every experiment, rule and decision (in French) |
| [`code/analysis/`](code/analysis/) | Measurement scripts: saturated regime, cache behavior, equal-token comparisons, bench health |
| [`code/kaggle/`](code/kaggle/) | Notebook generators, patches, benches (Kaggle and Colab), expert pruning, NVFP4 KV, LoRA, submission tooling |
| [`code/harness/`](code/harness/) | Our earlier in-house harness (before the pivot to the public base) |
| [`results/`](results/) | Per-game results of F10 on the public games, and the public score of every submission |
| [`media/`](media/) | Videos of real games played by the agent, poster and the 15-slide overview (English and French) |

Code identifiers and comments are in French, as written during the competition.

## Third-party components

The competition notebooks combine our code with third-party components that are not redistributed here, in particular the Duck harness from Tufa Labs and Franzen's public notebook. See [`THIRD_PARTY.md`](THIRD_PARTY.md) for the full list and for how our generators apply their patches.

## About

FREUD-ARC is the agents branch of FREUD, an independent research effort led by Cakpo Vital ([Kaggle](https://www.kaggle.com/cakpovital), Bordeaux University). Related projects: AURA (FPGA acceleration of real-time reinforcement learning control) and Centor (runtime application self-protection). Open to collaboration: [freudquant.com](https://www.freudquant.com), team@freudquant.com.

Next: the NeurIPS 2026 Smart Buildings competition, on HVAC control that transfers to unseen buildings.

## License

Our code and documents are released under the [MIT License](LICENSE). Third-party components keep their own terms (see [`THIRD_PARTY.md`](THIRD_PARTY.md)).
