# FREUD-ARC — ARC Prize 2026, ARC-AGI-3: the full research record

This document records three weeks of work (October 11 → November 2, 2026) so that a human or an agent can pick it up: the problem, the hypotheses, the measurements, the gains, the failures, the method and the breakthroughs.

**Source of truth:** [`lab-notebook/EXPERIMENT_LOG.md`](../lab-notebook/EXPERIMENT_LOG.md) (original lab notebook, in French). Every experiment has an ID (E97, E142…) with its idea, origin, the decision rule written *before* the result, the result and the decision. This document summarizes it and points to the IDs. Numbers quoted here are measurements; anything assumed is stated as such.

---

## 1. The problem

- **ARC-AGI-3**: interactive grid games (up to 64×64) with successive levels, which the agent discovers without instructions. 110 hidden games in the competition.
- **Score of a game**: `min(Σ wᵢ·min((hᵢ/aᵢ)², 1.15), Σ wᵢ of cleared levels) / Σ wᵢ`, with wᵢ = i (deeper levels weigh more), hᵢ the human action count and aᵢ ours. The final score is the mean over games. Formula verified to 0.000 on 150 games.
- **The machine**: a 9-hour Kaggle notebook on an RTX PRO 6000 Blackwell (96 GB), no internet. About 40 minutes are lost before the notebook starts, then 8 to 27 minutes of model loading depending on the machine.
- **Rules that shape strategy**:
  - one submission per day, a single one pending;
  - a submission only counts if scored before the close; scoring takes ~11 h (24 h and more seen on ARC-AGI-2);
  - two final submissions to select;
  - public leaderboard on ~50% of the games, final ranking on the other ~50%.
- **The identity that guided the work**: `score ≈ (tokens per game) × (levels per token) × (value per level)`. The engine sets the first factor, agent behavior the second, game priority the third.

## 2. Timeline and results

| Date | Step | Result |
|---|---|---|
| Oct 11-13 | Bench, probes, agents without a reasoning model; harness v4, public engine | Working baseline |
| Oct 14 | First submission | **0.00** (startup defect), fixed |
| Oct 15-24 | In-house harness, external reviews no. 2 to 12 | Best in-house score: S4d **14.47**; notebook blocked (7 "system errors") |
| Oct 24-28 | Post-training: LoRA data, served LoRA (NLL −8.45%), world model D1 | Feasible, but no gain in games |
| Oct 28 | **Pivot** to Franzen's public notebook (Tufa Labs' Duck) | F2 **24.62** |
| Oct 29 | Naive training suspended (−28% for us, −10 points for another participant); F5 = D′ + text fixes | F5 **24.09** |
| Oct 29-30 | ThinkingCap (a model that reasons 30% less) | F6 **16.62** (−31%): abandoned |
| Oct 30 | Expert pruning (REAP); reading of the public "Book of Ideas" (145 experiments) | F7-F8 plan |
| Oct 31 | Cache bug found and fixed; saturated regime understood; K = 416 | **F8 33.77** (rank 2,006 → 136) |
| Nov 1 | Review dossier no. 22 (6 external models); **BLANKFIX**; factorial bench under concurrency on Colab | **F9** submitted (d72 + BLANKFIX + T 0.3 + 24 slots) |
| Nov 1, evening | Dossier no. 23; off-GPU model of the KV cache | **F10** = F9 + 25 slots + 108k window, auto-submitted when F9 scored |
| Nov 2 | F9 and F10 scored | F9 **31.01**; **F10 38.15**, our best: **39th of 5,070 on the public leaderboard** (top 1%). The final rank will come from the private half |

Public reference: Franzen's notebook, unchanged, scores **27.6 ± 3.1** over 5 runs.

## 3. Final architecture (F9, F10)

**Engine**
- Qwen3.8-Flash-Next, Intel W4A16 weights (AutoRound), MoE with 512 experts of which 10 are active, **pruned to 416 (REAP)**; hybrid attention (linear-attention state slots managed as "Mamba" states by SGLang).
- Albucino's MTP drafter, 3 steps, acceptance ~2.7-2.8 tokens per step.
- SGLang 0.5.19 (Pennyroyal 2.5.3 fork), **NVFP4** KV cache (Lesilva's patch), `extra_buffer` radix cache, **without** `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK`.
- F9: 24 slots, 26 active games, 124 Mamba states, memory fraction 0.97. F10: 25 slots, 27 games, 129 states, same fraction.
- Temperature 0.3 (0.7 before F9), top_p 0.95, top_k 20, reasoning effort xhigh, replies capped at 12,288 tokens.

**Harness**
- Tufa Labs' Duck with Franzen's patch: a `python` tool with `action([...])`, kept functions, animation, image diff, guards.
- D′ priority between games (formula found in simulation by other participants), cold start, cleared-level memory (lalalia9).
- Our additions: context flush at 72k (cap raised to 5/8 of the budget), **BLANKFIX**, `freud_facteurs` hooks (factor draws for benches, fixed settings for submissions), (108+12)·1024 window for F10.

**Files**: generators [`code/kaggle/franzen_f7/genere.py`](../code/kaggle/franzen_f7/), [`code/kaggle/franzen_banc/`](../code/kaggle/franzen_banc/); controls `code/kaggle/franzen_f7/controles.py`; submission `code/kaggle/submission/`. The generated notebooks are not published here because they embed third-party code (see [`THIRD_PARTY.md`](../THIRD_PARTY.md)).

## 4. The hypotheses, one by one

Each row: hypothesis → test → result → decision.

### 4.1 Engine and throughput

| Hypothesis | Test | Result | Decision |
|---|---|---|---|
| Fewer experts speed up compute (REAP) | NLL and throughput (E125-E126, `banc_reap`, `banc_saut`) | K = 416: NLL +0.87%; **the step time does not change** (448 and 416: `18.5 + 1.35 n` ms); it frees memory for the KV cache | Kept, for memory |
| Context is expensive in decoding | Fit on `serve.log` of 4 arms (Nov 1) | `step = 17.5 + 1.16·n + 3.0·KV(M)` ms; halving the context: −4 to −5% | A short window only helps through the slots it frees |
| More slots = more tokens | Colab bench under concurrency (E140), off-GPU KV model (E142) | 24 slots: 1,064 tok/s, KV p99 0.90; 25 slots + 108k window: KV p99 forecast 0.892, +2.1% | F10 at 25 slots |
| MTP depth 2 | Colab (E133) | −3% throughput | Rejected |
| Rejection sampling | Colab (E123) | +1.8%, below the +5% rule | Rejected |
| 8 experts per token instead of 10 | NLL (E123) | +4.2% NLL | Rejected |
| Online FP8, acceptance threshold 0.9 | Colab (E115) | NLL +2%, −19% per request; +2.3% | Rejected |
| T 0.3 | Colab (E133), factorial bench (E140) | Acceptance +4.5%; HR 1.07 [0.90; 1.28], no more truncated replies | Adopted in F9 |
| `SGLANG_ENABLE_DELAY_SAMPLE` | Code reading | Inert with speculative decoding (`tp_worker.py:637-640`) | Dead |

### 4.2 Prefix cache

| Hypothesis | Test | Result | Decision |
|---|---|---|---|
| Skipping the Mamba lock speeds things up | 2-hour bench (E129-E131) | **One request in three lost its whole cache** (`extra_buffer` + lock skip: evictable checkpoints) | Skip removed: baseline goes from 39 to 48.12 on the bench |
| Partial cache hits (48%) come from the KV cache | `cache_manques.py`, F5 vs F8 | No: 51% in F5 too; each miss costs a whole reply | Cause searched elsewhere |
| **BLANKFIX** (breakthrough no. 4) | Code reading (Sonnet), Colab smoke test (E140) | `tool_agent.py:866` stripped blank lines from the reasoning sent back to the model: 48.9% of continuations lost the cache. Fixed: 69/69 full pairs (12/68 without), fresh prefill per generated token from 2.20 to 1.32 | Adopted (F9) |
| Keep history images, prune control messages | Benches (E138) | +164% and +19% prefill: they modify an old message at every turn | Rejected |

### 4.3 Agent behavior

| Hypothesis | Test | Result | Decision |
|---|---|---|---|
| The model acts too little; an "actions are cheap" prompt will make it act | Six text replacements (E136-E137) | +1.7% actions per token, share of requests without action unchanged (0.504 vs 0.506), 0 levels | **The prompt text does not drive the model** |
| Past reasoning clutters the context | `PRESERVE_THINKING=0` (E138) | Collapse: 7.23, 0.42 actions per 1,000 tokens vs 1.02, +55% tokens per request | **Recent reasoning is the working memory** |
| Thinking less pays | ThinkingCap (F6), medium/low effort (E115, E117), output caps (E121) | ×0.69; low −32%; caps only return 3-7% of tokens | Rejected |
| A long streak without action is a stall (consensus of 4 external models) | Chance of clearing within the next 10k tokens, at a fixed level (H1, no. 22) | s ≥ 3: 0.96 × that of s ≤ 1; half the time the model is writing a simulator | Forced prefill rejected |
| The turn should stay open after an action | Code reading (H3) | Any executed action already closes the turn | Rejected |
| Provide the object diff in the tool output (DIFF) | Factorial bench (E140) | HR 1.03 [0.86; 1.24], +133 tokens per acting turn | Undecided, not submitted |
| Remove from the turn message the text already in the system prompt (TOUR) | Factorial bench (E140) | HR 0.87 [0.73; 1.04], −65 tokens per turn | Rejected |
| Short resume, level inventory | 75-minute benches (E138) | +10%, +8% tokens | Rejected |
| Restart the level with a log (rebrief) | Within-level Weibull (H8) | k = 1.96: a level is a job to finish, restarting does not help | Rejected |

### 4.4 Memory and context

| Hypothesis | Test | Result | Decision |
|---|---|---|---|
| Flushing the context more reduces prefill | Arm d72e (E137) | Flush recompute −37%, +2.8% saturated throughput, no level lost (66/87/98 levels at 100/150/200k vs 58/79/94) | Adopted (72k flush) |
| Cleared-level memory (`mem`) helps | Benches (E131, E134) | Only isolated comparison: 47.13 vs 48.12 (within noise) | Kept, never isolated |
| A `memo` memory dictionary | Correlation (H9) | Functions that carry state go with 1.57× more clears per token, but this is observational | Not tested |
| The effect of context size can be measured request by request | `analysis/fenetre_risque.py` | Unusable: context grows with time spent on the level, and that time raises the chance of clearing | Only A/B tests count |

### 4.5 Training (excluded on Oct 29)

- Served LoRA: held-out NLL −8.45%, but data drawn from our own games; S9 (LoRA v6) 9.44 vs 13.13 (−28%).
- Another participant, same recipe: NLL 0.859 → 0.650, but −9.6 and −10.4 points. The trained model acts more, and worse.
- The top two teams very likely post-trained their model. It is the big avenue we did not explore.

### 4.6 Priority between games

- An allocation oracle gave +8 to +11 on one draw and −5.5 on another: it was fitting the draw.
- Publicly: cutting stuck games at 110k tokens cost −9.1; a "simulated" priority lost −6.5.
- On the bench under concurrency, 2 copies of long games out of 50 never received a slot in 2 hours.
- Decision: D′ kept as is, for lack of a way to validate a change.

## 5. Reference measurements

**Engine**
- Saturated throughput: F5 620, 448-expert baseline 646, F8 919-923, F9 1,064 tokens/s (Colab, 24 slots).
- GPU time (F8): decoding 76%, prefill 17%, other 7%.
- Loading: 185 GB read (80 GB of weights + 105 GB of PLE table in BF16); 462 to 1,620 s depending on the machine.
- KV: 8.76 GB per million tokens at engine sizing; Mamba state 55.3 MB; 5 states per slot + 4.

**Behavior**
- A request generates ~2,000 tokens whatever it does, 88% of them reasoning.
- 51.6% of requests execute no action; 7.1% execute at least 9 and carry 48.8% of actions.
- A cleared level costs 24.9k tokens (median). At the same level, the standard deviation of log(tokens) is 0.43; the slow third costs 51k vs 17.8k for the fast third.
- 81% of no-action calls that follow an action are board reads (segmentation, grid, animation).
- Action efficiency: 0.64 × human actions; it only costs 2.7 points; levels never reached cost 49.2.

**Leaderboard**
- Leaderboard / bench ratio: 0.565 (F5) to 0.634 (F8).
- Score elasticity to tokens on hidden games: ~0.7-0.87 (F5 → F8: ×1.47 tokens, ×1.40 score).
- Run noise: ±3 points (standard deviation 3.1 over 5 identical public runs). xz: 57.97 then 50.53 with the same game code.

## 6. What raised the score

1. **Taking the best public base** instead of our in-house harness: 14.47 → 24.62.
2. **Throughput**: REAP to free memory, NVFP4 KV cache, repaired cache, 22 slots: ×1.47 tokens per game, 24 → 33.77.
3. **Plumbing**: BLANKFIX and the 72k flush, then 24-25 slots and T 0.3: ×1.15 measured throughput for F9. F9 scored 31.01 and F10 38.15 with the same lineage of settings. The 7-point gap mixes the gain of the 25 slots with the noise of a run (±3).

What never raised the score: rewriting the prompt, thinking less, naive training, changing priority.

## 7. Method

**Trace and decide in advance**
- Every experiment has its row in the log: idea, origin, protocol, **decision rule and forecast written before the result**, result, decision. An amendment is made before the result or not at all.
- Forecasts are confronted with scores. F8 was forecast between 38 and 46 and scored 33.77; the elasticity was then recalibrated on the measurement. F9 was forecast at 38 (33 to 43) and scored 31.01. F10 was forecast at a median of 39 (32 to 45) and scored 38.15.

**Measure in the right regime**
- A 25-game bench on 22 slots is never saturated: it hid the throughput defect of K = 448.
- `bm.n_passes = 2` (50 copies for 24 slots) reproduces the competition's concurrency.
- Read throughput in the saturated regime (`analysis/regime_sature.py`, `sante_banc_jeux.py`) and compare levels at equal tokens (`analysis/jetons_egaux.py`), not the raw score.

**Experimental design**
- A 25-game bench has ±10-12 levels of noise: it rules out disasters, it does not rank 5% effects.
- Factorial bench: factors drawn at random at each level attempt, opposite draws between the two passes (antithetic), baseline hazard estimated on previous arms.
- Compute power before the bench: the standard error of log(HR) went from 0.31 (stratified Cox) to 0.15 (reference baseline hazard).

**Separate benches**
- Engine: Colab G4, same card as Kaggle, replayed requests, NLL, throughput, acceptance.
- Games: Kaggle, then Colab with the ported harness.
- Before any submission: a checked Kaggle save (`controles.py`).

**Submission safety**
- Local markers, check that the submission appears in the list, OAuth token keeper (`code/kaggle/tools/garde_jeton.py`), GPU quota tracking, automatic submission on a rule accepted in advance.

**Agent organization**
- A coordinator (Claude Opus) decides, checks facts and writes the rules.
- A code agent (Claude Sonnet) reads the code in depth, runs the analyses and builds the notebooks with their tests; it is resumed from one mission to the next rather than restarted.
- External reviewers (dossiers no. 12 to 23): Opus 5 for experimental design, Kimi to arbitrate, GPT to contradict, Gemini to audit (it invents numbers). **Without our data, their ideas are plausible and often wrong: everything is checked against the code and the logs before it enters.**

## 8. Breakthroughs

1. **"The bench lies about throughput"** (Oct 31). In the saturated regime, K = 416 makes 907 tokens/s vs 646 for K = 448, while the 25-game bench showed them close. Hence F8.
2. **"REAP frees memory, not compute"** (Oct 31-Nov 1). The step is identical at 448 and 416 experts: the gain comes from the slots the freed memory allows.
3. **"One request in three loses its whole cache"** (Oct 31). The Mamba lock skip left checkpoints evictable.
4. **BLANKFIX** (Nov 1). A normalization line stripped blank lines from the returned reasoning: half of the continuations recomputed the whole previous reply. The defect is present in every derivative of the public notebook.
5. **"The prompt text does not drive the model"** (Oct 31). Six rewrites, zero effect; the model follows what it observes and what it has already written.
6. **"Past reasoning is the working memory"** (Nov 1). Removing it collapses the score; old reasoning only weighs 2.5% of what is kept.
7. **"The bench was never under concurrency"** (Nov 1). `n_passes = 2` puts 50 copies on 24 slots, as in the competition.
8. **"The external models' consensus was wrong"** (Nov 1). Four models proposed forcing an action after a streak without action; the measurement shows such streaks are not stalls.
9. **"Loading is 105 GB of PLE table"** (Nov 1). Startup time depends on the machine's disk, 8 to 27 minutes.

## 9. Lessons for future agents

1. **Structural changes beat polishing.** For us: engine, cache, public base. It is also the lesson of the NeuroGolf 2026 winner: +0.5 per task for a rewrite, +0.05 for a polish.
2. **Look for plumbing defects before brilliant ideas.** BLANKFIX was worth more than all prompt instructions combined.
3. **Measure in the real regime**: concurrency, saturation, equal token budgets.
4. **Write the rule and the forecast before the result**, and stick to them. A lever "narrowly adopted" that goes the wrong way is withdrawn.
5. **Act on what the model observes.** Tool outputs, structure, working memory.
6. **The noise of a public score is ±3 points.** Two ideas are not ranked on one submission each; two draws of the best configuration are worth more.
7. **External models generate hypotheses; they do not prove them.** Always a check on the data.
8. **Deadlines are part of the problem**: 11-hour scoring, one pending submission, weekly GPU quota, limited credits. Plan backwards from the close.
9. **Throughput was the lever, and a competitor confirmed it after the close** (Nov 3). In a post-competition discussion, xz (3rd on the public leaderboard during the competition, 58.59; 57.97 then 50.53 with the same game code) reported running at about **1,700 tokens/s**. Our F10 ran around 1,064 tokens/s in the saturated regime (F9 Colab bench, +2.1% forecast for F10), a ratio of 1.6. With our measured score elasticity to throughput, 0.7 to 0.87, our 38.15 becomes 52 to 56.5, vs his 58.59. **A large part of the gap came from throughput**, which we only understood on Oct 31. The other top teams qualify this projection: throughput plateaus (section 9b). For a future agent competition with a fixed time budget: **measure and push saturated throughput from day one**, before any strategy idea.

**End of competition (public leaderboard, Nov 3):** F10 = 38.15, **39th of 5,070**. The private leaderboard has not been published yet. **Final result (private leaderboard): 46th of 4,923 teams, score 38.77, Silver medal.** Official analysis: https://arcprize.org/blog/arc-prize-2026-results-analysis

## 9b. After the close: what the top teams reported

**Source:** the [post-competition discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755202) opened by the 6th-place team, read on Nov 3, with replies from the 2nd, 3rd, 4th, 5th, 6th and 18th places.
- The figures are **self-reported and not verified by us**.
- Throughput is not defined the same way everywhere. Ours is SGLang's `gen throughput`, which counts generated tokens and excludes prefill. The 6th-place figure includes prefill.

| team (public rank) | reported throughput | games in parallel | means |
|---|---|---|---|
| 6th (Grigoriy Zatravkin) | 3,300 to 3,400 tokens/s, prefill included | 110, all games at once | 400 experts; int4 KV; all KV in host RAM; games never interrupted, so no prefill is ever redone; trained, stochastic drafter; patched vLLM, Triton kernels rewritten in CUDA |
| 5th (Son Pham) | 2,350 tokens/s | 32 | kernel optimizations; in their view, some of the speed lowered the quality of tokens that later levels need |
| 4th (xz) | about 1,700 tokens/s | | 80k context works best; many throughput levers hurt token efficiency; expert pruning loses about as much token efficiency as it gains in throughput; FP8 hurts less on input projections than on output projections |
| 18th (Michael Poluektov) | about 1,400 tokens/s decode | 36, up to 200k tokens each | int4 KV and REAP. Passing canonical token IDs instead of re-tokenizing each reply avoids 2-3% of Mamba cache misses. 3 Mamba states per request instead of 5; memory fraction 0.96 without crashes; a tool that shows the model zoomed crops as images |
| 32nd | about 1,000 tokens/s | 20 | mixed 3-4-bit weights; FP4 KV in the middle layers, FP8 in the first 3 and last 3 |
| 80th | about 900 tokens/s | 17 | 384 experts |
| **FREUD-ARC (39th)** | **1,064 tokens/s, generated, saturated regime** (F9 Colab bench) | **25** | 416 experts (REAP), NVFP4 KV, 3-step MTP, BLANKFIX |

**What we take from it.**
1. **Throughput is still the first lever, but it plateaus.** The 6th and 4th places report the same thing: after 5 to 6 hours only the hard games remain and the score barely moves. xz, at about 1,700 tokens/s, finished ahead of the 6th place at 3,400. Our projection of 52 to 56.5 at 1,700 tokens/s extrapolates an elasticity measured between 620 and 1,064 tokens/s, and probably overestimates beyond that range.
2. **Speed first, quality later.**
   - The 6th place played 6 hours with 400 experts, then switched back to 512 once few games were still running, going from 50 to 54.
   - The switch was done live: they trimmed the KV pool and copied the cold experts into it (9.4 GiB in 24 s).
   - This is the trade-off we measured between K = 416 and K = 448, made dynamic within the run. We had not considered it.
3. **Massive parallelism.** The 6th place ran all 110 games at once, kept the KV in host RAM and never interrupted a game, so prefill was never redone. We ran 25 slots. This is probably the main gap with them (our assumption).
4. **BLANKFIX has a cousin.** The 18th place re-tokenized replies and lost 2 to 3% of Mamba cache matches; we lost 48.9% of continuations to stripped blank lines. Both defects break the same rule: what the server receives back must match, token for token, what it produced.
5. **Harness changes and training did not pay off for them either.**
   - The 6th place: "practically everything died in the noise", and training the model, including its vision part, did not work.
   - The 5th place: nothing better than Duck, apart from letting the agent take its own notes.
   - This matches our negative results (prompt rewrites, naive LoRA).
6. **The 6th place worked much as we did**, with Claude Opus 5.5 at xhigh effort through an SSH tunnel to Colab, "as a symbiosis". In their account, the only idea Claude came up with on its own was the 512 → 400 expert cut.

**What we could have tried in the last days, in hindsight:**
- move the KV cache to host RAM, to run far more than 25 slots;
- never interrupt a game;
- train the MTP drafter;
- raise the expert count late in the run.

## 10. Open avenues

- **The big scientific problem**: on the same level, one game costs 17.6k tokens and another 228.9k (`sk48`). 53% of the gap comes from no-action requests after the first action. No lever we tested moves this distribution.
- **Post-training**, the top two teams' avenue, with data filtered for efficiency; our naive attempts failed.
- **xz's engine** (same weights, 58.59): a faster custom server, with overlapped CPU work.
- **Undecided for lack of power**: DIFF (HR 1.03), keeping constants with retained functions (LIT, never tested), 26 slots at fraction 0.985 (+3.4% forecast, memory untested over 8 h), an FP8 PLE table to load faster.
