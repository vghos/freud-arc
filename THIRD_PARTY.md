# Third-party components

The submitted notebooks combined our code with the components below. **None of their source code is redistributed in this repository.** Our generators (`code/kaggle/franzen_f7/genere.py`, `code/kaggle/franzen_banc/`) read a local copy of the public notebook and apply our patches. The resulting notebooks are therefore not published.

| Component | Author | Role in FREUD-ARC | In this repository |
|---|---|---|---|
| Duck harness (ARC3-Inference) | Tufa Labs | Agent harness: python tool, world model as code, guards | Not included (no license found). Our BLANKFIX patch is described in `docs/RESEARCH.md` |
| ARC-AGI-3 public notebook | Franzen (Kaggle) | Public base our F2-F10 submissions start from | Not included |
| Qwen3.8-Flash-Next | Qwen team | Language model | Not included (model weights) |
| W4A16 AutoRound quantization | Intel | Quantized weights served by the engine | Not included |
| MTP draft model | Albucino | Speculative decoding drafter | Not included |
| SGLang (Pennyroyal 2.5.3 fork) | SGLang project, Pennyroyal | Inference server | Not included (Apache-2.0 upstream) |
| NVFP4 KV-cache patch | Lesilva | 4-bit KV cache | Not included |
| REAP expert pruning | REAP authors | Pruning 512 → 416 experts | Our pruning scripts only (`code/kaggle/expert_pruning/`) |
| D′ game priority | Other participants (public discussion) | Priority between games | Formula referenced, not copied |
| Cleared-level memory | lalalia9 (Kaggle) | Memory of cleared levels | Not included |
| ARC-AGI-3 games and toolkit | ARC Prize Foundation | Environments; the public games are rendered in our figures with the official palette | Not included |
| ARC-AGI-3 cover artwork | ARC Prize Foundation | Background of the poster and of slide 1 (`media/poster_*.png`, `media/carousel_*.png`) | Used to identify the competition; not covered by our license |
| OpenAI, Google, xAI and Anthropic logos | Their respective owners | Slide 2 lists the ARC Prize leaders and partners | Trademarks of their owners; no affiliation or endorsement implied |

If you are an author of one of these components and want a change in how it is credited, please open an issue.
