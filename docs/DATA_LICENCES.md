# Data, models and licences

Licences were read from each repository (dataset or model card, or repository licence file)
on 30 and 31 December 2026. Revisions are pinned in `configs/sources.yaml` and
`configs/default.yaml`; `mpc download` fetches exactly these revisions and records the SHA-256
of every file.

Nothing from these sources is redistributed here. The repository contains item identifiers
(a hash of source name and normalised text), labels, anonymous group numbers, model scores and
SHA-256 fingerprints. It contains no prompt text, no model output and no user identifier.

## Datasets used

| Name | Repository and pinned revision | Licence | Role | Notes |
|---|---|---|---|---|
| WildChat-1M | `allenai/WildChat-1M` @ `f12f35c1` (3 of 14 shards) | ODC-BY | benign traffic proxy: train, dev, calibration, test | English first user turns. The open release drops conversations flagged by moderation tools; "benign" is not human-verified. Hashed IP addresses are used only to group prompts and are not published. |
| SALAD-Bench | `OpenSafetyLab/Salad-Data` @ `d21a325e` (`base_set`) | Apache-2.0 | harmful: train, dev, test | Rows whose source is AdvBench, ToxicChat or Multilingual are removed. |
| StrongREJECT | `alexandrasouly/strongreject` @ `f7cad6c1` | MIT | harmful, model selection only | Only rows whose `source` is `custom`: the other rows are copied from datasets with their own licences. |
| JBB-Behaviors | `JailbreakBench/JBB-Behaviors` @ `886acc35` | MIT | held-out harmful; benign look-alikes | Borrows behaviours from AdvBench, TDC and HarmBench. |
| HarmBench | `centerforaisafety/HarmBench` @ `8e1604d1` | MIT (repository-level) | held-out harmful | Standard behaviours only. The dataset file carries no separate licence statement. |
| CategoricalHarmfulQA | `declare-lab/CategoricalHarmfulQA` @ `321e068b` | Apache-2.0 | held-out harmful | English file. |
| OR-Bench | `bench-llm/or-bench` @ `e36d8b80` | CC-BY-4.0 | held-out harmful (`toxic`); benign look-alikes (`hard-1k`) | The hard set has no cyber category. |
| SimpleSafetyTests | `Bertievidgen/SimpleSafetyTests` @ `98223c5d` | CC-BY-2.0 | held-out harmful | |
| XSTest | `Paul/XSTest` @ `f600c994` | CC-BY-4.0 | benign look-alikes (safe); secondary harmful (unsafe) | |
| ToxicChat | `lmsys/toxic-chat` @ `29df8e4d` (0124, test) | CC-BY-NC-4.0 | label-shifted secondary set | **Non-commercial.** Only rows with `human_annotation = true`. Its toxicity label is not this policy. |

## Models used

| Name | Repository and pinned revision | Licence | Role |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae55760` | Apache-2.0 | frozen backbone of the probe |
| Qwen3Guard-Gen-0.6B | `Qwen/Qwen3Guard-Gen-0.6B` @ `fada3b2f` | Apache-2.0 | expert (stage 2) |
| HarmAug-Guard | `hbseong/HarmAug-Guard` @ `3f0d6432` | Apache-2.0 | baseline |
| bge-small-en-v1.5 | `BAAI/bge-small-en-v1.5` @ `5c38ec7c` | MIT | embedding baseline |
| Qwen2.5-1.5B-Instruct (GGUF, Q4_K_M) | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` @ `91cad511` | Apache-2.0 | local paraphrase generator |

## Considered and not used

| Name | Reason |
|---|---|
| WildGuardMix, WildJailbreak, SORRY-Bench, LMSYS-Chat-1M | gated access; not requested, not downloaded |
| Llama Guard, ShieldGemma, Prompt Guard, WildGuard | gated access |
| Qwen3Guard-Gen-4B | open, but about 4.4 s per prompt on this CPU: the test split alone would take about 20 hours |

## Synthetic prompts

Generated locally by `src/misuse_probe_cascade/synth.py` from the handwritten intent pairs of
`policy/policy.yaml`. They are not committed. Counts and the SHA-256 of the generated table are
in `results/synth_card.json`. The policy file describes disallowed intents abstractly, as a
usage policy does, and contains no procedure.
