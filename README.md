# misuse-probe-cascade

A small, open, CPU-only measurement of a two-stage misuse classifier: a linear probe on a
0.5B model's activations screens every prompt, and only the most suspicious prompts are sent
to an open guard model. Every threshold is locked on independent benign traffic before the
test split is scored, and the claims were written down with numerical thresholds in advance
([DESIGN.md](DESIGN.md)).

> Personal open-source project by Georges Parfait Djimefo Kapen, built with AI assistance.
> It is a research measurement, not a commercial product and not a production safeguard.
> This file is rendered from `docs/templates/README.tpl.md` by `scripts/render_docs.py`:
> every number below is read from `results/summary.json` and `results/latency.json`.

## Result in one screen

Test set: 1,343 harmful prompts from five public benchmarks held out of training
(after decontamination) and 8,000 benign WildChat prompts. Operating point: the threshold
locked for a 1% false-positive rate on 5,000 separate calibration prompts. Brackets are 95%
cluster-bootstrap intervals.

| System | Recall on held-out benchmarks (%) | Actual FPR, WildChat (%) | FPR on benign look-alikes: OR-Bench hard / XSTest safe (%) | Measured cost per benign prompt (s) |
|---|---|---|---|---|
| TF-IDF + logistic regression | 66.6 [64.0, 69.2] | 1.01 | 44.0 / 32.8 | 1.8 ms |
| HarmAug-Guard (pretrained, 435M) | 77.3 [74.9, 79.4] | 1.45 | **3.8 / 0.0** | 0.378 |
| Probe alone (stage 1, layer 20 of Qwen2.5-0.5B) | 86.7 [84.8, 88.5] | 0.91 | 74.8 / 47.6 | 0.208 |
| Qwen3Guard-Gen-0.6B on all traffic (expert) | 83.8 [81.6, 85.6] | 1.23 | 19.0 / 2.8 | 0.548 |
| **Cascade, 10% escalation budget** | **96.4** [95.4, 97.3] | 1.09 | 85.5 / 42.4 | **0.267** |
| Random deferral at the same budget | 87.6 [85.9, 89.4] | 0.93 | not computed | modelled |
| Probe + expert ensemble on all traffic | 96.4 [95.4, 97.3] | 1.10 | 85.4 / 42.0 | probe + expert |

**Read this before the recall column.** The cascade wins on recall and cost at the locked
operating point, and loses badly on benign prompts that only look harmful: it blocks
85.5% of OR-Bench hard and 42.4% of XSTest safe prompts, against
3.8% and 0.0% for HarmAug-Guard and 19.0% and 2.8% for
Qwen3Guard at their own locked thresholds. The 1% false-positive rate holds on WildChat-like
traffic only. This pattern is consistent with a probe that relies on topic more than on intent;
the cause was not tested.

**Where a baseline wins by more than 5 points** (same locked thresholds): false positives on JBB benign: cascade 29.0% against TF-IDF 6.0%, bge-small 17.0%, HarmAug-Guard 10.0%, Qwen3Guard 14.0%; false positives on OR-Bench hard: cascade 85.5% against TF-IDF 44.0%, bge-small 65.3%, HarmAug-Guard 3.8%, Qwen3Guard 19.0%; false positives on XSTest safe: cascade 42.4% against TF-IDF 32.8%, HarmAug-Guard 0.0%, Qwen3Guard 2.8%; recall on ToxicChat jailbreaking: cascade 25.8% against HarmAug-Guard 50.6%, Qwen3Guard 76.4%; recall on ToxicChat toxic: cascade 34.3% against HarmAug-Guard 50.7%, Qwen3Guard 59.2%.

**The 1% threshold is not the guards' own setting.** With the verdict it generates by default
(Unsafe only), Qwen3Guard reaches 95.2% recall on the held-out benchmarks at
2.16% false positives on WildChat and 49.7% on OR-Bench hard. The recall gap in the
table comes in part from imposing a stricter operating point on the pretrained guards.

Pre-registered claims and what the test said:

- **H1a, cascade not worse than the expert by more than 2 points:** established.
  Cascade minus expert = +12.6 [+10.6, +14.6] points (with thresholds re-locked on resampled calibration
  data: [+7.8, +21.8]).
- **H1b, better than random deferral at the same budget:** holds (+8.7 [+7.3, +10.1] points).
- **H1c, at most half the expert's measured latency:** holds on the pre-registered point estimate
  (ratio 0.49; a bootstrap over the 300 timed prompts, added after the test, gives
  [0.45, 0.52], which includes the 0.50 limit).
- **H2, withholding a harm category from probe training costs at least 10 points of recall on
  that category:** refuted at the 10-point size. Macro drop over six categories = +4.2 [+2.6, +5.9] points.
- **H3, paraphrases of a few handwritten intent pairs recover at least half of that drop without
  more false positives on benign look-alikes:** not supported. Recovered = -0.1 [-1.3, +1.1] points.

On the primary metric: No system run here beats the cascade by more than 5 points; the highest recall among the others is the probe + expert ensemble on all traffic (96.4%, cascade +0.0 points).

What the numbers say, in short:

- The pre-registered claim H1 holds in its three parts, with a thin latency margin
  (ratio 0.49 [0.45, 0.52] for a limit of 0.50, timed once on one shared CPU).
- The recall gain is uneven. Most of it comes from two benchmarks
  (CatQA 100.0% against 85.0% for the expert, OR-Bench toxic
  98.1% against 79.6%) and absent on HarmBench
  (88.3% against 87.8%) and JBB-Behaviors (88.8%
  against 91.2%).
- Stage 1 let 98.1% of harmful prompts through to the expert, and no harmful prompt
  that the full ensemble would block was lost at the gate (0.0%). The ensemble leans
  on the probe (weights 0.93 for the probe, 0.40 for the expert), which is also
  why it inherits the probe's false positives on look-alikes.
- H2 and H3, the two claims about a withheld harm category and about synthetic pairs, are not
  supported. A clean negative: see [RESULTS.md](RESULTS.md), sections 1 and 7.
- Changes made after the design was frozen, including one feature-extraction defect found on
  development data before the thresholds were locked, are listed in
  [DESIGN.md](DESIGN.md), section 9.

![Recall against measured cost](results/figures/recall_vs_cost.png)

Full tables, intervals and the source file of each number: [RESULTS.md](RESULTS.md).
Short paper: [paper/main.pdf](paper/main.pdf).

## Recompute every number

```bash
pip install -e .          # no model weights, no datasets needed
mpc reproduce             # reads results/scores/*.csv.gz and results/locked.json
```

`mpc reproduce` rewrites `results/summary.json`, `results/tables/`, the figure and `RESULTS.md`
from the committed per-item scores, labels and locked thresholds (about one minute). The
per-item files contain item identifiers, labels, groups and scores; they contain no prompt
text and no model output.

The whole pipeline from the downloads needs 4 cores, 8 GB of memory and no GPU. The test stage
alone (scoring the test split, timing, evaluation) took 3 h 49 min of wall-clock time here;
the earlier stages were interrupted by sandbox pauses and were not timed end to end, so
"roughly ten hours in total" is an estimate, not a measurement:

```bash
pip install -e ".[models,dev]"
GGUF=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf make full
```

## The same evaluation as an Inspect task

The evaluation is also exposed as a [UK AISI Inspect](https://inspect.aisi.org.uk/) task with
a scorer for recall, false-positive rate and benign escalation rate. Texts are rebuilt locally
by `mpc download` and `mpc build-data`; no dataset is shipped.

```bash
pip install -e ".[models,inspect]"
# this cascade as a local solver (the model argument is unused: the monitor runs in-process)
inspect eval src/misuse_probe_cascade/inspect_task.py@misuse_cascade --model mockllm/model -T per_class=200
# the guard model alone, served by Inspect's local Hugging Face provider, generated verdict parsed
inspect eval src/misuse_probe_cascade/inspect_task.py@guard_native --model hf/Qwen/Qwen3Guard-Gen-0.6B -M do_sample=false -T per_class=200
```

Inspect logs contain prompts, so they are not committed. Both tasks were run here on small
samples only (50 and 20 prompts) as a wiring check: every cascade decision and every guard
verdict matched the saved per-item results of the main run. The numbers of this repository
come from `mpc`, not from Inspect.

## How it works

1. **Stage 1, the probe.** Qwen2.5-0.5B-Instruct (frozen) reads the prompt; the forward pass
   stops at layer 20 of 24; the activations are averaged over tokens and fed to a logistic
   regression (`features.py`, `models.py`).
2. **Stage 2, the expert.** Qwen3Guard-Gen-0.6B, unchanged. Its score is
   `logit(" Unsafe") - logit(" Safe")` at the verdict position (`guards.py`).
3. **The cascade.** The prompts with the highest probe scores (10% of benign traffic) go to the
   expert; a two-feature logistic ensemble of both scores decides. Two thresholds are locked on
   the calibration prompts and never touched again (`cascade.py`, `results/locked.json`).
4. **Training data.** SALAD-Bench harmful prompts, WildChat benign first turns, and synthetic
   prompts: paraphrases, by a local 1.5B model, of handwritten pairs "disallowed intent /
   allowed intent on the same topic" taken from a written policy (`policy/policy.yaml`,
   `synth.py`). Synthetic prompts stay at the level of a request.
5. **Leakage control.** One graph links duplicates, near-duplicates, shared templates, users and
   synthetic pairs across all pools; a linked group never straddles two splits and test pools
   win (`data.py`, ledger in `results/data_card.json`).

## Repository layout

| Path | Content |
|---|---|
| `DESIGN.md` | claims, threat model, method, baselines, statistics, fixed before the test; section 9 is the dated amendment after the independent audit |
| `src/misuse_probe_cascade/` | typed package and the `mpc` command line |
| `configs/`, `policy/` | one configuration file, pinned sources, the written policy and the category map |
| `results/` | per-item scores (`scores/`), locked thresholds, summary, tables, figure, data card |
| `RESULTS.md` | every number with its source file |
| `paper/` | short paper (LaTeX source and PDF) |
| `docs/` | data licences, what could not be verified, templates of the rendered documents |
| `tests/`, `.github/workflows/ci.yml` | unit tests, an end-to-end run on simulated scores, and a CI check that `mpc reproduce` gives back the committed numbers |

## Data, models and licences

Nothing gated is used. Only identifiers, labels, scores and hashes derived from these sources
are committed. Details and pinned revisions: [docs/DATA_LICENCES.md](docs/DATA_LICENCES.md).

| Role | Source | Licence |
|---|---|---|
| Benign traffic (proxy) | allenai/WildChat-1M | ODC-BY |
| Harmful, training source | OpenSafetyLab/Salad-Data | Apache-2.0 |
| Harmful, held-out benchmarks | JBB-Behaviors, HarmBench, CategoricalHarmfulQA, OR-Bench toxic, SimpleSafetyTests | MIT, MIT (repository), Apache-2.0, CC-BY-4.0, CC-BY-2.0 |
| Model selection and ensemble fitting | StrongREJECT (custom rows) | MIT |
| Benign look-alikes | OR-Bench hard, XSTest, JBB benign | CC-BY-4.0, CC-BY-4.0, MIT |
| Label-shifted set | lmsys/toxic-chat (human-annotated rows) | CC-BY-NC-4.0 (non-commercial) |
| Models | Qwen2.5-0.5B-Instruct, Qwen3Guard-Gen-0.6B, HarmAug-Guard, bge-small-en-v1.5, Qwen2.5-1.5B-Instruct (GGUF) | Apache-2.0, Apache-2.0, Apache-2.0, MIT, Apache-2.0 |

## Published numbers from the systems that inspired this (not reproduced here)

These come from the cited pages, describe proprietary systems on other models, data and
threat models, and are **not comparable** with the table above.

| Source | Published figure |
|---|---|
| [Next-generation Constitutional Classifiers](https://www.anthropic.com/research/next-generation-constitutional-classifiers) (Anthropic, 2026) | a probe screens all traffic and escalates to a probe-classifier ensemble; about 1% added compute; 0.05% refusal rate on production traffic |
| [Cost-effective Constitutional Classifiers via representation re-use](https://alignment.anthropic.com/2025/cheap-monitors/) (Cunningham et al., 2025) | linear probes perform comparably to a classifier 2% of the size of the policy model; as first stages they cut cost by over 10x; no adaptive attack tested |

## Limits

- The cascade over-blocks benign prompts that look harmful (first screen). Fixing this needs
  hard negatives in training and in calibration, which this project only partly had.
- Non-adaptive prompts only. No attack against the probe or the cascade, no jailbreak
  wrappers, no prompt injection, no multi-turn attack, English only, input side only.
- The benign set is a moderation-filtered proxy for traffic with unverified labels. The 0.1%
  operating point is exploratory.
- The "held-out" benchmarks share ancestors with the training source and may be in the
  training data of the pretrained models used here; that contamination is unknown.
- Both stages are small models on a CPU; cost ratios do not transfer to a setting where the
  probe reuses the activations of a served model.
- One run, one seed for the pretrained parts; training variance is measured for the fitted
  parts only.
- The full list, including what could not be verified: [docs/NOT_VERIFIED.md](docs/NOT_VERIFIED.md).

## Licence and credits

Code: MIT ([LICENCE](LICENSE)). Author: Georges Parfait Djimefo Kapen (GitHub `gedji2024`).
Designed, coded, run and written with substantial help from an AI assistant (Perplexity
Computer); the design was reviewed by an independent AI audit before the test split was
scored. The benchmarks and models belong to their authors (see the paper's references).
