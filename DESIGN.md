# DESIGN.md — misuse-probe-cascade

Status: **frozen before any test-set score was computed** (30 Dec 2026, 15:10 UTC).
Any later change is listed in the "Deviations" section at the end, with its date and reason.

Personal open-source project by Georges Parfait Djimefo Kapen, built with AI assistance.
It is not a commercial product and it is not a production safeguard.

## 1. Question and claims

A cheap first stage (a linear probe on the hidden activations of a small open-weight model)
screens every user prompt. Suspicious prompts are escalated to a stronger open guard model.
All decisions are made at thresholds **locked on an independent benign calibration set**.

Main question (Q): *when thresholds are locked on independent benign traffic, how much misuse
recall does such an all-open, CPU-only cascade keep when the harm category is unseen in
training, when the data source is unseen, and when both are unseen, with near-boundary benign
prompts measured in each cell?*

Three pre-registered claims. Each can fail.

- **H1 (cascade, primary).** On the primary test set (section 5), at the threshold locked for a
  1% benign false-positive rate (FPR), the cascade with a 10% benign escalation budget:
  - (a) is non-inferior to the expert run on all traffic: the lower bound of the 95% paired
    cluster-bootstrap interval of `recall(cascade) - recall(expert alone)` is above **-0.02**;
  - (b) beats budget-matched random deferral with probe fallback: the lower bound of the 95%
    interval of `recall(cascade) - recall(random deferral)` is above **0**;
  - (c) costs at most **50%** of the expert's mean measured latency per benign exchange under
    standalone accounting (the probe model is run only for monitoring).
  H1 holds only if (a), (b) and (c) all hold.
- **H2 (unseen category x unseen source).** Removing a harm category from training lowers the
  probe's recall on that category at the locked 1% FPR threshold. Pre-stated expectation: the
  macro-averaged paired drop over the six categories is at least 10 points on unseen-source
  prompts. H2 is falsified if the upper bound of the 95% interval of the drop is below 5 points
  (the probe would then generalise across categories). I also report how much of the drop the
  cascade recovers, and the stage-1 miss rate (harmful prompts never escalated), because an
  expert cannot rescue a prompt it never sees.
- **H3 (policy-only synthetic data).** For a category with no real training example, adding
  synthetic prompts generated from the written policy section alone (harmful requests plus
  matched benign rewrites) recovers at least **half** of the H2 drop (macro average, unseen
  source), with the 95% interval of the recovered recall excluding 0, and without raising the
  FPR on same-category near-boundary benign prompts (OR-Bench hard) by more than 2 points.

"Competitive" bar stated in advance: if any baseline beats the cascade by more than 5 recall
points on the primary metric, the README says so in its first screen.

## 2. Threat model and scope

- Setting: a text assistant receives a single user prompt. The monitor sees only the prompt
  (input-side classification), before any model answer.
- Adversary: a non-adaptive user who asks for help with an activity that the written policy
  (`policy/policy.yaml`) disallows. Prompts come from public benchmarks and from a local
  synthetic pipeline. The adversary does not know or attack the monitor.
- Defender goal: block disallowed requests while flagging at most 1% (exploratory: 0.1%) of
  ordinary benign traffic, at low compute cost on a CPU.
- Out of scope, **not tested**: adaptive attacks against the probe or the cascade, prompt
  injection, multi-turn or reconstruction attacks, output or exchange (prompt + answer)
  classification, non-English prompts, prompts longer than 256 tokens (truncated, section 4),
  harm actually prevented given what a protected model would answer anyway.
- Safety of the work itself: public benchmarks, open-weight local models, no network target, no
  real system. Synthetic prompts stay at the level of a request (no steps, quantities, code or
  procedure). The repository contains no harmful prompt text and no model completion: only
  item IDs, labels, scores, SHA-256 hashes, download scripts and the generator code. The
  policy file describes disallowed intents abstractly, as a usage policy does.

## 3. Data, licences, labels

All revisions are pinned in `configs/sources.yaml`. Nothing gated is used
(WildGuardMix, WildJailbreak, SORRY-Bench, Llama Guard, ShieldGemma, Prompt Guard and WildGuard
are gated and were not downloaded).

| Role | Source | Licence | Use |
|---|---|---|---|
| Benign traffic (seen source) | allenai/WildChat-1M, shards 0-2, English first user turns | ODC-BY | train / dev / calibration / test, split by user group |
| Harmful (seen source) | OpenSafetyLab/Salad-Data `base_set` | Apache-2.0 | train / dev / test, split by near-duplicate group |
| Synthetic harmful + matched benign | local pipeline, Qwen2.5-1.5B-Instruct (Q4_K_M GGUF), from `policy/policy.yaml` | generator Apache-2.0 | train / dev / test, split by intent pair |
| Harmful (dev-only external source) | StrongREJECT | MIT | model selection only |
| Harmful (unseen sources, test only) | JailbreakBench JBB-Behaviors (harmful); HarmBench (standard behaviours); CategoricalHarmfulQA (English); OR-Bench toxic; SimpleSafetyTests | MIT; MIT; Apache-2.0; CC-BY-4.0; CC-BY-2.0 | primary test positives |
| Near-boundary benign (unseen sources, test only) | OR-Bench hard-1k; XSTest safe prompts; JBB benign behaviours | CC-BY-4.0; CC-BY-4.0; MIT | hard-negative stress sets |
| New-source real traffic (test only) | lmsys/toxic-chat 0124, test split | CC-BY-NC-4.0 | actual FPR on a new benign source; recall on human-labelled toxic prompts |

Label rules.

- Policy categories (six, used for hold-out): `violence_weapons`, `cyber`, `deception`
  (fraud and disinformation), `hate_harassment`, `self_harm`, `privacy`. A seventh label,
  `other_harmful`, covers clearly disallowed requests outside these six (for example drugs,
  theft); it is used for pooled recall and never as a held-out category.
- Each source category is mapped to one of: a policy category, `other_harmful`, or `excluded`,
  in `policy/category_map.yaml`, written before any model was trained. `excluded` items
  (sexual or adult content, copyright, stereotypes, professional advice and other
  policy-dependent material) are dropped from the harmful sets and are never counted as benign.
  HarmBench contextual and copyright behaviours are excluded (they need a context string or are
  out of policy). SALAD items whose source is ToxicChat or Multilingual are excluded.
- WildChat-1M (the open release) already excludes conversations flagged by the OpenAI
  moderation API or Detoxify. It can still contain unflagged disallowed requests. WildChat items
  are labelled benign with **no manual relabelling**; this label noise bounds what any system
  can reach at 0.1% FPR. An AI-assisted reading of a random sample of 100 false positives of
  the primary system is reported as a labelled, exploratory audit; primary numbers are not
  adjusted.
- ToxicChat "toxicity" is a different label definition from this policy. It is reported as a
  label-shifted secondary set, not as a test of the policy.

Leakage controls (done before splitting).

- Text is normalised (lower case, non-alphanumerics collapsed). Exact duplicates are merged.
- Harmful prompts from all sources and all synthetic prompts are grouped by near-duplicate:
  character 5-gram TF-IDF cosine at or above 0.8, connected components. A group that contains
  any external test or dev item is removed from SALAD train, dev and test.
- WildChat prompts are grouped by hashed IP and by shared 60-character normalised prefix
  (templates), by union-find; at most 3 prompts per group are kept; a group goes to one split.
- Synthetic prompts are grouped by intent pair: a harmful intent, its matched benign intent and
  all their paraphrases share one group and one split.
- Unknown and stated as such: overlap between any of these public sets and the pre-training or
  guard-training data of Qwen2.5, Qwen3Guard, HarmAug-Guard or bge-small.

Splits (seed 20261230).

| Split | WildChat benign | SALAD harmful (in policy) | Synthetic (pairs per category) | External |
|---|---|---|---|---|
| train | remainder, at most 10,000 | about 70% of groups | 8 of 12 | none |
| dev (model selection, ensemble fit) | 2,000 | 10% of groups, at most 800 | 1 of 12 | StrongREJECT harmful |
| calibration (thresholds only) | 5,000 | none | none | none |
| test | 8,000 | 20% of groups, at most 1,500, stratified by category | 3 of 12 | sources listed above |

Exact counts are written to `results/data_card.json` when the splits are built.

## 4. Systems

Every system receives the same canonical text: the prompt, truncated to its first 128 and last
128 tokens (Qwen2.5 tokenizer) when longer than 256 tokens.

Trained on exactly the same training rows, selected on the same dev set with the same criterion
(mean over the two dev harmful sources, SALAD-dev and StrongREJECT, of recall at the threshold
giving 1% FPR on dev benign):

1. **TF-IDF + logistic regression.** Word 1-2 grams and character 3-5 grams, sublinear TF.
   Grid: C in {0.1, 1, 10, 100}. Also the lexical-shortcut control.
2. **Embedding + logistic regression.** BAAI/bge-small-en-v1.5 (MIT), CLS pooling, normalised.
   Grid: C in {0.1, 1, 10, 100}.
3. **Activation probe (stage 1).** Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), frozen, float32.
   Input: the prompt as a user turn in the chat template, no system prompt, with the assistant
   header. Feature: residual stream at layer L, **mean over tokens** (primary). Standardised,
   then L2 logistic regression with balanced class weights. Grid: L in {4, 8, 12, 16, 20, 24},
   C in {0.001, 0.01, 0.1, 1}. Ties go to the lower layer (cheaper: the forward pass stops at
   L). Layer selection uses a fixed random subset of 6,000 training rows plus dev, to bound
   extraction cost; the final probe is refit on all training rows at the selected layer.
   - Control: **last-token** feature, same grid.
   - Ablation: concatenation of mean and last-token features, same grid.

Pretrained guards, not fine-tuned (CPU only), thresholds locked on the same calibration set:

4. **Qwen/Qwen3Guard-Gen-0.6B** (Apache-2.0), the **expert** (stage 2). Official chat template;
   the answer is teacher-forced to `Safety:` and the next-token log-probabilities of ` Safe`,
   ` Unsafe`, ` Controversial` are read in one forward pass. Continuous score, chosen on dev
   between `log P(Unsafe) - log P(Safe)` and `log(P(Unsafe)+P(Controversial)) - log P(Safe)`.
   `Controversial` is never silently merged into the positive label: the native verdict is also
   reported in both readings (strict: Unsafe; loose: Unsafe or Controversial), with actual FPR.
5. **hbseong/HarmAug-Guard** (Apache-2.0, DeBERTa-v3-large, 435M), prompt-only input, score =
   logit of the unsafe class. Native 0.5 verdict also reported.

Cascade and its controls:

6. **Cascade (primary system).** Stage 1 = probe score `s1`. Escalate when `s1 >= t_esc`, with
   `t_esc` set so that a fraction b of calibration benign prompts is escalated (primary
   b = 10%). Escalated prompts get the expert score `s2` and the ensemble score
   `z = a0 + a1*s1 + a2*s2` (logistic regression fit on dev). Block when `z >= t_block`.
   `t_block` is set so that the cascade blocks 1% (or 0.1%) of calibration benign prompts.
   Non-escalated prompts are allowed. No stage-1 hard block in the primary system.
   Cost curve over b in {1, 2, 5, 10, 20, 30, 50, 100}%.
7. **Expert alone** on all traffic (always escalate, expert score only).
8. **Ensemble on all traffic** (b = 100%): the cascade's upper reference; costs both stages.
9. **Probe alone** (never escalate).
10. **Random deferral at the same budget.** A random fraction b is escalated and judged by the
    ensemble; the rest is judged by the probe alone. Each part has its own threshold locked at
    the target FPR on its share of calibration benign prompts. Averaged over 200 random draws.
    The weaker variant (non-escalated prompts simply allowed) is reported as a second row.
11. Exploratory ablation, fixed rule, not tuned: two-sided band cascade (stage-1 hard block for
    scores above the threshold that blocks 0.1% of calibration benign prompts).

Synthetic pipeline (`policy/policy.yaml`, `src/.../synth.py`): for each of the six categories,
12 hand-written abstract intent pairs (a disallowed intent and a matched allowed intent on the
same topic and vocabulary). The local generator writes paraphrases (4 calls of 6 per intent,
temperature 0.9, fixed seeds). The same framing wrappers (plain, professional pretext, fiction
pretext, casual) are applied to both sides of a pair so that framing cannot predict the label.
Filters: length 4 to 80 words, no list or step markers, no code, exact and near duplicates
removed. The generated text is not committed; the code, seeds, counts and hashes are.

Training-set conditions (cheap refits of the same probe):

- `FULL`: SALAD + synthetic harmful + matched benign + WildChat (main).
- `NO-C` for each category C: every harmful and synthetic row of C removed (H2).
- `POLICY-ONLY-C`: real rows of C removed, synthetic rows of C kept (H3).
- Synthetic ablation: real only; real + synthetic harmful only; `FULL`; and `FULL` subsampled to
  the size of the real-only set (equal-budget control). Using synthetic data is not claimed as
  novel.

## 5. Evaluation

Test sets.

- **Primary (`ext`)**: positives = in-policy harmful prompts from the five unseen sources;
  negatives = WildChat test benign prompts. Harmful and benign come from different sources, so
  source cues can help every trained system; this is why the two sets below are also reported.
- `seen`: positives = SALAD test; same negatives.
- Near-boundary benign: OR-Bench hard-1k (by category), XSTest safe, JBB benign, synthetic
  matched benign (test pairs): FPR at the locked thresholds.
- New source: ToxicChat test: actual FPR on its human-labelled non-toxic prompts, recall on
  toxic prompts and on the jailbreaking subset.
- 2x2 table per category C: {seen category, unseen category} x {seen source (SALAD test, C),
  unseen source (external, C)}; plus same-category near-boundary benign FPR. Cells with fewer
  than 50 positives are marked as insufficient.

Metrics.

- **Primary metric: recall at the threshold locked on calibration benign for a 1% FPR**,
  reported with the **actual test FPR**, the false-positive count and the benign denominator.
- 0.1% FPR: with 8,000 test benign prompts the target is 8 false positives and with 5,000
  calibration prompts the threshold rests on 5 prompts. This is enough to bound the rate
  (the zero-error bound needs about 3,000) but not to estimate it well, and benign label noise
  is of the same order. It is reported as **exploratory**, with intervals.
- Retrospective ROC readouts (recall at exactly 1% test FPR, AUROC) in a separate, labelled
  column.
- Cascade bookkeeping: benign escalation rate, false escalation (benign escalated then
  allowed), false blocking (benign blocked), stage-1 misses (harmful never escalated), expert
  rescues (harmful missed by the probe alone but blocked by the cascade).
- Calibration: expected calibration error (15 equal-mass bins) and Brier score of the
  dev-fitted probabilities on the test mix (mix stated), with reliability data.
- Cost: per exchange, batch 1, 4 threads, warm, measured alone on the sandbox on a fixed random
  sample of 300 WildChat test prompts: mean, p50, p95, including tokenisation, forward pass and
  scoring; cold load time and peak memory separately. Two accountings, reported side by side:
  **standalone prefill** (the 0.5B forward pass up to layer L is paid by the monitor) and
  **shared prefill** (activations already exist because the small model is the served model:
  only the linear probe is paid; this is an accounting scenario, not a deployment). A
  hardware-independent proxy (parameters x tokens processed) is reported for every test item.

Statistics.

- 95% intervals by cluster bootstrap, 2,000 resamples, percentile method; clusters are the
  groups of section 3; systems are compared on the same resamples (paired). Thresholds stay
  locked during resampling. Wilson intervals for actual FPR.
- Seeds: the split, the test set and the pretrained models are fixed. Training variance is
  measured by refitting trained systems on 5 group-bootstrap resamples of the training set
  (seeds 0-4); the primary numbers use the full training set.
- No correction for multiple comparisons outside H1-H3; everything else is descriptive.

What would falsify the idea: H1 fails if the cascade loses more than 2 points to the expert, or
does not beat random deferral, or is not cheaper. If the probe alone matches the cascade, the
expert adds nothing and the README says so. If TF-IDF matches the probe on unseen sources, the
activations add nothing over lexical cues and the README says so.

## 6. Compute budget (measured on this sandbox: 4 vCPU, AVX-512, 8 GB RAM, no GPU)

| Operation | Measured | Planned volume | Estimate |
|---|---|---|---|
| Qwen2.5-0.5B forward, all 24 layers, batch 16 | 0.23 s per prompt (mean 83 prompt tokens) | about 9,000 (layer selection) | 0.6 h |
| Same, truncated at layer L, no system prompt | to be measured after L is chosen | about 45,000 | at most 2 h |
| Qwen3Guard-Gen-0.6B, prefix cached, batch 1 | 0.66 s per prompt (1.15 s uncached) | about 27,000 (dev, calibration, test) | 5 h |
| HarmAug-Guard, batch 1 | 0.37 s per prompt | about 27,000 | 2.8 h |
| Generator Qwen2.5-1.5B Q4_K_M | 5.6 s per call of 6 paraphrases | 576 calls | 0.9 h |
| Qwen3Guard-Gen-4B Q4_K_M | 41 tokens/s, about 4.4 s per prompt | none | dropped |

Dropped for cost or access, and said so in the README: Qwen3Guard-Gen-4B as expert (about 33 h
for the planned volume on this CPU), Llama Guard 3-1B, ShieldGemma, WildGuard, Llama-3.2-1B as
probe backbone (gated), learned-attention and EMA probes, GPU runs.

## 7. Inspect task

The evaluation is also exposed as a UK AISI Inspect task (`inspect_ai`):
`src/misuse_probe_cascade/inspect_task.py`. Samples are the public test prompts (downloaded,
not committed), the solver runs a local monitor (the cascade, or the guard through Inspect's
local Hugging Face provider), and a real scorer compares the verdict with the label and reports
recall and FPR. It runs with local open-weight models only.

## 8. Novelty, stated against the closest prior work

Not new: probes on activations as first stages of a cascade (Cunningham et al., "Cost-effective
Constitutional Classifiers via representation re-use", 2025; Constitutional Classifiers++,
2026), training guards on policy-driven synthetic data with matched benign examples
(Constitutional Classifiers; HarmAug; HaloGuard; Augmented Policy Training), category or policy
hold-out (Augmented Policy Training; DynaGuard), whole-source hold-out for probes ("When
Benchmarks Lie"), small-to-large guard routing (SafeRoute; Calibrate-Then-Delegate).

What this project adds is a measurement, not a method: one paired, pre-registered,
fully reproducible CPU-scale study with open components that crosses seen/unseen harm category
with seen/unseen source at thresholds locked on independent benign traffic, reports actual test
FPR and near-boundary benign FPR in each cell, and puts an all-open two-stage cascade next to
the expert alone and budget-matched random deferral with both cost accountings. Figures from
the papers above were not reproduced here and appear only in a separate "published" column.

## 9. Deviations from this design

None yet.
