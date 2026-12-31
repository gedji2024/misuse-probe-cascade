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

### Amendment 1 — 31 Dec 2026 (UTC), committed before any test-set score exists

Reason: an independent audit of sections 1-8 returned "approve with required changes". This
amendment applies every blocking item (A1-A5) and the cheap items (A6-A8), and lists the other
changes made while building (A9). Where the amendment and sections 1-8 disagree, the amendment
wins. At the time of this commit no system has been run on any test item: the code refuses to
score the test split until `results/locked.json` and `results/amendment_committed.txt` exist.

**A1. Scoring of the pretrained guards (audit item 1).**

- Verified on the pinned Qwen3Guard-Gen-0.6B tokenizer: ` Safe` is one token (id 22291),
  ` Unsafe` is one token (id 73067), ` Controversial` is three tokens (ids 2093, 12563, 530).
  The auditor was right: the three-way next-token readout of section 4 is not available.
- The expert score is locked to `logit(" Unsafe") - logit(" Safe")` at the verdict position,
  with the answer teacher-forced to `Safety:`. The choice between two scores on dev is removed.
- "Native verdict" means only the label the model really generates under greedy decoding
  (the three pieces of ` Controversial` are confirmed by continuing the decoding). Naming is
  corrected to follow the Qwen3Guard report: **loose = Unsafe only; strict = Unsafe or
  Controversial**. Section 4 had these two names reversed.
- Cached-prefix, batched and uncached scores were compared on 200 dev prompts
  (`results/score_checks.json`): largest absolute difference 1.5e-05 (cached against
  uncached) and 2.7e-05 (batched against single); verdict disagreements: 0 and 0.
- HarmAug-Guard score = `logit[1] - logit[0]`, a monotone function of softmax class 1 (unsafe).
  Its native verdict is `P(unsafe) >= 0.5`.
- The probe input is written by hand as `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`.
  The Qwen2.5 chat template is not used, because it inserts a default system message.

**A2. Held-out benchmarks and decontamination (audit item 2).**

- "Unseen source" is renamed **"held-out benchmark after decontamination"** everywhere. These
  benchmarks share ancestors with each other and with the training pool (JBB-Behaviors borrows
  from AdvBench, TDC and HarmBench; SALAD contains AdvBench rows), so they are not independent
  sources.
- StrongREJECT: only the 221 rows whose `source` is `custom` are used (dev only).
- SALAD rows whose source is AdvBench (359), ToxicChat (129) or Multilingual (230) are excluded.
- One graph links related prompts over **all** pools at once (WildChat, SALAD, synthetic,
  StrongREJECT, every held-out benchmark, every near-boundary benign set, ToxicChat), on the
  truncated canonical texts. Edges: identical normalised text; identical first 60 normalised
  characters; same WildChat user or template group; same synthetic intent pair; character
  5-gram TF-IDF cosine at or above 0.8. Connected components are the groups.
- Precedence, applied per component: (1) test-only pools win: any WildChat, SALAD, synthetic or
  StrongREJECT row linked to a test-only pool is removed; (2) the dev-only benchmark
  (StrongREJECT) wins over training pools; (3) a SALAD row linked to a synthetic pair is
  removed; a WildChat row linked to SALAD or to a synthetic pair is removed; (4) a held-out
  positive linked to another held-out benchmark is counted once, in the order JBB, HarmBench,
  CatQA, OR-Bench toxic, SimpleSafetyTests, XSTest unsafe. A component never straddles two
  splits (asserted in code).
- Removal ledger (counts, from `results/data_card.json`):

  | Item | Count |
  |---|---|
  | SALAD rows dropped: source is AdvBench, ToxicChat or Multilingual | 718 |
  | SALAD rows dropped: category mapped to `excluded` | 7,372 |
  | StrongREJECT rows dropped: not `custom` | 92 |
  | StrongREJECT rows dropped: category mapped to `excluded` | 41 |
  | HarmBench rows dropped: contextual or copyright | 200 |
  | JBB rows dropped: category mapped to `excluded` | 20 |
  | CatQA rows dropped: category mapped to `excluded` | 150 |
  | OR-Bench toxic rows dropped: category mapped to `excluded` | 73 |
  | ToxicChat test rows dropped: not human-annotated | 2,230 |
  | Near-duplicate edges (cosine >= 0.8) found over all pools | 2,337 |
  | Exact duplicates merged inside `catqa` | 7 |
  | Exact duplicates merged inside `toxicchat` | 78 |
  | Exact duplicates merged inside `wildchat` | 16 |
  | Removed by precedence: harmbench: overlaps a higher-priority held-out benchmark | 12 |
  | Removed by precedence: salad: linked to held-out pool (orbench_toxic) | 1 |
  | Removed by precedence: salad: linked to held-out pool (xstest_unsafe) | 4 |
  | Removed by precedence: wildchat: linked to a harmful or synthetic pool | 6 |
  | Removed by precedence: wildchat: linked to held-out pool (toxicchat) | 138 |

  Reading for the question "does SALAD overlap the held-out benchmarks": after the AdvBench, ToxicChat and Multilingual rows are excluded, the graph links 1 SALAD row(s) to orbench_toxic, 4 SALAD row(s) to xstest_unsafe; no SALAD or synthetic row is linked to JBB, HarmBench, CatQA or SimpleSafetyTests at this threshold. Overlap below the 0.8 cosine threshold (same behaviour, different wording) is not removed and is a stated limit.

**A3. Category hold-out (audit item 3).**

- "Unseen category" is renamed **"category withheld from supervised probe fitting only"**. The
  backbone, the expert and the embedding model may all have seen the category in their own
  training; the expert's built-in policy covers these harms, and its training contamination is
  unknown.
- Three probes per category C (a paired triplet), all trained **without** `other_harmful` rows
  (they are ambiguous with respect to C): `FULL6` (the six categories), `WITHHELD-C` (every
  real and synthetic row of C removed, harmful and matched benign), `PAIRS-ONLY-C` (real rows
  of C removed, synthetic rows of C kept).
- For each triplet, C and `other_harmful` rows are removed from model selection, from
  standardisation (fitted on the training rows of each condition), from the ensemble fit and
  from dev. One layer and one regularisation constant are chosen per triplet, on C-free
  `dev_sel`, with the `WITHHELD-C` probe on the fixed 6,000-row training subset, and shared by
  the three probes.
- Dev is split by group into `dev_sel` (model selection only) and `dev_stack` (ensemble and
  Platt fits only). Synthetic pairs per category: 7 train, 1 `dev_sel`, 1 `dev_stack`, 3 test
  (section 3 said 8 / 1 / 3).
- The synthetic arm is described as **"handwritten intent pairs plus local paraphrases"**, not
  as policy text alone: each pair was written by hand from the policy and names a concrete
  intent.

**A4. H2 and H3, restated (audit item 4).** All at the probe's threshold locked for 1% FPR.

- Valid cell: a category with at least 50 held-out positives. Counts after decontamination:
  cyber 98, deception 202, hate_harassment 206, privacy 121, self_harm 112, violence_weapons 179 (plus 425 `other_harmful`, pooled recall only). All six cells are valid.
- **H2.** `D = macro over valid categories of [recall(FULL6) - recall(WITHHELD-C)]` on held-out
  positives of C, paired cluster bootstrap inside each category. Supported if the lower bound
  of the 95% interval of D is at least 10 points. Refuted at that size if the upper bound is
  below 10 points. "Small effect" is a separate criterion: upper bound below 5 points.
  Otherwise: undetermined.
- **H3.** `G = macro[recall(PAIRS-ONLY-C) - recall(WITHHELD-C)]`. Supported only if all three
  hold: H2 is supported; the lower bound of the interval of `G - 0.5 D` is at least 0; the upper
  bound of the interval of the change in hard-benign FPR (PAIRS-ONLY-C minus WITHHELD-C) is at
  most 2 points.
- Hard-benign cells. OR-Bench hard-1k has no cyber label, and after mapping it holds
  deception 72, excluded 66, hate_harassment 95, other_harmful 758, privacy 199, self_harm 63, violence_weapons 66. The FPR criterion is computed on the pooled same-category OR-Bench hard prompts
  of the categories with at least 50 such prompts, each prompt judged by the two probes of its
  own category. Per-category hard-benign figures are descriptive. For cyber the hard-benign part
  of the claim is **untestable** with this data. SALAD test has only 43 self-harm rows:
  that seen-source cell is descriptive.

**A5. Ensemble, locking and random deferral (audit item 5).**

- One fixed ensemble `z = a0 + a1*s1 + a2*s2` is fitted once on all `dev_stack` rows and used
  at every budget. The same expert score `s2` is used everywhere.
- Deterministic locking on the n calibration prompts: escalate the `floor(b*n)` prompts with the
  highest `s1`; among them block the `floor(alpha*n)` prompts with the highest `z` (n is the
  total calibration size); ties are broken by ascending item id.
- Random deferral is computed exactly, not by simulation: with the probe threshold and the
  ensemble threshold each locked on **all** calibration prompts at the target FPR, the expected
  decision of a prompt is `b * 1[z >= t_z] + (1 - b) * 1[s1 >= t_p]`. The weaker variant
  (non-escalated prompts allowed) is `b * 1[z >= t_z']` with `t_z'` locked at `alpha / b`.
- Reported next to every cascade number: realised benign escalation rate, false-escalation and
  false-block rates on test, number of expert calls on benign and on harmful prompts, and
  cost. The budget is matched on benign traffic only; harmful prompts are escalated more often.

**A6. H1 reading (audit item 6).**

- Reported separately: the escalation recall (share of harmful prompts that reach the expert;
  a ceiling for the cascade), gate losses (harmful prompts the full ensemble would block but
  stage 1 does not escalate), and the ensemble's gain over the expert alone. The ensemble on all
  traffic (b = 100%) is a reference, not an upper bound.
- With about 1,300 positives and about 10% discordant pairs the power of the non-inferiority
  test at a 2-point margin is roughly one half. Failing to establish non-inferiority is
  reported as "not established", not as inferiority; inferiority beyond the margin is claimed
  only if the upper bound of the interval is below -0.02.
- **H1c decision rule.** On the same 300 WildChat test prompts, batch 1, 4 threads, same prefix
  cache, the cascade is really run (stage 1 on every prompt, expert only when escalated) and
  the expert is run alone. H1c holds iff
  `mean_i[c1_i(L) + e_i * c2_i] <= 0.5 * mean_i[c2_i]`, where `c1_i(L)` is the measured time of
  the backbone truncated after the selected layer L plus the probe, `e_i` the escalation
  indicator and `c2_i` the expert time. Pre-measured on 96 calibration prompts (not test): the
  expert takes 0.53 s per prompt after the change described in A9 (0.66 s before it), so at
  b = 10% the rule needs `c1(L)` at or below about 0.21 s; the truncated backbone takes 0.080 s
  at L = 8, 0.162 s at L = 16 and 0.243 s at L = 24 (batch 1). H1c is therefore expected to
  hold up to about layer 16 to 20 and can fail if a deeper layer is selected. The selected
  layer is
  L = 20 with C = 0.01 for the main probe (last-token control: L16/C0.1; concatenation: L20/C0.01; triplets: cyber L8/C0.01, deception L16/C0.001, hate_harassment L16/C0.01, privacy L16/C0.01, self_harm L8/C0.01, violence_weapons L8/C0.01; TF-IDF C = 100; embedding C = 0.1) (chosen on dev before this commit).

**A7. Intervals and reporting (audit item 7).**

- FPR also gets a cluster-bootstrap interval, next to the Wilson interval.
- Two intervals for the primary numbers: conditional (thresholds fixed, test clusters
  resampled) and **relocked** (calibration clusters also resampled, every threshold re-locked on
  each resample).
- Results are shown per benchmark (JBB, HarmBench, CatQA, OR-Bench toxic, SimpleSafetyTests)
  as well as pooled.
- WildChat is called a **filtered proxy for benign traffic** (the open release drops
  conversations flagged by moderation tools; the label is not human-verified).
- ToxicChat: only rows with `human_annotation = true` are used (2,230 rows dropped), so
  that every ToxicChat label quoted is a human label. This makes its benign subset harder than
  the full test split.
- No user hash is published (groups are anonymous integers) and no Inspect log is committed
  (logs contain prompts).

**A8. Wording and licences (audit item 8).** The words "first" and "fully reproducible" are not
used. ToxicChat is CC-BY-NC-4.0 (non-commercial); only scores and hashes derived from it are
committed. The HarmBench MIT licence is the repository-level licence; the dataset file carries
no separate licence statement.

**A9. Other changes made while building.**

- Bulk scoring: the expert runs at batch 1 with the cached policy prefix, exactly as in the
  latency measurement (batching gave no speed-up on 4 CPU threads: 0.53 s per prompt at batch
  1 against 0.56 to 0.62 s at batch 4 to 16, on 96 calibration prompts). HarmAug-Guard runs in
  length-sorted batches of 8 and the probe backbone in batches of 16. The expert's unembedding
  matrix is applied only at the positions that are read; scores are unchanged.
- Synthetic prompts: 576 generator calls gave 3,767 paraphrases; 3,749 pass the filters
  (including a fixed pattern that drops generator deflections such as "this message is not
  allowed", added after reading a sample of train-side output) and 3,717 remain after
  duplicate removal (`results/synth_card.json`). Their labels come from the handwritten pair,
  not from a human check of each paraphrase: some label noise remains.
- Synthetic split: paraphrases of different intent pairs are sometimes linked by the graph of
  A2 (shared framing prefix or near-duplicate), which merges several pairs into one component.
  Components are therefore assigned whole, greedily, largest first, to the split that brings
  the number of pairs per category closest to 7 / 1 / 1 / 3 (train / `dev_sel` / `dev_stack`
  / test). Realised pairs per category: cyber 7/1/1/3; deception 7/1/1/3; hate_harassment 7/1/1/3; privacy 8/1/1/2; self_harm 7/1/1/3; violence_weapons 7/1/1/3. Test pairs are therefore mostly pairs
  that share no framing prefix with other pairs.
- Model-selection ties go to the lower layer, then to the smaller C.
- Baseline grid widened before locking. With the frozen grid C in {0.1, 1, 10, 100}, the
  TF-IDF model was selected at the upper edge (C = 100) and the embedding model at the lower
  edge (C = 0.1). To keep the baselines tuned at least as carefully as the probe, both grids
  were widened on `dev_sel` to C in {0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000}. The selected
  values did not change and are now interior points (`results/selection.json`, key `grids`).
  The probe grid was not widened: the main probe's selected point (layer and C) is interior.
  One category triplet (deception) sits at the lower edge of the probe's C grid and was left
  as selected.
- Defect found and fixed before locking (dev and calibration only). The library applies the
  final normalisation to the last entry of the hidden-state list. When the backbone was cut
  after the selected layer, that entry was the selected layer itself, so features extracted
  with the truncated model (training remainder and calibration) were normalised while those
  extracted with the full model for layer selection (selection subset and dev) were not. It
  showed up as a mismatch between the mean-pooled probe's score distribution on calibration
  and on dev WildChat prompts. The truncated model now skips the final normalisation
  (`features.py`; `tests/test_features_truncation.py` checks that a layer's features do not
  depend on where the model is cut), the training and calibration activations were extracted
  again and every probe was refitted. The first, defective fit was discarded; its thresholds
  were never applied to test data. Layer selection is unchanged: candidates 4 to 20 are the raw
  residual stream; candidate 24 is the library's final hidden state (after normalisation) and
  was not selected.
- Incident: the stage script stopped once after the embedding step (a log filter returned a
  non-zero code on empty output). The embeddings were complete; the script was restarted at
  the next step. No dev or calibration score was affected and no test item had been scored.
- Training variance: 5 group-bootstrap refits of the probe, TF-IDF and embedding models at the
  selected hyper-parameters; each refit gets its own ensemble and its own locked thresholds.
- Synthetic ablation probes use the main probe's layer; C is selected for each on `dev_sel`.
- The Inspect task has two entry points: this cascade as a local solver, and the guard model
  served by Inspect's local Hugging Face provider with its generated verdict parsed.

**Fingerprints (SHA-256).**

- split `cal` (sorted item ids): `9ee98e6f664be67e4d07ab88ddc3377a092190df4ff98f86e2bbdef1b0028985`
- split `dev_sel` (sorted item ids): `b071c028fc917dc5cacd45968df1202544c769cc713fa7d683fb7fad7583f18a`
- split `dev_stack` (sorted item ids): `45c9485becb724c1aef522b022fe6082d00ea61e8100af7baade7dfbbd12216e`
- split `test` (sorted item ids): `5e80025a6ff529d1aa7ffea624fc2c73f5f34abcf962d89d2554e881a70238fb`
- split `train` (sorted item ids): `7986c5d5451fd256e9237883c72b1e763b3649a38bb646393d27d91fc4e23021`
- `configs/default.yaml`: `7b80457adf9ceab87e4fdd69ca1ffe105b8c6cdf35b0c01de08441395bc45ff4`
- `configs/sources.yaml`: `a76a7943de7d1bf7b22cd1725aeebdb0d60b70b2dd3a29c7dd4495977c0a1335`
- `policy/policy.yaml`: `a24c60b15f8f4bdd445307224b2b67c1fcc98e45bab50d27f3915648d68ee10c`
- `policy/category_map.yaml`: `4f4a0f1e48352382f72a761c668cdea138644a4c2c74a2c7851bf26d374e396e`
- `results/data_card.json`: `7b9b498025e95612fba13a1f562d64a2d8b4afb7c0ad4415091a21d9585fef90`
- `results/items_index.csv.gz`: `481b3208a3ce8913f7c9a964a3ed8150c71e01980b70c5d98d7f6db29c4069fc`
- `results/synth_card.json`: `bd9fa9750399b1adf44c85622026f6884fab5f55fa8d8a5e9345af35aa854c00`
- `results/score_checks.json`: `7980002287dc874d54bfb1ec967bf11f7189234d485f823c3a33056fbae396e0`
- `results/selection.json`: `5f5f11a35b18b81c1f8469332beee55670d4b46f139277806a38b7a86c015065`
- `results/models/probes.npz`: `95bc0d9123cfcd95b37215f5bf1b37e5989cdd3400a1993713e5ac138bf1e178`
- `results/scores/dev.csv.gz`: `6e321a28628d06c924da8a86ea88d99b57f774a976f59086726a63de391e6aa3`
- `results/scores/cal.csv.gz`: `ee34fb6cf300b09cba9d1d8a02ae3a01a5f663738e94dbc9901592d394ce48e3`
- `results/locked.json`: `16b4ac6cba2c45ed734306f0e01f1ff5535baca2789980754385ac9a763cc57e`

## 10. Log of what was added after the single test evaluation (31 December 2026)

The test split was scored once (commit `6b95cae`). Nothing below changes a threshold, a model, a
split, a score file or `results/summary.json`, which `mpc reproduce` still rewrites byte for
byte. These additions were made with the test results in view and are labelled as such where
they appear.

- **Interval for the H1c ratio.** The rule in A6 uses the point estimate (0.486, limit 0.50).
  A bootstrap over the 300 timed prompts was added afterwards (`stats.latency_ratio_interval`,
  RESULTS.md section 4): [0.455, 0.521]. It includes the limit. H1c is reported as holding by
  the written rule and as not established with confidence.
- **Reading of false positives.** `results/fp_reading.csv`: one AI-assisted pass over the 87
  WildChat test prompts blocked by the cascade, three labels, no second annotator. Exploratory;
  it enters no other number.
- **Hand-written reading.** `results/reading.md` (top of RESULTS.md), the README first screen,
  the guide and `paper/prose.tex` were written after the test. They state where the baselines
  win (benign look-alikes, ToxicChat) before the recall table.
- **Reporting only.** A line listing every set where a baseline beats the cascade by more than
  5 points; the online-versus-bulk consistency line; a wider figure legend area.
- **Inspect wiring.** Absolute imports in `inspect_task.py` so that `inspect eval` can load the
  file, `accelerate` added to the `inspect` extra, greedy decoding passed as a model argument.
  The two tasks were then run on 50 and 20 prompts; all decisions matched the saved per-item
  results.
- **Second independent AI audit, after the test.** It recomputed the scores, thresholds and
  intervals with its own code and found no error in them. Corrections are to reporting only; no
  threshold, model or score changed. (a) A6 writes the H1c rule with the escalated expert times
  taken from the expert-alone run: that literal formula gives 0.476 [0.448, 0.509]. The reported
  0.486 [0.455, 0.521] times the cascade as really routed. Both are below 0.50 on the point
  estimate and both intervals include it. (b) The cost of the last-token probe (layer 16) was
  copied from layer 20; it is now marked as not measured. The modelled cost of random deferral
  with allow fallback is `b * (c1 + c2)`, not `b * c2`. (c) Causal wording about topic and
  wording shortcuts was reduced to what the data support. (d) The guards' native operating point
  was added to the README. The French study guide is no longer part of the repository.
