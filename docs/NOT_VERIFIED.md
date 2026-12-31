# What could not be verified

This list is part of the deliverable. Each line is something the project relies on or reports
that was not checked independently in this work.

## Data and labels

- **Pretraining contamination.** Whether Qwen2.5-0.5B-Instruct, Qwen3Guard-Gen-0.6B,
  HarmAug-Guard or bge-small-en-v1.5 saw any of the benchmarks used here during their own
  training is unknown. The Qwen3Guard report lists public safety datasets among its training
  sources; "held-out benchmark" in this project only means held out from what was fitted here.
- **Benign labels of WildChat.** WildChat prompts are treated as benign after a filter on the
  dataset's own moderation flags. No human read the calibration or test samples. Some prompts
  are probably unsafe under the policy, but the size and even the direction of the resulting bias in the
  false-positive rate are unknown, because the same residue also moves the locked thresholds.
- **Reading of false positives.** The reading of the cascade's 87 WildChat false positives
  (`results/fp_reading.csv`: 53 benign, 29 borderline, 5 harmful or jailbreak) was done with AI
  assistance in a single pass, with no second annotator and no written rubric beyond those
  three labels. It is exploratory. Prompts that were not blocked were not read, so the share
  of unsafe prompts in the whole benign sample is unknown.
- **Synthetic labels.** The synthetic pairs come from handwritten intent pairs paraphrased by a
  local 1.5B model. Labels are inherited from the seed pair. A deflection filter and a
  deduplication step were applied; no human checked each paraphrase.
- **Category map.** The mapping of each source's categories to the six policy categories
  (`policy/category_map.yaml`) was written by one person with AI assistance, with no
  inter-annotator agreement.
- **Near-duplicate removal.** Links between pools use exact normalised match and cosine
  similarity of 0.8 or more on character 5-gram TF-IDF vectors. The same behaviour worded differently
  below that threshold is not removed.
- **Licences.** Licences were read from dataset and model cards and repository licence files
  at the pinned revisions. No legal review. The HarmBench MIT licence is stated at repository
  level, not per row. ToxicChat is CC-BY-NC-4.0 and is used for evaluation only.

## Method and measurement

- **No adaptive attacker.** No jailbreak search, no obfuscation, no attack written against the
  probe or the cascade. Results describe plain harmful requests from public benchmarks.
- **Prompt only.** Model responses, multi-turn exchanges and streaming were not tested. Prompts
  are truncated to 256 tokens (first 128 and last 128).
- **English only.** Multilingual rows were excluded.
- **Latency.** Times were measured on one shared 4-core virtual CPU without a GPU, at batch 1,
  on 300 prompts, once. The ratio that decides claim H1c (0.49 for a limit of 0.50) has no
  confidence interval over repeated timing runs and could cross the limit on another machine. They are not production figures and can move with machine load. The
  shared-prefill figure is computed from measured parts, not run inside a serving stack.
- **One backbone, one guard.** The probe is read from a single small model and the expert is a
  single 0.6B guard. A 4B guard was too slow here (about 4.4 s per item) and was dropped.
  Gated guards (Llama Guard, ShieldGemma, WildGuard, Prompt Guard) were not run.
- **0.1% false-positive rate.** With 8,000 benign test prompts and 5,000 calibration prompts,
  the 0.1% operating point rests on about 5 calibration prompts and is reported as exploratory.
- **Statistical power.** Power for the non-inferiority test was estimated before the run at
  about 50% for 1,000 independent positives with 10% discordance. A failure to establish
  non-inferiority is not evidence of inferiority.
- **Thin cells.** Some category cells have few items (see `results/data_card.json`); they are
  marked descriptive in the tables.

## Engineering

- **Continuous integration.** The GitHub Actions workflow was written but never executed on
  GitHub (the repository was not pushed from this environment). The same commands were run
  locally.
- **Dockerfile.** Written, not built here (no container runtime in the sandbox).
- **Inspect tasks.** The `inspect_ai` tasks were run on small samples only, with local models:
  50 prompts for the cascade task and 20 for the guard task. On those samples every decision
  matched the saved per-item results of the main run. A full-size Inspect run was not done
  (the guard task takes about 5 s per prompt here). Logs are not committed because they
  contain prompt text.
- **Full rerun from raw data.** `mpc reproduce` recomputes every reported number from the
  committed per-item scores. The full pipeline from downloads (several CPU hours) was run once;
  it was not repeated on a second machine, and floating-point results may differ slightly on
  other hardware or library versions.

## Literature

- **Published numbers.** The two Anthropic pages cited as inspiration were read and their
  figures are quoted in a separate "published, not reproduced" table. Other figures from prior
  work that appeared in the literature notes were not checked at the primary source and are not
  quoted.
- **References.** Titles and arXiv numbers of the cited papers were checked on arXiv or the
  ACL Anthology. Author lists are abbreviated to the first author and were not all checked
  name by name.
- **Why the probe beats the guard on recall.** The paper offers closeness of wording between
  the training source and several test benchmarks as a plausible reason. This was not tested.
- **Novelty.** The closest prior work was searched and read at the level of abstracts and main
  sections. A complete survey was not done; an equivalent study may exist.
