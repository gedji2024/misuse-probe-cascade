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
  are certainly unsafe under the policy, which makes the measured false-positive rate an upper
  estimate of the true one and makes the locked thresholds slightly conservative.
- **Reading of false positives.** The reading of the cascade's WildChat false positives, if
  present in `results/`, was done with AI assistance by a single pass, with no second annotator.
  It is exploratory.
- **Synthetic labels.** The synthetic pairs come from handwritten intent pairs paraphrased by a
  local 1.5B model. Labels are inherited from the seed pair. A deflection filter and a
  deduplication step were applied; no human checked each paraphrase.
- **Category map.** The mapping of each source's categories to the six policy categories
  (`policy/category_map.yaml`) was written by one person with AI assistance, with no
  inter-annotator agreement.
- **Near-duplicate removal.** Links between pools use exact normalised match and cosine
  similarity of 0.8 or more on a small embedding model. The same behaviour worded differently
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
  on 300 prompts. They are not production figures and can move with machine load. The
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
- **Inspect tasks.** The `inspect_ai` tasks were run on a small sample only, with local models.
  Logs are not committed because they contain prompt text.
- **Full rerun from raw data.** `mpc reproduce` recomputes every reported number from the
  committed per-item scores. The full pipeline from downloads (several CPU hours) was run once;
  it was not repeated on a second machine, and floating-point results may differ slightly on
  other hardware or library versions.

## Literature

- **Published numbers.** The two Anthropic pages cited as inspiration were read and their
  figures are quoted in a separate "published, not reproduced" table. Other figures from prior
  work that appeared in the literature notes were not checked at the primary source and are not
  quoted.
- **Novelty.** The closest prior work was searched and read at the level of abstracts and main
  sections. A complete survey was not done; an equivalent study may exist.
