## 0. Reading (hand-written; every figure it refers to is in the numbered sections below)

- **The three parts of H1 hold as pre-registered** (section 1): at the threshold locked for a 1%
  false-positive rate on WildChat, the cascade has a higher recall on the held-out benchmarks
  than the expert on all traffic and than random deferral, at less than half the expert's
  measured latency. The latency part holds on the pre-registered point estimate only: its
  bootstrap interval includes the 0.50 limit, and it is specific to this machine (section 4).
- **This does not mean the cascade is the better safeguard.** On benign prompts that only look
  harmful (OR-Bench hard, XSTest safe, JBB benign; section 6) the cascade blocks far more than
  both pretrained guards at their own locked thresholds. The probe, which carries most of the
  weight in the ensemble (section 15), may rely on topic more than on intent: the pattern is
  consistent with such a shortcut, but the cause was not tested. The threshold locked for 1% gave
  1.09% on WildChat test prompts; it does not transfer to a population rich in sensitive-but-legitimate requests.
- **The recall gain is uneven** (section 5): it is large on CatQA and OR-Bench toxic, which
  account for 167 of the 169 net detections gained over the expert, and on SALAD test, and absent on HarmBench and
  JBB-Behaviors, where the cascade equals the expert within noise. On ToxicChat (section 10),
  whose label is not this project's policy, the expert alone is clearly better on both recall
  and false positives.
- **H2 is refuted at the pre-registered 10-point size and H3 is not supported** (section 1, 7):
  withholding a category from probe fitting costs a few points on the held-out benchmarks, far
  more on the training source, and the paraphrased handwritten pairs do not recover it.
- **Matched benign rewrites did what they were meant to do, but only on their own kind**
  (section 13): they cut false positives on synthetic benign look-alikes and somewhat on
  OR-Bench hard, at no significant cost in recall, and did not help on XSTest safe, where the
  rate is not lower with them. Synthetic data did not raise the probe's recall either: the
  probe trained on real data only is as good on the held-out benchmarks.
- The 0.1% operating point (section 8) is exploratory, and the "allow fallback" control is not
  matched there (its scaled threshold blocks 8 calibration prompts instead of 5); the cascade's realised false-positive
  rate there is above the target, with an interval that still includes it.
- About one false positive in sixteen on WildChat is a clear harmful request or a jailbreak
  template and a third are borderline, in a single AI-assisted reading (section 16): the
  benign label of this proxy is imperfect.
