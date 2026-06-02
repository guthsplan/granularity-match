# CPFN Experiment Plan

This branch should not jump straight to training a prompt-field model. The first
question is whether SAM2 can generate the right boundary from cross-view cues.

## Current Claim

The long-term learning target is:

```text
(Is, Ms, It) -> (A_plus, A_minus, L) -> SAM2 -> M_hat_t
```

where:

- `Is`: source image
- `Ms`: source query mask
- `It`: target image
- `A_plus`: positive prompt field
- `A_minus`: negative prompt field
- `L`: mask-input logit prior
- `M_hat_t`: final SAM2 mask

This is a good direction, but only after confirming that SAM2 candidates contain
the correct mask often enough.

## Things To Clarify Before Training

1. **GT definition**

   `Mt` must be the visible target-view correspondence of the exact source
   mask. It is not an object category mask and not merely the same semantic
   instance.

2. **Candidate generation bottleneck**

   If the correct mask is not in the SAM2 candidate pool, a learned ranker or
   prompt-field loss cannot recover it. Measure candidate oracle first.

3. **Feature scope**

   Start with MASt3R/DINO heatmaps as prompt sources. Do not mix DINOv2,
   MASt3R, support geometry, and learned prompt fields in the first experiment,
   otherwise failures will be impossible to attribute.

4. **BEF status**

   B/E/F are empirical prompt sources, not final methods. Treat them as cue
   generators whose candidates can be measured and later used as model inputs.

5. **SAM2 availability**

   `sam2` is not installed in the current `segmast3r` environment at the time
   this plan was written. The first code path should therefore accept precomputed
   candidate masks/IoUs and fail clearly if SAM2 generation is requested before
   SAM2 is installed.

## Experiment Order

### E0. Candidate Oracle

Generate candidate masks from several prompt sources:

```text
H_B -> SAM2 candidates
H_E -> SAM2 candidates
H_F -> SAM2 candidates
optional FastSAM/global candidates
```

Store one JSONL row per source-target query:

```json
{
  "sample_id": "manual_000001",
  "case_type": "desk_clutter",
  "prompt_source": "F",
  "candidate_ious": [0.04, 0.68, 0.22],
  "candidate_scores": [0.71, 0.63, 0.52]
}
```

Metrics:

- `OracleIoU@K = max_i IoU(C_i, Mt)`
- `Top1IoU = IoU(C_argmax_score, Mt)`
- `Success@0.5`
- `Success@0.7`
- breakdown by `case_type` and `prompt_source`

Decision:

- high oracle, low top-1: train ranker/selector
- low oracle: improve prompts/candidate generation
- high oracle, high top-1: training can wait

### E1. Training-Free Selector

Select among SAM2 candidates using only:

- SAM2 score
- MASt3R pooled similarity
- heatmap mean over candidate
- prompt source id

This gives the baseline gap between oracle and simple selection.

### E2. Lightweight Candidate Ranker

Train a small MLP over candidate-level features.

Targets:

```text
y_i = IoU(C_i, Mt)
```

Loss:

```text
L_soft = KL(softmax(IoU_i / tau) || softmax(score_i))
L_rank = max(0, margin - score_good + score_bad)
L = L_soft + 0.5 * L_rank
```

Only move to CPFN if candidate generation is still weak or if ranker features
need learned prompt fields.

### E3. CPFN Prompt Field

Train:

```text
(Is, Ms, It) -> A_plus, A_minus, L
```

Initial losses:

```text
L_pos = FocalBCE(sigmoid(A_plus), Y_plus)
L_neg = FocalBCE(sigmoid(A_minus), Y_minus)
L_prior = Dice(sigmoid(L), Y_prior) + BCE(sigmoid(L), Y_prior)
```

Add candidate-aware KL only after the fields produce usable prompt locations.

## W&B Usage

Use W&B if installed and logged in. Keep it optional.

Suggested project:

```text
granularity-match-cpfn
```

Suggested run names:

```text
E0_oracle_sam2_BEF_manual_v001
E1_selector_mast3r_manual_v001
E2_ranker_manual_v001
E3_cpfn_scannetpp_pretrain_v001
```

Log:

- metrics by split
- metrics by case type
- metrics by prompt source
- sample visualizations for worst cases
- config knobs: prompt source, K, thresholds, SAM2 multimask settings

Use offline mode when the server has no network:

```bash
WANDB_MODE=offline
```

Then sync later:

```bash
wandb sync wandb/offline-run-*
```
