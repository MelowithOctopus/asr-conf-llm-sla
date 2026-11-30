# Beyond Plain Transcripts: ASR Confidence for Lightweight LLM Speaking Assessment

**Haowei Ji, Wenwen Lu, Subinuer Maimaitituerxun, Gulinigeer Abudouwaili, Aishan Wumaier, and Wayit Abliz** (corresponding author)  
School of Computer Science and Technology, Xinjiang University

Can a text-only speaking scorer use information already present in ASR output? This repository implements the paper's controlled comparison on four Speak & Improve tasks. G1 scores the transcript; G2 also receives a one-line confidence summary. Two additional P3 conditions isolate the effect of placing low-confidence tags next to particular words. The strongest improvement from G2 on Dev occurred on P3. On blind Eval, overall RMSE changed from 0.392 to 0.388, with a paired interval crossing zero.

## Data and software

Request the **Speak & Improve Corpus 2025** directly from Cambridge University Press & Assessment and accept its licence. Use the official Whisper-small pre-normalization CTMs. Preprocessing reads the scored recording lists, word/confidence columns and question metadata. Keep the corpus and all derived examples, predictions, fitted coefficients and checkpoints in private storage. The MIT licence covers this repository's original software. The corpus and the Qwen model each have their own terms. [Official corpus and access agreement](https://researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025) · [Corpus paper](https://doi.org/10.17863/CAM.114333) · [Qwen model](https://huggingface.co/Qwen/Qwen3.5-2B)

From the repository root, use this layout (the official ZIP is also supported).

```text
data/speak_and_improve/reference-materials/
    annotations/     {split}-trans-ref.json, {split}-notrans-quesonly.json when supplied
    flists.flac/     {split}-sla-P{1,3,4,5}.tsv
    pre-norm/        {split}-sla-P{1,3,4,5}.ctm
    sla-marks/       part-level marks; overall marks when supplied
asr_conf/
    prepare.py, prompts.py        scored-unit joins, CTM features and exact prompts
    model.py, train.py, infer.py  paired LoRA endpoints and continuous prediction
    fusion.py, score_io.py        linear baselines and frozen model application
    gold.py, evaluate.py          private reference join, metrics and paired intervals
configs/model.json               neural training recipe
tests/                           synthetic protocol checks
work/                            locally generated, private
```

The original run used Linux and one BF16-capable RTX 3090 per neural job. Use two environments to match the archived GPU and CPU library versions. The reference GPU build used CUDA 12.8. The full-attention layers use SDPA and the gated-delta layers use the Transformers fallback; use the pinned stack without optional fused linear-attention extensions.

```bash
python3.12 -m venv .venv-model
.venv-model/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.venv-model/bin/python -m pip install -r requirements.txt

python3.10 -m venv .venv-analysis
.venv-analysis/bin/python -m pip install -r requirements-analysis.txt
.venv-analysis/bin/python -m unittest discover -s tests
```

## Inputs

One example represents one submission and one scored part. P1 and P5 join the listed short answers by numeric question order and retain each question. A listed recording with no recognized words receives `[no speech recognized]`. P3 and P4 each use one recording. Only the ASR provides the response words. The official annotations supply the question text.

For P3, the G3 and G4 prompt has the following exact line order. Braces denote fields supplied at runtime. Inline tags follow the corresponding word, separated by a space.

```text
Task: Speak & Improve Part 3 (Opinion Presentation)
Prompt: {question}
ASR confidence summary: mean={mean:.2f}, std={std:.2f}, p10={p10:.2f}, p25={p25:.2f}, lt0.5={pct_05:.1f}%, lt0.8={pct_08:.1f}%, lt0.9={pct_09:.1f}%
Word confidence tags: [very-low] (<0.50), [low] (0.50-0.80); unmarked words >=0.80.
Transcript: {tagged_asr_words}
```

G2 uses the summary line and plain transcript; G1 uses just Task, Prompt and Transcript. P4 uses the task line `Task: Speak & Improve Part 4`. For P1 and P5 the task line names the part, followed by the optional summary, then a block of three lines per question (`Q{number}`, `Prompt: {question}`, `Transcript: {asr_words}`). Blocks are separated by a blank line. The string constructors are in [prompts.py](asr_conf/prompts.py).

The seven features pool all recognized words within the part. They use the mean, population standard deviation, linearly interpolated 10th and 25th percentiles, and fractions strictly below 0.50, 0.80 and 0.90. Only the text summary converts fractions to percentages and rounds. Empty parts use per-part means from nonempty Train examples. The length baseline adds the recognized word count, number of listed recordings and number of nonempty recordings.

| P3 condition | Training input | Input at evaluation |
|---|---|---|
| G3 | Tags at their observed word positions | Aligned tags |
| G4 | Fixed shuffled positions per recording and training seed | Three independently shuffled placements |
| G3_on_G4 | Reuse the trained G3 endpoint | The same three placements used for G4 |

For training seeds 1011, 2022 and 3033, G4 uses shuffle seeds 7001, 7002 and 7003 respectively. Each fixed training placement is reused across all four epochs. Dev uses 8001–8003 and Eval uses 9001–9003. For each recording, the generator is seeded with the string `{shuffle_seed}/{recording_id}` and shuffles a list containing the observed number of very-low, low and unmarked positions, in that initial order. The markers are encoded with the ordinary model vocabulary.

## Reproduce Tables II and III

Run these commands from the repository root. The default experiment comprises 30 endpoints: G1/G2 for four parts and G3/G4 for P3, each at three paired seeds. To select one training job, append e.g. `--part P3 --group G2 --seed 1011`. Group comparisons and linear fits require the complete predictions for the relevant groups.

```bash
CPU=.venv-analysis/bin/python
GPU=.venv-model/bin/python
CORPUS=data/speak_and_improve
PREP=work/prepared
CKPT=work/checkpoints

# Train/Dev only. Resolve and preserve the same base snapshot for training and inference.
"$CPU" -m asr_conf.prepare --corpus "$CORPUS" --output "$PREP"
"$GPU" -m asr_conf.train --data "$PREP" --output "$CKPT"
"$GPU" -m asr_conf.infer --data "$PREP" --checkpoints "$CKPT" --split dev --output work/dev_raw.csv

# Nested Dev cross-validation, the Train-only L+C reference, and full-Dev freeze.
"$CPU" -m asr_conf.fusion fit --data "$PREP" --raw work/dev_raw.csv \
  --oof work/dev_linear.csv --lock work/linear_lock.json
"$CPU" -m asr_conf.evaluate --gold "$PREP/dev.jsonl" --raw work/dev_raw.csv \
  --linear work/dev_linear.csv --out work/dev_results

# Only after the full-Dev freeze, construct blind inputs and apply the saved endpoints.
"$CPU" -m asr_conf.prepare --corpus "$CORPUS" --output "$PREP" --split eval
"$GPU" -m asr_conf.infer --data "$PREP" --checkpoints "$CKPT" --split eval --output work/eval_raw.csv
"$CPU" -m asr_conf.fusion apply --data "$PREP" --raw work/eval_raw.csv \
  --lock work/linear_lock.json --out work/eval_linear.csv

# Final scoring by an authorized licence holder, after all predictions are fixed.
"$CPU" -m asr_conf.gold --corpus "$CORPUS" --output work/eval_gold.csv
"$CPU" -m asr_conf.evaluate --gold work/eval_gold.csv --raw work/eval_raw.csv \
  --linear work/eval_linear.csv --out work/eval_results
```

`--model` accepts a local directory or the public model ID. Pass `--revision` with the same Hub commit to both neural commands for an immutable download, or retain a local snapshot. The endpoints bind the base files, model configuration and prepared Train file by SHA-256. An interrupted run can resume from the last completed epoch. Raw output CSVs contain one continuous prediction for each submission, part, group, training seed and applicable shuffle index.

The model pools the final unpadded text position and applies a single FP32 linear map from 2048 to 1. The loss is example-level MSE. Predictions remain continuous and unclipped. LoRA uses rank 16, scale parameter 32 and dropout 0.05 on the seven projection types listed in [the configuration](configs/model.json). AdamW shares a learning rate of 0.0001 across all trainable parameters, with weight decay 0.01, cosine decay, 10% warmup and gradient norm limit 1. Each epoch shuffles the canonical IDs with seed `training_seed + 1009 * epoch` (epochs 1–4). Each update block of 32 is stably sorted by input length and split into microbatches of eight. The final short block is normalized by its actual size. Length is bounded at 1024 with truncation disabled.

For G1 calibration, fit an affine map on the seed-averaged G1 score per part. Fusion uses that score and seven unrounded confidence features. The five outer folds share the same sorted submission IDs across parts; all standardization and Ridge strength selection take place in the fitting partition. The inner grid is 1000, 100, 10, 1 and 0.1. Full-Dev coefficients are frozen for blind application. L+C fits on Train; it uses no neural predictions.

Read `metrics.csv` and `paired_bootstrap.csv` under the chosen results directory. Table II uses seed-averaged neural predictions (`A_single`); Overall averages the four part scores of each complete submission. In Table III, the three training predictions are averaged **within each shuffle**. RMSE is the square root of the mean squared error across submissions and shuffles, and PCC is the mean of the three per-shuffle correlations. Averaging shuffled predictions before scoring gives a different estimand. Paired percentile intervals resample submissions 10,000 times with seed 2026, sharing each draw across conditions.

## Manuscript benchmarks

The following numbers are transcribed at the precision printed in the manuscript. CASA is the published multimodal reference. For audio-based reproduction, follow the CASA authors’ implementation and data instructions. [CASA paper](https://arxiv.org/abs/2608.13101) · [Authors' implementation](https://github.com/aalto-speech/CASA)

**Table II.** RMSE by speaking part and Overall, with Overall PCC on Eval. Dev contains 438 complete submissions and Eval contains 300.

| System | Dev P1 | P3 | P4 | P5 | Overall | Eval P1 | P3 | P4 | P5 | Overall | Eval PCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L+C (RidgeCV) | .535 | .522 | .548 | .483 | .417 | .538 | .494 | .583 | .515 | .422 | .759 |
| G1 raw | .498 | .496 | .540 | .454 | .384 | .511 | .500 | .517 | .503 | .392 | .796 |
| G2 raw | .496 | .486 | .549 | .450 | .382 | .500 | .491 | .521 | .502 | .388 | .800 |
| G1 cal | .492 | .487 | .538 | .455 | .378 | .526 | .500 | .518 | .507 | .397 | .796 |
| G1 + 7-Dim Stats | .491 | .480 | .535 | .447 | .373 | .510 | .481 | .527 | .501 | .390 | .803 |
| CASA raw (reference) | .475 | .478 | .506 | .437 | .369 | .473 | .459 | .483 | .441 | .363 | .824 |
| CASA + G1 (reference) | .466 | .460 | .497 | .421 | .355 | .473 | .459 | .479 | .454 | .364 | .828 |
| CASA + G2 (reference) | .467 | .458 | .499 | .420 | .356 | .466 | .457 | .479 | .456 | .363 | .828 |

In the manuscript's paired contrasts, G2 reduced RMSE on Dev P3 and Eval P1 and increased it on Dev P4. Score fusion reduced Eval RMSE relative to G1 cal on P1 and P3. For these comparisons, the 95% interval excludes zero before rounding.

**Table III.** Uncalibrated P3 ablation.

| Input condition | Dev RMSE | Dev PCC | Eval RMSE | Eval PCC |
|---|---:|---:|---:|---:|
| G1 raw | .496 | .747 | .500 | .683 |
| G2 raw | .486 | .757 | .491 | .695 |
| G3 | .489 | .751 | .485 | .701 |
| G4 | .493 | .751 | .482 | .705 |
| G3_on_G4 | .493 | .750 | .490 | .695 |

## Citation

Replace the manuscript citation with the final proceedings entry when the publication details are available.

```bibtex
@unpublished{ji_beyond_plain_transcripts,
  title  = {Beyond Plain Transcripts: {ASR} Confidence for Lightweight {LLM} Speaking Assessment},
  author = {Ji, Haowei and Lu, Wenwen and Maimaitituerxun, Subinuer and
            Abudouwaili, Gulinigeer and Wumaier, Aishan and Abliz, Wayit},
  note   = {Manuscript}
}
```

Please also cite the dataset: Cambridge University Press & Assessment (2025), *The Speak & Improve Corpus 2025*, and the corpus paper by Kate Knill, Diane Nicholls, Mark J. F. Gales, Mengjie Qian and Pawel Stroinski. [Corpus citation](https://doi.org/10.17863/CAM.114333)
