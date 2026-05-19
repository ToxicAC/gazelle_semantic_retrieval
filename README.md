# Gazelle-guided Semantic Retrieval Correction

## Motivation

Gazelle's `H_main` is usually a strong gaze heatmap, but its peak can still land on object boundaries, background, ambiguous semantic borders, or regions without a clear object meaning. This branch adds a compact semantic retrieval correction module that uses SemGaze target labels during training and CLIP-aligned vocabulary retrieval during inference.

One sentence:

Gazelle predicts where to search; CLIP-aligned semantic retrieval identifies what object-like region lies there; a zero-initialized gate corrects the final gaze heatmap.

## Relation To Existing Projects

Relation to Gazelle: the Gazelle main branch is kept intact. The head bbox still enters through Gazelle's head prompt / mask conditioning. The semantic branch only provides a lightweight correction prior.

Relation to Talk2DINO: this is not detector post-processing. We still learn text-to-dense feature alignment:

`S_label[h,w] = cosine(q_label, W_v F_head[h,w])`

The difference is that this branch uses Gazelle's head-conditioned feature `F_head` and `H_main` as the gaze prior for semantic retrieval.

Relation to SemGaze: SemGaze provides target semantic labels for retrieval and dense map supervision. Original GazeFollow samples without semantic labels are still useful for gaze heatmap loss only.

## Data Split

Known counts:

- Original GazeFollow train `A = 125557`
- SemGaze train_new `C = 108955`
- SemGaze val_new `D = 4499`
- Gaze-only unlabeled `A - (C union D) ≈ 12103`

Training:

- `C`: gaze + semantic retrieval + dense alignment losses
- `A - (C union D)`: gaze loss only
- `D`: validation only

Build the mixed train split:

```bash
python3 gazelle_semantic_retrieval/data/build_mixed_split.py \
  --dataset-root /mnt/hdd/Dataset/gaze/gazefollow_extended \
  --semgaze-json-dir /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt \
  --output /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json
```

## Experiments

`A_oracle_label_correction`: GT semantic label oracle. It uses the GT label map for correction and only tests the upper-bound correction potential of a known semantic prior. It is not a real inference setting.

`B_heatmap_guided_retrieval`: main method. Training and inference do not use the GT label to build `S_prior`, and the GT label is not forced into top-K. `S_prior` comes from real `H_main`-guided retrieval. GT labels are only used for full-vocabulary retrieval CE and separate `S_gt` dense supervision.

By default, `debug_force_gt_in_topk: false`. Forcing GT labels into top-K is only available through the explicit debug flag `debug_force_gt_in_topk: true`; it is an upper-bound/debug tool and must not be used for the main experiment.

`C_random_embedding_ablation`: random frozen label embeddings.

`D_learnable_embedding_ablation`: learnable label embeddings.

## Metrics

Main localization metrics:

- `AUC`
- `Min L2`
- `Avg L2`

Reported for both branches:

- `AUC_main`, `MinL2_main`, `AvgL2_main`
- `AUC_final`, `MinL2_final`, `AvgL2_final`
- `delta_MinL2_final_vs_main`
- `delta_AvgL2_final_vs_main`

Extra diagnostics:

- `Recall@K`, `MultiRecall@K`
- `GT_label_rank_mean`, `GT_label_rank_median`
- `gate_alpha`
- `S_gt` and `S_prior` gaze metrics

`RetrievalLoss` is currently full-vocabulary cross entropy over `retrieval_scores`, with the primary `semantic_label_id` as the positive class. Multi-label ids are used for evaluation metrics such as `MultiRecall@K`.

## Learning Rates

The default optimizer uses parameter groups:

- Gazelle decoder / head prompt / heatmap head: `lr_gazelle = 1e-4`
- retrieval head / text adapter / gate: `lr_retrieval = 1e-3`

If `use_param_groups` is disabled, the shared fallback learning rate is `lr = 1e-4`.

Training now requires `train_json` to point to the generated mixed split. If `train_mixed_retrieval_preprocessed.json` is missing, `train.py` raises `FileNotFoundError`. The semantic-only fallback is disabled unless `allow_semantic_only_fallback: true` is explicitly set for temporary debugging.

## Commands

```bash
cd /home/ftc/Code/Gaze/TXTGaze
export PYTHONPATH=$PWD:$PYTHONPATH
```

Check setup:

```bash
python3 gazelle_semantic_retrieval/scripts/check_setup.py \
  --dataset-root /mnt/hdd/Dataset/gaze/gazefollow_extended \
  --semgaze-json-dir /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt \
  --vocab /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json \
  --clip-text-embeddings /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt \
  --mixed-train-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json
```

Debug:

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/debug.yaml
```

Train oracle:

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/A_oracle_label_correction.yaml
```

Train main method:

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/B_heatmap_guided_retrieval.yaml
```

Train ablations:

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/C_random_embedding_ablation.yaml

python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/D_learnable_embedding_ablation.yaml
```

Evaluate:

```bash
python3 gazelle_semantic_retrieval/eval.py \
  --config ./experiments_retrieval/B_heatmap_guided_retrieval/config.yaml \
  --checkpoint ./experiments_retrieval/B_heatmap_guided_retrieval/checkpoints/best.pt \
  --test-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --output-dir ./experiments_retrieval/B_heatmap_guided_retrieval/eval_test
```

Visualize:

```bash
python3 gazelle_semantic_retrieval/visualize.py \
  --config ./experiments_retrieval/B_heatmap_guided_retrieval/config.yaml \
  --checkpoint ./experiments_retrieval/B_heatmap_guided_retrieval/checkpoints/best.pt \
  --test-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --output-dir ./experiments_retrieval/B_heatmap_guided_retrieval/vis_test \
  --num-samples 32
```

Collect:

```bash
python3 gazelle_semantic_retrieval/scripts/collect_results.py \
  --experiments-dir ./experiments_retrieval \
  --output-csv ./experiments_retrieval/results.csv
```

## Notes

- No coordinate text.
- No distance token.
- No angle token.
- No student distillation.
- No structure consistency loss.
- `alpha` is initialized to `0`.
- `heatmap_guided_retrieval` does not use the GT label to build `S_prior`.
- GT labels are only used for retrieval CE and `S_gt` dense supervision.
- Only `oracle_label_correction` uses GT label correction.
- If `H_final` does not outperform `H_main`, do not claim semantic correction works.
