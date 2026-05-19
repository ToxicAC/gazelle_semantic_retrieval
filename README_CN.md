# Gazelle-guided Semantic Retrieval Correction

## 方法动机

Gazelle 的 `H_main` 通常已经能预测大致注视区域，但峰值可能落在物体边缘、背景、两个语义区域交界处，或者无明确语义的位置。本分支用 SemGaze 的目标语义标签训练一个轻量 semantic retrieval correction 分支，让模型在 Gazelle 已经给出的 gaze prior 附近检索更合理的 object-like target。

一句话版本：

Gazelle 预测应该在哪个区域搜索；CLIP 对齐的语义检索判断该区域附近哪个物体更合理；零初始化门控将语义先验用于最终注视热图纠偏。

## 与相关项目的关系

和 Gazelle 的关系：Gazelle 主分支不大改，head bbox 仍然通过 Gazelle 的 head prompt / mask conditioning 进入模型。语义分支只提供轻量纠偏。

和 Talk2DINO 的关系：这不是 detector 后处理。我们仍然学习 CLIP text query 与 dense visual feature 的对齐：

`S_label[h,w] = cosine(q_label, W_v F_head[h,w])`

不同点是这里使用 Gazelle 的 head-conditioned feature `F_head`，并使用 `H_main` 作为 gaze prior 去检索 vocabulary 中的语义候选。

和 SemGaze 的关系：SemGaze 提供 target semantic labels，用于训练 retrieval 和 dense semantic map。没有 semantic label 的原始 GazeFollow 样本仍然只用于 gaze heatmap loss。

## 数据划分

已知数据关系：

- 原始 GazeFollow train `A = 125557`
- SemGaze train_new `C = 108955`
- SemGaze val_new `D = 4499`
- Gaze-only unlabeled `A - (C union D) ≈ 12103`

训练：

- `C`: gaze loss + semantic retrieval loss + dense alignment loss
- `A - (C union D)`: gaze loss only
- `D`: validation only，不能进入训练

生成 mixed train split：

```bash
python3 gazelle_semantic_retrieval/data/build_mixed_split.py \
  --dataset-root /mnt/hdd/Dataset/gaze/gazefollow_extended \
  --semgaze-json-dir /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt \
  --output /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json
```

## 方法结构

1. Gazelle 主分支：

`image + head bbox -> H_main + F_head`

2. Semantic query bank：

`label -> prompt -> CLIP text embedding -> adapter -> q_label`

默认优先读取已经生成好的 `clip_semantic_text_embeddings.pt`，不在训练中重复跑 CLIP。

3. Heatmap-guided retrieval：

`H_main` 对 `F_head` 做 weighted pooling，得到 `z_gaze`。  
`z_gaze` 与 vocabulary label query 做 cosine retrieval，取 top-K。  
只对 top-K label 计算 dense semantic maps，并用 `H_main` overlap 重新加权得到：

`S_prior = weighted_sum(S_label_topk)`

4. Gated correction：

`H_final_logits = logit(H_main) + alpha * S_prior`

`alpha` 初始化为 `0`。如果语义检索没有帮助，模型可以退回 `H_main`。

## 实验

`A_oracle_label_correction`：使用 GT semantic label 得到 `S_gt` 并用于 correction，只验证语义 prior 上限。必须标注 `ORACLE_LABEL_CORRECTION = true`，不能作为真实推理结果。

`B_heatmap_guided_retrieval`：正式方案。训练和推理都不使用 GT label 构造 `S_prior`，也不会把 GT label 强制塞进 top-K。`S_prior` 必须来自 `H_main` 引导的真实 retrieval top-K。GT label 只用于 full-vocabulary retrieval CE，以及单独的 `S_gt` dense supervision。

默认 `debug_force_gt_in_topk: false`。只有显式设置 `debug_force_gt_in_topk: true` 时，代码才会把 GT label 塞入 top-K；这个开关只用于排查 retrieval 上限，不能用于主实验。

`C_random_embedding_ablation`：用随机 frozen embedding 替代 CLIP embedding，验证提升是否来自语义空间。

`D_learnable_embedding_ablation`：用 learnable label embedding，验证是否必须使用 CLIP semantic embedding。

## 指标

主定位指标仍然是：

- `AUC`
- `Min L2`
- `Avg L2`

同时报告：

- `AUC_main`, `MinL2_main`, `AvgL2_main`
- `AUC_final`, `MinL2_final`, `AvgL2_final`
- `delta_MinL2_final_vs_main`
- `delta_AvgL2_final_vs_main`

语义检索诊断：

- `Recall@1`, `Recall@5`, `Recall@20`
- `MultiRecall@1`, `MultiRecall@5`
- `GT_label_rank_mean`, `GT_label_rank_median`
- `retrieval_confidence_mean`

纠偏诊断：

- `gate_alpha`
- `percent_final_better_than_main`
- `percent_final_worse_than_main`
- `mean_L2_improvement`
- `median_L2_improvement`

Dense map 诊断：

- `S_gt_AUC`, `S_gt_MinL2`, `S_gt_AvgL2`
- `S_prior_AUC`, `S_prior_MinL2`, `S_prior_AvgL2`

当前 `RetrievalLoss` 是 full-vocabulary cross entropy：输入完整 vocabulary 的 `retrieval_scores`，正类使用 primary `semantic_label_id`。`semantic_multi_label_ids_eval` 只用于 Recall / MultiRecall 等评估指标。

## 学习率

默认使用 param groups：

- Gazelle decoder / head prompt / heatmap head: `lr_gazelle = 1e-4`
- retrieval head / text adapter / gate: `lr_retrieval = 1e-3`

如果关闭 `use_param_groups`，则统一使用 `lr = 1e-4`。

训练默认要求 `train_json` 指向已经生成的 mixed split。如果 `/mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json` 不存在，训练会直接报错；只有显式设置 `allow_semantic_only_fallback: true` 时才会退回 semantic-only train split，这个设置只建议临时 debug 使用。

## 运行命令

进入项目根目录：

```bash
cd /home/ftc/Code/Gaze/TXTGaze
export PYTHONPATH=$PWD:$PYTHONPATH
```

检查环境和数据：

```bash
python3 gazelle_semantic_retrieval/scripts/check_setup.py \
  --dataset-root /mnt/hdd/Dataset/gaze/gazefollow_extended \
  --semgaze-json-dir /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt \
  --vocab /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/vocabulary_semgaze.json \
  --clip-text-embeddings /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/clip_semantic_text_embeddings.pt \
  --mixed-train-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/train_mixed_retrieval_preprocessed.json
```

debug：

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/debug.yaml
```

训练 oracle：

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/A_oracle_label_correction.yaml
```

训练正式方案：

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/B_heatmap_guided_retrieval.yaml
```

训练 random ablation：

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/C_random_embedding_ablation.yaml
```

训练 learnable ablation：

```bash
python3 gazelle_semantic_retrieval/train.py \
  --config gazelle_semantic_retrieval/configs/D_learnable_embedding_ablation.yaml
```

评估：

```bash
python3 gazelle_semantic_retrieval/eval.py \
  --config ./experiments_retrieval/B_heatmap_guided_retrieval/config.yaml \
  --checkpoint ./experiments_retrieval/B_heatmap_guided_retrieval/checkpoints/best.pt \
  --test-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --output-dir ./experiments_retrieval/B_heatmap_guided_retrieval/eval_test
```

可视化：

```bash
python3 gazelle_semantic_retrieval/visualize.py \
  --config ./experiments_retrieval/B_heatmap_guided_retrieval/config.yaml \
  --checkpoint ./experiments_retrieval/B_heatmap_guided_retrieval/checkpoints/best.pt \
  --test-json /mnt/hdd/Dataset/gaze/gazefollow_extended/semgaze_txt/test_semgaze_preprocessed.json \
  --output-dir ./experiments_retrieval/B_heatmap_guided_retrieval/vis_test \
  --num-samples 32
```

汇总结果：

```bash
python3 gazelle_semantic_retrieval/scripts/collect_results.py \
  --experiments-dir ./experiments_retrieval \
  --output-csv ./experiments_retrieval/results.csv
```

## 注意事项

- 不使用坐标文本。
- 不使用 distance token。
- 不使用 angle token。
- 不使用 student distillation。
- 不使用 structure consistency。
- `alpha` 初始化为 `0`。
- `heatmap_guided_retrieval` 的 `S_prior` 不使用 GT label。
- GT label 只用于 retrieval CE 和 `S_gt` dense supervision。
- 只有 `oracle_label_correction` 才使用 GT label 纠偏。
- 如果 `H_final` 不超过 `H_main`，不能声称语义纠偏有效。
