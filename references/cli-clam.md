# CLAM CLI 参考

仓库根目录：CLAM 仓库所在目录（推荐 `<ROOT>\CLAM`，但位置与文件夹名可由使用者指定；见 SKILL.md 的"默认项目布局"）。所有命令从该目录运行。

> 本文件提供 **CLAM-only 全流程**（第 1–7 步），也可作为 TRIDENT + CLAM 混合流程中的 CLAM 训练 / 评估部分。若使用 TRIDENT 特征，预处理见 [cli-trident.md](cli-trident.md)，热图操作见 [tools.md](tools.md) 的 `trident_heatmap.py`。

## 环境

- **不要**直接使用官方 `env.yml` 安装依赖（大多未锁定版本，会装成最新版导致运行报错）。创建 Python 3.10 环境后，按 [experience-notes.md](experience-notes.md) 的"环境与安装"以 [requirements-verified.txt](requirements-verified.txt) 为版本基准安装依赖；CLAM 无需 pip 安装，依赖就绪后从仓库根目录直接运行脚本。
- **首次使用前运行** [scripts/patch_clam.py](../scripts/patch_clam.py)：一键应用 skill 内置的全部 CLAM 增强（Windows 兼容修复 + 训练指标/曲线扩展），幂等可重跑；`--clam-root` 可指定仓库位置。
- PowerShell 选择 GPU：`$env:CUDA_VISIBLE_DEVICES="0"; python ...`（bash：`CUDA_VISIBLE_DEVICES=0 python ...`）。
- UNI / CONCH 编码器：从其 HuggingFace 页面下载 `pytorch_model.bin`，然后设置：

  ```powershell
  $env:CONCH_CKPT_PATH="checkpoints\conch\pytorch_model.bin"
  $env:UNI_CKPT_PATH="checkpoints\uni\pytorch_model.bin"
  ```

  CONCH 还需 `pip install git+https://github.com/MahmoodLab/CONCH.git`。

- `--source` 的查找**不递归**（`os.listdir`）。必须指向直接包含切片的目录；若数据目录按分组分子文件夹存放，应指向各个子文件夹，而非数据根目录。

## 第 1 步 — 分割 + 切块：`create_patches_fp.py`

```powershell
python create_patches_fp.py --source <含切片的目录> --save_dir .\results_patches --patch_size 256 --seg --patch --stitch
```

已核实参数：

| 参数 | 默认 | 用途 |
|---|---|---|
| `--source` | 必填 | 包含切片的目录（不递归） |
| `--save_dir` | 必填 | 输出根目录 |
| `--patch_size` | 256 | 切片边长（像素） |
| `--step_size` | 256 | 步长（设为小于 patch_size 可实现重叠） |
| `--seg` | 关 | 执行组织分割 |
| `--patch` | 关 | 提取切块坐标 |
| `--stitch` | 关 | 每张切片可选拼接 QC 图 |
| `--preset` | None | `presets/` 中的 `bwh_biopsy.csv`、`bwh_resection.csv` 或 `tcga.csv` |
| `--patch_level` | 0 | 提取切块的金字塔层级 |
| `--process_list` | None | 逐切片参数 CSV（两步工作流） |
| `--no_auto_skip` | 默认自动跳过 | 传该参数可**禁用**对已完成切片的跳过 |

输出在 `--save_dir` 下：`masks/`（分割 PNG）、`patches/<slide>.h5`（切块坐标，左上角）、`stitches/`（可选），以及 `process_list_autogen.csv`（列：`slide_id`、`process`，加逐切片分割/切块参数）。

两步工作流（QC + 逐切片调参）：

```powershell
# 1) 只分割，检查 masks/ 与自动生成的 CSV
python create_patches_fp.py --source <目录> --save_dir .\results_patches --patch_size 256 --seg
# 2) 复制 CSV，修改逐切片参数并把 process 置 0/1，然后用它切块
python create_patches_fp.py --source <目录> --save_dir .\results_patches --patch_size 256 --seg --patch --process_list .\results_patches\process_list_edited.csv
```

默认分割参数（可在 CSV 中逐切片修改）：`seg_level` -1（约 64x）、`sthresh` 8、`mthresh` 7、`close` 4、`use_otsu` False；轮廓过滤 `a_t` 100、`a_h` 16、`max_n_holes` 10；切块 `use_padding` True、`contour_fn` `four_pt`。

## 第 2 步 — 特征提取：`extract_features_fp.py`

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python extract_features_fp.py --data_h5_dir .\results_patches\patches --data_slide_dir <含切片的目录> --csv_path .\results_patches\process_list_autogen.csv --feat_dir .\results_features --batch_size 256 --slide_ext .svs
```

已核实参数：

| 参数 | 默认 | 用途 |
|---|---|---|
| `--data_h5_dir` | None | 切块坐标 `.h5` 所在目录 |
| `--data_slide_dir` | None | 原始切片所在目录 |
| `--csv_path` | None | 含 `slide_id` 列的 CSV（自动生成的 CSV 可直接用） |
| `--feat_dir` | None | 输出目录 |
| `--model_name` | `resnet50_trunc` | `{resnet50_trunc, uni_v1, conch_v1}` |
| `--batch_size` | 256 | GPU OOM 时调低（UNI/CONCH 更重） |
| `--target_patch_size` | 224 | 编码前将切片缩放到的尺寸 |
| `--slide_ext` | `.svs` | 切片扩展名（代码会从 `slide_id` 中去除） |
| `--no_auto_skip` | 默认不跳过 | 传该参数可**启用**对已完成切片的跳过 |

输出：`--feat_dir/h5_files/<slide>.h5`（特征 + 坐标）和 `--feat_dir/pt_files/<slide>.pt`（仅特征——训练时使用）。

特征维度：`resnet50_trunc` 1024、`uni_v1` 1024、`conch_v1` 512。

## 第 3 步 — 训练数据集布局

```
DATA_ROOT_DIR/<DATASET>/
    h5_files/<slide>.h5
    pt_files/<slide>.pt
```

数据集 CSV（如放在 `dataset_csv/`）至少需要 `case_id`、`slide_id` 和标签列：`case_id` 为患者 ID，一个患者可有多张切片（同一 `case_id` 可对应多行 `slide_id`），`slide_id` 全局唯一、**不含文件后缀名**，且必须与 `.pt` 文件的基本名一致（如 `.pt` 文件名为 `slide_001.pt`，`slide_id` 写 `slide_001`）。splits 按患者分层（同一患者不会跨 train/test）。示例：`dataset_csv/tumor_vs_normal_dummy_clean.csv`、`dataset_csv/tumor_subtyping_dummy_clean.csv`。

自定义任务需编辑 `main.py` / `eval.py` / `create_splits_seq.py`：构造 `Generic_MIL_Dataset(csv_path=..., data_dir=..., label_dict={...}, label_col='label', ignore=[])`，并把新任务名注册进 `--task` 选项。

**TRIDENT 特征 → CLAM 训练**：推荐 H5 直通——用 [scripts/patch_clam_h5_training.py](../scripts/patch_clam_h5_training.py) 给 `main.py` / `eval.py` 加 `--use_h5`，把 h5 放到 `data_dir/h5_files/`，训练/评估加 `--use_h5`；备选方案是用 [scripts/h5_to_pt.py](../scripts/h5_to_pt.py) 转成 `pt_files/`。详见经验笔记。

### 分类 vs 亚型任务的差异（splits / 训练 / 评估）

- **分类任务**（如肿瘤 vs 正常，2 类）：`label_dict` 为二分类映射，`n_classes=2`；训练时**不加** `--subtyping`。
- **亚型任务**（多分类，如 3 类亚型）：`label_dict` 为多类别映射，`n_classes=类别数`；splits 脚本中常用 `patient_voting='maj'`；训练时**必须加** `--subtyping`（`main.py` 中有 `assert args.subtyping`，漏加会直接报错）。
- **评估**：`eval.py` 没有 `--subtyping` 参数；只需在 `eval.py` 中配置好对应任务的数据集并传 `--task`，`--model_type` / `--embed_dim` 等须与训练一致。
- 切换任务时三个脚本要同步修改，不要只改命令行参数。

## 第 4 步 — Splits：`create_splits_seq.py`

```powershell
python create_splits_seq.py --task task_1_tumor_vs_normal --seed 1 --k 10 --label_frac 1.0 --val_frac 0.1 --test_frac 0.1
```

写入 `splits/<task>_<label_frac*100>/splits_{i}.csv`（每折含 train / val / test 三列）与 `splits_{i}_bool.csv`、`splits_{i}_descriptor.csv`（每折类别统计）。`--label_frac 0` 会生成 10/25/50/75/100% 标签比例。

**注意：这不是 K 折交叉验证，而是蒙特卡洛验证（Monte Carlo validation / repeated random subsampling）**：`--k` 表示重复 k 次独立的随机划分（按 `--val_frac` / `--test_frac` 抽取），各折测试集可以重叠，同一患者可能出现在多个折的测试集中；划分按患者分层，同一患者不会跨 train / val / test。报告结果时给出 k 次 split 的平均性能（± 标准差）。使用前应向用户说明该方法。**`--k` 不要固定为某个值**：应根据数据量合理选择（数据少时 k 不必过大，数据多时可适当减少或保持适中），并向用户说明选择依据。

## 第 5 步 — 训练：`main.py`

二分类：

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python main.py --drop_out 0.25 --early_stopping --lr 2e-4 --k 10 --exp_code task_1_tumor_vs_normal_CLAM_50 --weighted_sample --bag_loss ce --inst_loss svm --task task_1_tumor_vs_normal --model_type clam_sb --log_data --data_root_dir <DATA_ROOT_DIR> --embed_dim 1024
```

多分类亚型（加 `--subtyping`）：

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python main.py --drop_out 0.25 --early_stopping --lr 2e-4 --k 10 --exp_code task_2_tumor_subtyping_CLAM_50 --weighted_sample --bag_loss ce --inst_loss svm --task task_2_tumor_subtyping --model_type clam_sb --log_data --subtyping --data_root_dir <DATA_ROOT_DIR> --embed_dim 1024
```

- 分类任务：不加 `--subtyping`；亚型任务：**必须加** `--subtyping`（漏加会因 `assert` 直接报错）。

**长时间训练与监控**：医学数据单折训练时间可能持续数十分钟，不要用阻塞等待，也不要在折内中断或提示换模型。建议后台启动并把输出写入日志，定期查看日志与 `results/<exp_code>/<折>/` 下的 checkpoint / 曲线；**至少完成一整折（生成各指标曲线 PNG）后再提示是否更换模型或超参数**。CLAM 没有折内断点续训，中断需重跑该折。PowerShell 示例：

```powershell
$proc = Start-Process python -ArgumentList 'main.py --task ... --exp_code ...' -RedirectStandardOutput train.log -RedirectStandardError train_err.log -WindowStyle Hidden -PassThru
# 之后用 $proc.Id 或日志文件监控进度；训练完成后查看 results/<exp_code>/<折>/
```

关键参数（已核实）：

| 参数 | 默认 | 用途 |
|---|---|---|
| `--task` | — | `{task_1_tumor_vs_normal, task_2_tumor_subtyping}`（自定义数据集需扩展） |
| `--model_type` | `clam_sb` | `{clam_sb, clam_mb, mil}` |
| `--model_size` | `small` | `{small, big}`（`mil` 不使用） |
| `--embed_dim` | 1024 | 必须匹配编码器：1024（resnet/UNI）、512（CONCH） |
| `--k` | 10 | 蒙特卡洛随机拆分的次数（不是 K 折交叉验证；各折测试集可重叠） |
| `--k_start` / `--k_end` | -1 | 只跑部分折 |
| `--exp_code` | 必填 | 命名 `results/<exp_code>` |
| `--split_dir` | None | 使用已有 splits 而非重新生成 |
| `--data_root_dir` | None | 数据集文件夹的父目录（第 3 步布局） |
| `--lr` / `--max_epochs` / `--opt` | 1e-4 / 200 / adam | 训练计划 |
| `--drop_out` | 0.25 | 分类器 dropout |
| `--early_stopping` | 关 | 验证集平台期早停 |
| `--weighted_sample` | 关 | 采样时平衡类别 |
| `--bag_loss` | ce | `{ce, svm}` |
| `--inst_loss` | None | `{svm, ce, None}` 实例聚类损失 |
| `--no_inst_cluster` | 关 | 禁用聚类 |
| `--B` | 8 | CLAM 聚类的每类采样切片数 |
| `--bag_weight` | 0.7 | bag loss 相对 inst loss 的权重 |
| `--log_data` | 关 | tensorboard 记录 |
| `--testing` / `--label_frac` / `--seed` / `--reg` | — | 调试 / 部分标签 / 种子 / 权重衰减 |

**训练指标与曲线图（已扩展）**：每个 epoch 记录 train/val loss、error、AUC、balanced accuracy、precision/recall/F1（macro）与 specificity（macro），以及当前学习率；训练结束后输出：

- `results/<exp_code>/<折>/training_history.json` — 每折逐 epoch 历史（含最终 val/test 指标）。
- `results/<exp_code>/<折>/` 下每折按指标单独保存 300 dpi PNG：`train_val_loss.png`、`train_val_accuracy.png`、`val_auc.png`、`val_precision.png`、`val_recall.png`、`val_f1.png`、`val_balanced_accuracy.png`、`val_specificity.png`、`learning_rate.png`。
- `results/<exp_code>/` 下跨折汇总（均值 ± 标准差），同样按指标单独保存：`train_val_loss_summary.png`、`train_val_accuracy_summary.png`、`val_auc_summary.png`、`val_precision_summary.png`、`val_recall_summary.png`、`val_f1_summary.png`、`val_balanced_accuracy_summary.png`、`val_specificity_summary.png`、`learning_rate_summary.png`。
- `results/<exp_code>/training_histories.json` — 全折历史汇总。

可选学习率调度：`--lr_scheduler {none,cosine,plateau}`（默认 `none` 保持原行为；`cosine` = CosineAnnealingLR，`plateau` = ReduceLROnPlateau 依据验证损失）。`summary.csv` 新增 `test_balanced_acc` / `test_precision` / `test_recall` / `test_f1` 列。

结果存到 `results/<exp_code>`。tensorboard：`cd results/<exp_code>; tensorboard --logdir=.`。

### 创新与扩展（模型 / 损失 / 采样）

常规流程跑通后，可询问用户是否需要创新：模型架构（在 `models/` 下实现新模型类，并在 `utils/eval_utils.py` 的 `initiate_model` 与 `main.py` 中导入、添加 `--model_type` 分支与自定义参数）、损失函数（`--bag_loss` / `--inst_loss` 或自定义损失）、采样机制（`--weighted_sample` 等）。修改后先小规模验证再进全流程。

## 第 6 步 — 评估：`eval.py`

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python eval.py --k 10 --models_exp_code task_1_tumor_vs_normal_CLAM_50_s1 --save_exp_code task_1_tumor_vs_normal_CLAM_50_s1_cv --task task_1_tumor_vs_normal --model_type clam_sb --results_dir results --data_root_dir <DATA_ROOT_DIR> --embed_dim 1024
```

`--models_exp_code` 是 `--results_dir` 下已训练的折文件夹（如 `..._s1` = 种子 1 的折）。`--subtyping` 在评估时无影响。独立测试集需像 `main.py` 一样在 `eval.py` 中注册数据集。

注意：`eval.py` 本身没有 `--subtyping` 参数；评估前需在 `eval.py` 中配置好对应任务的数据集，且 `--model_type` / `--embed_dim` 等须与训练一致。

## 第 7 步 — 热图（CLAM-only）

> 若特征来自 TRIDENT，本步骤不适用；请改用 [scripts/trident_heatmap.py](../scripts/trident_heatmap.py)，操作说明见 [tools.md](tools.md)。下面只覆盖 CLAM-only 流程中的 `create_heatmaps.py`。

**制作 `create_heatmaps.py` 前，先询问用户三件事：基于哪些切片、用哪个训练得到的模型权重**（哪个 `exp_code` / 哪一折的 checkpoint）**、数据是否与训练时同一批**。CLAM 热图会重新提取特征；若与训练同批，需保证编码器和预处理参数一致，否则预测概率可能和训练 / 评估时不一致。确认后再准备配置文件：复制 `heatmaps/configs/config_template.yaml` 为自有配置并修改。重点修改内容（键名已对照模板核实）：

| 内容 | 配置键 |
|---|---|
| 热图结果保存位置 | `exp_arguments.raw_save_dir`（原始资产）、`production_save_dir`（成品热图）、`save_exp_code`（输出名称标签） |
| 哪些切片做热图（CSV） | `data_arguments.process_list`（slide_id 列表，可含分割/切块参数与标签）+ `data_dir`（切片目录） |
| 预处理方法（CSV） | `data_arguments.preset`（如 `presets/bwh_biopsy.csv`、`bwh_resection.csv`、`tcga.csv`）+ `slide_ext` |
| 类别标签映射 | `data_arguments.label_dict`（须与训练时的 label_dict 一致） |
| 模型权重地址 | `model_arguments.ckpt_path`（训练产物，见下） |

**权重地址**：训练结果在 `results/<exp_code>/s_{折}_checkpoint.pt`（每折一个）。`save_checkpoint` 只在验证损失下降时覆盖保存，因此该文件即该折的最佳权重。**不要默认使用第 0 折**：应选择训练 / 评估中验证指标最优的那一折（如 val AUC 最高 / val loss 最低），或由使用者明确指定；先检索 `results/<exp_code>/` 与 summary 确认，再置换 `ckpt_path`。

**编码器 / 模型参数**：`encoder_arguments.model_name` 必须与预处理 / 特征提取阶段所用 patch 编码器一致（如预处理用 `uni_v1`，热图也用 `uni_v1`）；`model_arguments` 的 `model_type` / `model_size` / `drop_out` / `embed_dim` 与训练一致。CLAM 热图目前只支持 `resnet50_trunc` / `uni_v1` / `conch_v1` 三种编码器。

- **热图会重新提取特征，并输出结果 CSV**（已核对源码）：`create_heatmaps.py` 从原始切片重新提取 patch 特征，并把各案例的 `Pred_*` / `p_*` 写入 `heatmaps/results/<process_list 或 save_exp_code>.csv`。标准 CLAM 不会直接读取预处理特征；若要概率与训练一致，需保证提特征与预处理一致，或改造代码复用预处理特征。
- **热图内部两次提特征**（已核对源码）：先以 `step_size = patch_size`（不重叠）提特征用于整片预测概率（结果 CSV）与粗略注意力，再用 `step_size = patch_size × (1 - overlap)`（重叠）提特征生成细化热图；两次使用同一编码器与同一 `patch_size` / `patch_level` / `custom_downsample`，仅 overlap 不同。因此"除 overlap 外与预处理一致"可行：`encoder_arguments` 与 `patching_arguments` 的关键参数设成与预处理相同，`overlap` 单独调大即可获得更细热图。
- 国内 / 离线环境：若模型权重无法联网下载，先询问用户是否有本地权重及路径，再据此配置——如 `uni_v1` / `conch_v1` 设置 `UNI_CKPT_PATH` / `CONCH_CKPT_PATH` 指向本地权重文件，方式可参考预处理阶段 TRIDENT 的 `local_ckpts.json` / `--patch_encoder_ckpt_path`。

**不要混淆内置示例**：CLAM 自带 `heatmaps/demo/`、`config_template.yaml`（肺部亚型演示）与 `heatmap_demo_dataset.csv`，只用于演示；制作自己的热图必须替换为实际路径与标签。

**sampled_patches 说明**：采样图按 `wsi_object.wsi.read_region(coords, patch_level, (patch_size, patch_size))` 保存。默认 `patching_arguments.patch_level: 0` 为最高倍率；`patching_arguments.patch_size` 可按需调整（如512 即 512×512）；采样数量/策略由 `sample_arguments.samples[].k` 与 `mode` 控制。挑选出的 patch 可用 HoverNet 分割细胞位置与种类，建议保持 `patch_level: 0` 并选用较大 `patch_size`。做 HoverNet 前，先用 [scripts/extract_slide_metadata.py](../scripts/extract_slide_metadata.py) 生成 slide JSON，再传给 `hovernet_segment.py --slide_metadata ... --sampling_source clam`；后续汇总与统计分析见 [scripts/aggregate_hovernet.py](../scripts/aggregate_hovernet.py) 和 [scripts/morphology_stats.py](../scripts/morphology_stats.py)。

**预测结果分析（热图 / eval 通用）**：热图结果 CSV 与 eval fold CSV 都可用 [scripts/analyze_predictions.py](../scripts/analyze_predictions.py) 分析。热图 CSV 列为 `label` / `Pred_*` / `p_*`，eval fold CSV 列为 `Y` / `Y_hat` / `p_*`；两者的 `p_*` 都表示各类别预测概率，脚本会自动识别并统一处理，支持二分类与多分类。注意 `--label_mapping` 必须与训练时的 `label_dict` 一致（`p_*` 索引来自训练 `label_dict`）。该脚本为便捷工具，**可能生成错误图像或指标**，使用后需人工抽检核对（详见经验笔记）。

然后从 CLAM 根目录运行：

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python create_heatmaps.py --config_file <your_config>.yaml
```

脚本把 `heatmaps/configs/` 与 `--config_file` 拼接。`--save_exp_code` 和 `--overlap` 可覆盖配置值。原始结果在 `heatmaps/heatmap_raw_results/`，成品热图在 `heatmaps/heatmap_production_results/`。

## 坑

- 两个 `--no_auto_skip` 含义相反：`create_patches_fp.py` **默认**跳过已完成切片（该参数禁用）；`extract_features_fp.py` **默认不**跳过（该参数启用）。
- 特征 CSV 必须有 `slide_id` 列；自动生成的 `process_list_autogen.csv` 可直接使用。
- `slide_id` 不应包含文件后缀名（如 `.svs`、`.ndpi`），否则会与特征文件名对不上而找不到文件。
- `--slide_ext` 默认 `.svs` —— 需按实际格式（`.ndpi`、`.tiff`…）设置。
- 优先使用 `.svs` 格式切片；使用其它格式时必须在 `--slide_ext` 中显式指定。
- `--embed_dim` 必须与提取特征所用的编码器匹配，否则训练失败。
- 未设置 `UNI_CKPT_PATH` / `CONCH_CKPT_PATH` 就使用 UNI/CONCH → 模型加载失败。
- `--source` 与 `--data_slide_dir` 不递归；传入直接包含切片的目录。
- 使用快速流水线（`*_fp.py`），不要用旧版 `create_patches.py` / `extract_features.py`。
- 亚型任务训练漏加 `--subtyping` → `main.py` 的 `assert` 直接报错；分类任务则不需要该参数。splits / 训练 / 评估三个脚本的任务配置要同步修改。
