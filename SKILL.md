---
name: CPath-skill
description: >-
  Guide command-line workflows for whole-slide image (WSI) computational
  pathology with the local CLAM, TRIDENT, and TIAToolbox repositories: tissue
  segmentation, patching, patch/slide feature extraction, weakly-supervised MIL
  training/evaluation, heatmaps, and HoverNet cell segmentation plus morphology
  statistics. Use when the user works with WSI formats
  (.svs/.ndpi/.tiff/.mrxs), mentions CLAM, TRIDENT, TIAToolbox, HoverNet,
  病理切片 / 全切片图像 (WSI), 切块 (patching), 特征提取 (feature extraction),
  组织分割 (tissue segmentation), 细胞/核分割 (cell/nucleus segmentation),
  细胞形态 (cell morphology), slide embeddings, MIL/attention 模型, 热图
  (heatmaps), or asks to generate/run the CLI commands for these pipelines.
---

# CPath Skill — CLAM & TRIDENT 命令行工作流

为本地 CLAM / TRIDENT 仓库写出正确、可运行的命令行，执行并验证输出；所有命令从对应仓库根目录运行。开工前先读 [experience-notes.md](references/experience-notes.md) 和 [version-baseline.md](references/version-baseline.md)。概览、优点与使用限制见 [README.md](README.md)。

## 默认项目布局

推荐把本 skill、CLAM、TRIDENT 和数据放在同一个项目根目录 `<ROOT>` 下：

- 本 skill：`<ROOT>\CPath-skill`
- CLAM：`<ROOT>\CLAM`
- TRIDENT：`<ROOT>\TRIDENT`
- WSI 数据目录：由使用者指定，建议也在 `<ROOT>` 下

CLAM / TRIDENT 的位置和文件夹名不强制；生成命令时使用使用者提供的实际路径替换 `<ROOT>\CLAM` / `<ROOT>\TRIDENT`（补丁脚本用 `--clam-root` 指定 CLAM 路径）。迁移到其它电脑后，先向用户确认 skill、CLAM、TRIDENT、数据目录的真实位置，再替换 `<ROOT>`。

PowerShell 选择 GPU：`$env:CUDA_VISIBLE_DEVICES="0"; python ...`（bash：`CUDA_VISIBLE_DEVICES=0 python ...`）。

## 支持的两条流程

本 skill 同时保留两条完整流程，使用前先根据用户目标选择：

| 流程                | 预处理与特征                                                 | 训练 / 评估 | 热图                   | 适用场景                         |
| ----------------- | ------------------------------------------------------ | ------- | -------------------- | ---------------------------- |
| 推荐：TRIDENT + CLAM | TRIDENT seg → coords → feat，输出 h5                      | CLAM    | `trident_heatmap.py` | 需要更多编码器、统一目标倍率；mpp 一致时可跨切片比较 |
| CLAM-only         | CLAM `create_patches_fp.py` + `extract_features_fp.py` | CLAM    | `create_heatmaps.py` | 只想使用 CLAM，或已有 CLAM 特征 / 流程   |

两条流程的 splits / 训练 / 评估均使用 CLAM；HoverNet / 形态学后处理在两条流程后都可接。

## sampled_patches 的分辨率规则

后续 HoverNet 分析必须按每张采样图的实际 mpp 推理和换算，不能把切片的 level-0 mpp 直接套到所有采样图上：

- CLAM `create_heatmaps.py` 的 sampled_patches：从 level-0 直接裁切，mpp = 切片 level-0 mpp。
- `trident_heatmap.py` 的 sampled_patches：统一保存到 `<production_save_dir>/<save_exp_code>/sampled_patches/<tag>/<sample_name>`；从 level-0 裁切后 resize 到 `sample_size`，mpp = `mpp0 × patch_size_level0 / patch_size`。
- 先用 `extract_slide_metadata.py` 生成 `slide_metadata.json`；HoverNet 分割时传入该 JSON，并用 `--sampling_source` 选择 `clam` 或 `trident`。
- 汇总时用 `aggregate_hovernet.py --pixel_size_csv <hovernet结果/_pixel_size.csv>`；`_pixel_size.csv` 同样按 slide 记录。

## 工作流

1. 备份任何将被写入或覆盖的 WSI、CSV 与已有结果；确认编码器、GPU、模型权重可用性。
2. 确认采用哪条流程：默认推荐 TRIDENT + CLAM；若用户明确希望只用 CLAM，则走 CLAM-only 全流程。
3. 若选 TRIDENT + CLAM：分阶段执行 seg → coords → feat，同一 `--job_dir` 自动续跑；每步先确认参数、验证输出后再继续，`--task all` 仅用于稳定重跑。若选 CLAM-only：按 `create_patches_fp.py` → `extract_features_fp.py` 完成预处理与特征提取。
4. CLAM 训练前准备数据集 CSV（至少 `case_id` / `slide_id` / `label`），必要时从数据目录和映射生成，生成后先请用户确认；并在 splits / 训练 / 评估三个脚本中同步配置任务。TRIDENT h5 特征用 H5 直通直接喂给 CLAM；CLAM 自身特征直接使用 `pt_files`。
5. 训练是长时任务：后台运行并监控，至少完成一整折后再询问是否更换模型或超参数；随后评估。热图工具必须与特征来源匹配：TRIDENT h5 用 `trident_heatmap.py`；CLAM 自身特征用 `create_heatmaps.py`。
6. 常规流程完成后，询问用户是否需要创新扩展（模型 / 损失函数 / 采样机制）。
7. 可选 HoverNet / 核分割：热图生成 `sampled_patches` 后询问用户是否需要核实例分割与形态学统计；按上方“sampled_patches 的分辨率规则”确定每张图的 mpp，产出分割前后对比图、单细胞实例表，并换算为物理单位后再分组比较。
8. 完成后用 [templates/](templates/) 中的报告模板生成脱敏技术分析报告。

| 阶段                | 推荐：TRIDENT + CLAM                           | CLAM-only                                              |
| ----------------- | ------------------------------------------- | ------------------------------------------------------ |
| 预处理（分割 / 切块 / 特征） | TRIDENT（分阶段）                                | CLAM `create_patches_fp.py` + `extract_features_fp.py` |
| splits / 训练 / 评估  | CLAM                                        | CLAM                                                   |
| 热图                | `trident_heatmap.py` 读 TRIDENT h5           | `create_heatmaps.py` 读 CLAM 特征                         |
| 特征格式衔接            | H5 直通（`patch_clam_h5_training.py --use_h5`） | 直接使用 `pt_files`                                        |

## 快速开始

### 流程一：TRIDENT + CLAM

TRIDENT 分阶段预处理（数据根目录含子文件夹时加 `--search_nested`；建议先 `run_single_slide.py` 验证单张切片）：

```powershell
cd <ROOT>\TRIDENT
python run_batch_of_slides.py --task seg    --wsi_dir <数据目录> --job_dir .\trident_processed --gpus 0 --search_nested
python run_batch_of_slides.py --task coords --wsi_dir <数据目录> --job_dir .\trident_processed --mag 20 --patch_size 256 --gpus 0 --search_nested
python run_batch_of_slides.py --task feat   --wsi_dir <数据目录> --job_dir .\trident_processed --patch_encoder uni_v1 --mag 20 --patch_size 256 --gpus 0 --search_nested
```

### 流程二：CLAM-only 全程

CLAM 切块 + 特征（`--source` 不递归，必须指向直接包含切片的目录）：

```powershell
cd <ROOT>\CLAM
python create_patches_fp.py --source <含切片的目录> --save_dir .\results_patches --patch_size 256 --seg --patch
$env:CUDA_VISIBLE_DEVICES="0"; python extract_features_fp.py --data_h5_dir .\results_patches\patches --data_slide_dir <含切片的目录> --csv_path .\results_patches\process_list_autogen.csv --feat_dir .\results_features --batch_size 256 --slide_ext .svs
```

具体参数与后续步骤：TRIDENT 部分见 [cli-trident.md](references/cli-trident.md)；splits / 训练 / 评估 / CLAM 热图见 [cli-clam.md](references/cli-clam.md)。

## 关键约束

- 使用 TRIDENT 时，编码器与 `--patch_size` / `--mag` 的配对必须查 [cli-trident.md](references/cli-trident.md) 的表格，不得自行编造。
- TRIDENT `--overlap` 必须小于 `--patch_size`；`coords` / `feat` 在全新 `--job_dir` 会静默跳过；同 `--job_dir` 重跑即续跑，改 mag/patch/overlap/编码器会生成新目录。
- 离线或国内网络下先确认分割/编码器权重是否已配置到 `local_ckpts.json`；没有权重且无法下载时用 `--segmenter otsu`（纯 CPU）或提示先下载。
- 数据集 CSV 至少三列 `case_id` / `slide_id` / `label`；`slide_id` 全局唯一、不含文件后缀、与特征文件基本名一致；未提供 `case_id` 且 `slide_id` 唯一时可用 `slide_id` 作为 `case_id`。
- CLAM `--k` 是蒙特卡洛随机拆分的次数，不是 K 折交叉验证；取值应根据数据量选择，不固定为某个值。
- CLAM 的 splits / 训练 / 评估都要在脚本中配置任务并同步 `--task`；分类训练不加 `--subtyping`，亚型必须加；`eval.py` 没有 `--subtyping`。
- 热图工具必须与特征来源匹配：TRIDENT 特征用 `trident_heatmap.py`；CLAM 自身特征用 `create_heatmaps.py`。制作前先确认切片、模型权重和是否与训练同批数据，不要混用仓库 demo。
- 新模型必须注册后才能调用：`models/` 实现类 + `eval_utils.py` / `main.py` 导入分支 + argparse 参数。
- 训练长时任务后台运行、监控日志 / checkpoint，不要在折内中断；至少完成一整折后再询问是否换模型。
- 本 skill 基于 TRIDENT v0.3.2 与 CLAM master 编写，仓库更新后先按 [version-baseline.md](references/version-baseline.md) 复核。

## 环境与安装

- 先询问用户使用现有 Python 环境还是新建环境；若在现有环境安装包，记录并告知安装了哪些包、哪些已有包被升级或改动。
- CLAM / TRIDENT 使用 Python 3.10，不要直接照搬官方依赖清单；以 [requirements-verified.txt](references/requirements-verified.txt) 为版本基准，`torch` / `torchvision` 按 CUDA 另装。
- TRIDENT 在根目录 `pip install -e .`，大任务前 `trident-doctor --profile base`；CLAM 无需安装，首次使用前运行 `scripts/patch_clam.py`。
- HoverNet / 核分割使用独立 TIAToolbox 环境（Python 3.11，TIAToolbox 用本地仓库，`PYTHONPATH` 指向该仓库），依赖参考 [requirements-tiatoolbox.txt](references/requirements-tiatoolbox.txt)。

完整安装顺序与注意事项见 [experience-notes.md](references/experience-notes.md) 的"环境与安装"。

## 使用建议

- 开工前先读 [experience-notes.md](references/experience-notes.md) 和 [version-baseline.md](references/version-baseline.md)，确认仓库版本、环境、数据目录与 CSV 齐备。
- 每步先备份、先确认参数、先小规模验证（单张切片 / 单折），确认无误再批量。
- 涉及 HoverNet 前先运行 `scripts/check_tiatoolbox_api.py` 核对本地 TIAToolbox API。
- 离线 / 国内网络先确认本地模型权重，避免直接联网下载失败。

## 安全边界

除非用户明确要求，否则：

- 不删除、覆盖、移动用户的 WSI、CSV、标签、结果等数据；操作前备份，删除前先确认具体目标路径。
- 不对工作区之外的目录、用户主目录、盘符根目录做递归删除；不使用宽泛的 `rm -rf` / `Remove-Item -Recurse` 指向未核实的路径。
- 不修改 CLAM / TRIDENT 源码；应用补丁前先 `--dry-run`，且只改脚本能识别的目标文件。
- 不擅自安装、升级、降级 Python 包；只按用户确认的版本操作并记录变更。
- 不在未确认的情况下联网下载模型权重或运行会访问外部网络的命令。
- 不臆造 `label` / `case_id`；数据集 CSV 生成后先请用户确认。
- 不在训练折内中断，也不擅自切换模型或超参数。
- 不把命令用于本 skill 明确范围之外的无关任务或文件。

## 脚本与报告模板

所有脚本和报告模板的用途、关键参数与调用顺序见 [references/tools.md](references/tools.md)。高频入口：

- CLAM 增强补丁：`scripts/patch_clam.py`
- TRIDENT h5 → CLAM H5 直通：`scripts/patch_clam_h5_training.py`
- TRIDENT 热图：`scripts/trident_heatmap.py`
- CLAM-only 热图：CLAM 仓库 `create_heatmaps.py`
- HoverNet 流程：`check_tiatoolbox_api.py` → `extract_slide_metadata.py` 生成 slide JSON → `hovernet_segment.py --slide_metadata ... --sampling_source ...` → `aggregate_hovernet.py` → `morphology_stats.py`
- 报告模板：[templates/](templates/)

## 参考文档

- [cli-trident.md](references/cli-trident.md) — TRIDENT 任务、参数、编码器表、输出结构、续跑与坑。
- [cli-clam.md](references/cli-clam.md) — CLAM 切块、特征、数据集 CSV、splits、训练、评估、热图。
- [experience-notes.md](references/experience-notes.md) — 用户实战经验与偏好。
- [tools.md](references/tools.md) — 脚本与报告模板的详细说明。
- [requirements-verified.txt](references/requirements-verified.txt) — CLAM / TRIDENT 依赖版本基准。
- [requirements-tiatoolbox.txt](references/requirements-tiatoolbox.txt) — TIAToolbox / HoverNet 环境依赖快照。
- [version-baseline.md](references/version-baseline.md) — 本 skill 针对的仓库版本基线。
- [glossary.md](references/glossary.md) — 术语与概念速查。
