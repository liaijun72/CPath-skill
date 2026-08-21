# 工具、脚本与报告模板

本文件是 [SKILL.md](../SKILL.md) 的补充，用于任务具体涉及某个脚本或模板时查阅。脚本路径相对于 `CPath-skill/` 根目录。

## 脚本概览

| 脚本 | 用途 |
|---|---|
| [patch_clam.py](../scripts/patch_clam.py) | 一键应用全部 CLAM 增强（Windows 兼容 + 训练指标/曲线） |
| [patch_clam_h5_training.py](../scripts/patch_clam_h5_training.py) | 给 CLAM 训练/评估加 `--use_h5`，直接读 TRIDENT h5 |
| [h5_to_pt.py](../scripts/h5_to_pt.py) | TRIDENT h5 → CLAM `pt_files` |
| [analyze_predictions.py](../scripts/analyze_predictions.py) | 分析热图 / eval 预测 CSV，输出指标与图 |
| [hovernet_segment.py](../scripts/hovernet_segment.py) | 对 sampled_patches 做核实例分割 |
| [aggregate_hovernet.py](../scripts/aggregate_hovernet.py) | 汇总 HoverNet `.dat` 为分析表 |
| [morphology_stats.py](../scripts/morphology_stats.py) | 组间形态学统计检验与绘图 |
| [extract_slide_metadata.py](../scripts/extract_slide_metadata.py) | 读取切片 mpp / 倍率 / 层级信息 |
| [check_tiatoolbox_api.py](../scripts/check_tiatoolbox_api.py) | 只读核对本地 TIAToolbox HoverNet API |
| [trident_heatmap.py](../scripts/trident_heatmap.py) | 独立 CLAM 注意力热图，直接读 TRIDENT h5 |
| [trident_heatmap_template.yaml](../scripts/trident_heatmap_template.yaml) | `trident_heatmap.py` 的配置模板 |

## CLAM 补丁

### patch_clam.py

一键应用 skill 内置的全部 CLAM 增强，幂等可重跑，供任意 CLAM-master 副本使用。

```powershell
python <ROOT>\CPath-skill\scripts\patch_clam.py --clam-root <CLAM仓库根目录> --dry-run
```

- 不带 `--dry-run` 才实际写入；`--dry-run` 只预览会改动哪些文件。
- 修复内容：`extract_features_fp.py` / `vis_utils/heatmap_utils.py` / `utils/utils.py`（训练与验证 loader）的 `num_workers` 改为 0（**仅 Windows 生效**，Linux/macOS 自动跳过以保留并行加载）；`score2percentile` 处理二维 ref（全平台生效）。
- 训练扩展：逐 epoch 记录 train/val loss、error、AUC、balanced accuracy、precision/recall/F1、specificity 与学习率，并输出逐折和跨折曲线与 JSON；新增 `--lr_scheduler {none,cosine,plateau}`。

### patch_clam_h5_training.py

可选补丁，给 CLAM 的 `main.py` / `eval.py` 加 `--use_h5`，让 CLAM 直接读 `h5_files/<slide_id>.h5`，避免 h5→pt 转换。默认不启用，需用户要求后应用。

### h5_to_pt.py

TRIDENT h5 → CLAM `pt_files`，作为 H5 直通的备用方案。

```powershell
python <ROOT>\CPath-skill\scripts\h5_to_pt.py --h5_dir <TRIDENT特征h5目录> --output_dir <CLAM数据目录>
```

生成 `<output_dir>/pt_files/<slide_id>.pt`；`slide_id` 须与数据集 CSV 一致（不含后缀）。加 `--include_h5` 可同时把 h5 复制到 `<output_dir>/h5_files/`。

## 预测结果分析

### analyze_predictions.py

分析热图 / eval 预测结果 CSV，合并 splits 后输出指标与混淆矩阵、ROC、PR、校准曲线、DCA 图，支持二分类与多分类。

- 热图 CSV 列为 `label` / `Pred_*` / `p_*`；eval fold CSV 列为 `Y` / `Y_hat` / `p_*`。脚本会自动识别并统一处理。
- `--label_mapping` 必须与训练时的 `label_dict` 一致，不要依赖自动按字符串排序推断。
- 生成后必须人工抽检：打开混淆矩阵、ROC / 校准图，并与训练 / 评估 summary 比对后再采信。

## HoverNet / 核分割与形态学

采样图的 mpp 不能统一用切片 level-0 mpp：`extract_slide_metadata.py` 只提取 slide 信息，`hovernet_segment.py` 在分割时按 `--sampling_source` 计算每张 patch 的 mpp。CLAM 用 level-0 mpp，TRIDENT 用目标放大倍率 mpp。

调用顺序：

```text
check_tiatoolbox_api.py → extract_slide_metadata.py → hovernet_segment.py --slide_metadata/--sampling_source → aggregate_hovernet.py → morphology_stats.py
```

### check_tiatoolbox_api.py

只读检查本地 TIAToolbox 的 HoverNet API 是否仍与 `hovernet_segment.py` 兼容。上游更新后先运行：

```powershell
python <ROOT>\CPath-skill\scripts\check_tiatoolbox_api.py --tiatoolbox_root <tiatoolbox仓库根目录>
```

检查 `MultiTaskSegmentor` 的构造参数、`run()`/`predict()`、`output_type` 等；出现 FAIL 或明显 WARN 时先调整 `hovernet_segment.py`，不要直接批量推理。

### extract_slide_metadata.py

用 OpenSlide 读取切片的 mpp / 倍率 / 层级信息，只输出 slide 级 JSON，不处理 patch：

```powershell
python extract_slide_metadata.py --slides_dir <切片目录> --output slide_metadata.json
```

CLAM sampled_patches 直接来自 level-0 裁切；TRIDENT `trident_heatmap.py` 的 sampled_patches 是目标倍率裁切后 resize，`hovernet_segment.py` 通过 `--sampling_source trident --trident_h5_dir <features_dir>` 计算 mpp。

### hovernet_segment.py

对 sampled_patches 用 TIAToolbox 2.x `MultiTaskSegmentor` 做核实例分割，输出本 skill 生成的 `.dat` 预测与叠加图。

```powershell
python <ROOT>\CPath-skill\scripts\hovernet_segment.py --input_dir <sampled_patches目录> --output_dir <结果目录> --device cuda --weights <本地权重路径> --slide_metadata slide_metadata.json --sampling_source clam
```

- `--model` 可更换模型；优先使用 `--weights` 本地权重，联网下载可能失败。
- TRIDENT 采样图使用：`--sampling_source trident --trident_h5_dir <features_resnet50目录>`。
- `--mpp_csv` 仍作为手动覆盖入口保留；`--mpp` 作为所有图片同源时的快捷标量。
- 输出每张图一个 `.dat` 与 `_overlay.png`，并在输出目录生成按 slide 去重后的 `_pixel_size.csv` 供汇总脚本使用。

### aggregate_hovernet.py

把 HoverNet `.dat` 汇总为分析表（Parquet / Feather / CSV），并输出前几行 CSV 预览。

```powershell
python <ROOT>\CPath-skill\scripts\aggregate_hovernet.py --input_dir <分割结果目录> --output_dir <汇总目录> --format parquet --pixel_size_csv <分割结果目录>/_pixel_size.csv
```

- 优先使用 `--pixel_size_csv` 按 `.dat` 文件对应的 mpp 换算；没有 manifest 时可用 `--pixel_size_x/y` 给所有文件统一赋值。
- 分组固定为：按输入根目录第一级目录分组，并自动把 `label_Hypoharynx_pred_0` 清理为 `Hypoharynx`。

### morphology_stats.py

对汇总后的形态学特征做组间统计检验与绘图。

```powershell
python <ROOT>\CPath-skill\scripts\morphology_stats.py --input <汇总目录>/all_predictions.parquet --group_col group --out_dir <统计结果目录> --test_method nonparametric --percentile_range 1,99
```

- 默认非参数检验：≥3 组 Kruskal-Wallis、2 组 Mann-Whitney U；`--test_method auto` 先做 Shapiro-Wilk 和 Levene 检验。
- `--percentile_range` 仅控制绘图 x 轴范围，统计检验仍在全量数据上进行。

## 独立注意力热图

### trident_heatmap.py

独立 CLAM 注意力热图脚本，与 TRIDENT 预处理 / CLAM 训练解耦。直接读 TRIDENT h5（features + coords + attrs）推理注意力，按统一目标倍率画布绘制粗/细热图（切片 mpp 一致时可跨片比较），并统一倍率采样 patch（默认 512×512）。基于 TRIDENT 特征生成热图时使用本脚本；CLAM-only 全流程则使用 CLAM 自带的 `create_heatmaps.py`。采样图统一保存到 `<production_save_dir>/<save_exp_code>/sampled_patches/`；本脚本不再生成 `_pixel_size.csv`。

```powershell
python <ROOT>\CPath-skill\scripts\trident_heatmap.py --clam-root <CLAM仓库根目录> --config_file <配置YAML>
```

用法与推荐架构见 [experience-notes.md](experience-notes.md) 的"热图生成 → 推荐：TRIDENT 特征 + 独立脚本 trident_heatmap.py"。

### trident_heatmap_template.yaml

`trident_heatmap.py` 的配置模板，含 `model` / `data` / `heatmap` / `sample` 四块，没有 CLAM 预处理参数。

## 报告模板

- [trident_clam_report_template.md](../templates/trident_clam_report_template.md) — TRIDENT 预处理 + CLAM 建模/评估/热图的报告模板。
- [hovernet_report_template.md](../templates/hovernet_report_template.md) — HoverNet 核分割 + 形态学 + 组间统计的报告模板。

生成报告时复制对应模板，删除模板顶部注释，把所有 `{{...}}` 占位符替换为实际项目内容，并确保不含人员、机构等隐私信息。
