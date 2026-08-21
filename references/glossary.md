# 术语与概念

本文件统一本 skill 中容易混淆的术语。文档中若出现同一概念，均以这里为准。

## 数据与路径

| 术语 | 含义 | 备注 |
|---|---|---|
| `<ROOT>` | 项目根目录 | 推荐把 `CPath-skill`、`CLAM`、`TRIDENT` 和数据放在同一目录下 |
| `slide_id` | 切片唯一标识 | 不含文件后缀，必须与特征文件基本名一致 |
| `case_id` | 患者 ID | 一个 `case_id` 可对应多个 `slide_id` |
| `label` | 分类/亚型标签 | 数据集 CSV 必需列之一 |
| `group` | HoverNet 形态学分析中的分组列 | 可由父文件夹名或文件 stem 生成 |

## TRIDENT 预处理

| 术语 | 含义 | 备注 |
|---|---|---|
| `seg → coords → feat` | TRIDENT 分阶段流水线 | 依次完成组织分割、patch 坐标提取、特征提取 |
| `--mag` | TRIDENT 目标放大倍率 | 应与编码器要求的 `patch_size` 配对 |
| `patch_size` | 目标倍率下的 patch 像素尺寸 | 编码器各有推荐值，不可任意组合 |
| `patch_size_level0` | 每个 TRIDENT patch 在 level-0 上的像素步长 | 存于 h5 的 `coords` attrs |
| `level0_magnification` | 切片 level-0 名义放大倍率 | 存于 h5 attrs |
| `target_magnification` | 特征提取目标放大倍率 | 存于 h5 attrs |
| `local_ckpts.json` | TRIDENT 本地模型权重配置 | 分割、patch 编码器、slide 编码器各有对应文件 |
| `otsu` | 无需权重的纯 CPU 分割回退方案 | 离线且无 `hest` 权重时使用 |

## 特征格式

| 术语 | 含义 | 备注 |
|---|---|---|
| `h5_files/<slide_id>.h5` | TRIDENT / CLAM 特征文件 | 含 `features` 和 `coords` |
| `pt_files/<slide_id>.pt` | CLAM 训练默认读取的 pt 特征 | CLAM 自身特征提取会同时生成 h5 与 pt |
| H5 直通 | CLAM 直接读 h5 而不转 pt | 用 `patch_clam_h5_training.py --use_h5` 启用 |
| `h5_to_pt.py` | TRIDENT h5 转 CLAM pt | H5 直通的备用方案 |

## 热图与采样 patch

| 术语 | 含义 | 备注 |
|---|---|---|
| `sampled_patches` | 热图阶段按注意力分数选出的 patch 图片 | 可进入 HoverNet 分析 |
| `sample_size` | `trident_heatmap.py` 采样图输出像素尺寸 | 默认 512，控制输出分辨率 |
| `unified_patch_size` | `trident_heatmap.py` 统一画布的基础块大小 | `auto` 表示使用 TRIDENT `patch_size` |
| `_pixel_size.csv` | HoverNet 输出给 aggregate 的 mpp 清单 | 由 `hovernet_segment.py` 按 slide 去重生成；`extract_slide_metadata.py` 只输出 slide JSON，不再生成该文件 |
| `patch_mpp` | 采样图 resize 后的 µm/px | `mpp0 × patch_size_level0 / patch_size` |
| `level-0 mpp` | 切片 level-0 的 µm/px | 仅 CLAM 未 resize 的 sampled_patches 直接使用 |

## HoverNet / 形态学

| 术语 | 含义 | 备注 |
|---|---|---|
| `.dat` | 核实例分割结果文件 | 本 skill 约定的 joblib 字典格式 |
| `aggregate_hovernet.py` | 把 `.dat` 汇总为分析表 | 需要 `--pixel_size_csv` 做物理单位换算 |
| `morphology_stats.py` | 组间形态学统计与绘图 | 默认非参数检验 |
| `check_tiatoolbox_api.py` | 只读核对 TIAToolbox HoverNet API | 上游更新后先运行 |

## 通用提醒

- 不要混淆 `patch_size`、`patch_size_level0`、`sample_size` 和 `unified_patch_size`。
- 不要把切片 level-0 mpp 直接套到已经 resize 的采样图上。
- 热图工具必须与特征来源匹配：TRIDENT 特征用 `trident_heatmap.py`，CLAM 特征用 `create_heatmaps.py`。
