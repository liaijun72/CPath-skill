<!--
CPath-skill 报告模板 2：HoverNet 核实例分割 + 形态学特征 + 组间统计。
使用方式：复制本文件，删除本段注释，把所有 {{...}} 占位符替换为实际项目内容；
脚本调用与参数以本 skill 的 scripts/ 和 references/experience-notes.md 为准。
隐私提示：不要填写真实患者姓名、机构名称、身份证号等敏感信息。
-->

# {{项目名称}}：细胞核实例分割与形态学统计分析报告

## 报告时间：{{报告日期}}

# 第一部分：细胞核实例分割

## 一、目的

对病理切片 / 采样 patch 进行批量细胞核实例分割与分类，生成可视化对比图，并输出单细胞实例表，供后续形态学统计分析。

## 二、技术架构

| 组件 | 技术选型 | 作用 |
|---|---|---|
| 分割模型 | `{{模型，如 hovernet_fast-pannuke}}` | 细胞核实例分割与分类 |
| 推理框架 | TIAToolbox 2.x `MultiTaskSegmentor`（或其它框架） | 模型推理与后处理 |
| 数据 | Pandas + NumPy | 结构化转换 |
| 可视化 | Matplotlib | 分割前后对比图与图例 |
| 序列化 | Joblib | 中间 `.dat` 结果 |

## 三、目标产物（与框架无关）

无论用 TIAToolbox 还是其它框架，最终都要产出：

1. 分割前后对比图（原始图 + 叠加图，颜色区分细胞类型，图例在图外右上角、不与图重叠）。
2. 单细胞实例表（`type` / `centroid` / `box` / `contour` / `prob`，坐标为原始 patch 像素）。
3. 分辨率信息衔接（由 slide metadata 和 `--sampling_source` 计算每张采样图的 mpp，用于换算物理单位）。

## 四、处理流程

```text
输入目录扫描 → API 核对 → 逐图分割 → 导出 .dat 与叠加图 → 汇总 → 统计
```

### 1. 输入质控

确认 sampled_patches 来自预期物理分辨率：CLAM 热图为 level-0 裁切；TRIDENT 热图为目标倍率裁切后 resize；图片无明显压缩伪影。

### 2. API 核对

```powershell
python check_tiatoolbox_api.py --tiatoolbox_root {{tiatoolbox仓库根目录}}
```

### 3. 核实例分割

```powershell
python hovernet_segment.py \
  --input_dir {{sampled_patches目录}} \
  --output_dir {{分割结果目录}} \
  --model {{模型}} \
  --weights {{本地权重路径}} \
  --slide_metadata {{slide_metadata.json}} \
  --sampling_source {{clam|trident}} \
  --device cuda
```

若分析 TRIDENT 热图采样图，还需加 `--trident_h5_dir {{features_dir}}`。输出：每张图一个 `.dat` 与 `_overlay.png`，并在分割结果目录生成按 slide 去重的 `_pixel_size.csv`。

### 4. 结果汇总与物理单位换算

```powershell
python aggregate_hovernet.py \
  --input_dir {{分割结果目录}} \
  --output_dir {{汇总目录}} \
  --format parquet \
  --pixel_size_csv {{分割结果目录}}/_pixel_size.csv
```

输出：`all_predictions.parquet`（全量）+ `preview.csv`（前几行）。

### 5. 组间形态学统计

```powershell
python morphology_stats.py \
  --input {{汇总目录}}/all_predictions.parquet \
  --group_col {{分组列，如 group}} \
  --out_dir {{统计结果目录}} \
  --test_method nonparametric \
  --percentile_range 1,99
```

## 五、细胞类型映射（示例）

| 类型 ID | 细胞类型 | 颜色 |
|---|---|---|
| 1 | Neoplastic Epithelial | 红 |
| 2 | Inflammatory | 黄 |
| 3 | Connective | 绿 |
| 4 | Dead | 黑 |
| 5 | Non-neoplastic Epithelial | 蓝 |

## 六、结果

### 1. 分割前后对比图

`{{插入 overlay.png 路径}}`

### 2. 汇总表列结构

| 列名 | 说明 |
|---|---|
| `type` | 细胞类型 |
| `centroid_x/y` | 质心（像素） |
| `box_*` | 边界框（像素） |
| `area` | 面积（µm²） |
| `major_axis_length` / `minor_axis_length` | 长轴 / 短轴（µm） |
| `roughness` | 粗糙度（无量纲） |

# 第二部分：形态学特征统计

## 一、目的

比较不同分组间细胞核形态学特征的差异，评估参数 / 非参数检验在病理数据中的一致性。

## 二、统计方法

| 方法 | 适用场景 |
|---|---|
| 参数检验（Shapiro-Wilk → Levene → ANOVA → t 检验） | 数据近似正态且方差齐 |
| 非参数检验（Kruskal-Wallis → Mann-Whitney U） | 数据右偏 / 长尾 / 组样本量不等（默认） |

> 默认用非参数检验；`--test_method auto` 会先做正态性与方差齐性检验，满足时才改用参数检验。

## 三、可视化

- 小提琴图（分组分布、中位数、IQR）
- KDE 密度曲线（`--percentile_range` 控制绘图截断，统计检验仍在全量数据上）

`{{插入 violin / kde 图路径}}`

## 四、统计结果表

`{{插入 statistical_results.csv 内容}}`

## 五、结果复核与结论

- 重点核对组间样本量、检验方法是否与数据分布匹配。
- 抽样查看 `overlay.png` 核对细胞轮廓与类型是否正确。
- 结论：`{{简要结论}}`

# 第三部分：应用场景

- 生物标志物筛选：识别与分组显著相关的形态学指标
- 方法学比较：参数 vs 非参数检验的一致性
- 论文图表：300 DPI 出版级图形与统计报告
