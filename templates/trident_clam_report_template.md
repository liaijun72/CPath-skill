<!--
CPath-skill 报告模板 1：TRIDENT 预处理 + CLAM 建模/评估/热图。
使用方式：复制本文件，删除本段注释，把所有 {{...}} 占位符替换为实际项目内容；
命令行参数以本 skill 的 references/cli-trident.md 与 references/cli-clam.md 为准，
图表路径替换为实际生成结果路径。
隐私提示：不要填写真实患者姓名、机构名称、身份证号、可直接识别的 slide 编号以外的敏感信息。
-->

# {{项目名称}}技术分析报告

## 项目名称：{{项目名称}}

## 项目时间：{{开始日期}} —— {{结束日期}}

## 报告时间：{{报告日期}}

# 第一部分：病理切片预处理（TRIDENT）

> 预处理推荐用 TRIDENT 分阶段完成：组织分割（seg）→ patch 裁切（coords）→ 特征提取（feat）。每步确认输出后再进入下一步。

## 步骤一：病理切片组织分割

### 一、目的

对病理切片进行自动化组织分割，区分组织区域与背景，为后续 patch 裁切与特征提取提供掩码与坐标。

### 二、操作步骤

#### 1. 文件结构

```text
{{项目根目录}}/
├── {{WSI数据目录}}/            # .svs/.ndpi/.tiff 等切片
└── {{trident输出目录}}/        # 将自动创建
```

#### 2. 命令行执行

```powershell
python run_batch_of_slides.py --task seg \
  --wsi_dir {{WSI数据目录}} \
  --job_dir {{trident输出目录}} \
  --segmenter {{hest|otsu|grandqc}} \
  --gpus {{GPU编号}} \
  --search_nested
```

#### 3. 参数说明

| 参数 | 本次取值 | 作用 |
|---|---|---|
| `--task` | `seg` | 组织分割任务 |
| `--wsi_dir` | `{{WSI数据目录}}` | 切片输入目录 |
| `--job_dir` | `{{trident输出目录}}` | 输出目录 |
| `--segmenter` | `{{hest/otsu/...}}` | 分割方法（离线/国内网络下优先确认本地权重） |
| `--gpus` | `{{GPU编号}}` | GPU 设备 |
| `--search_nested` | `true` | 递归搜索子目录中的切片 |

### 三、结果

处理完成后输出分割掩码、组织坐标与日志。分割效果示例：

`{{插入缩略图/轮廓图路径}}`

## 步骤二：病理切片 Patch 拆分

### 一、目的

从 WSI 提取组织 patch 坐标，为特征提取与后续建模准备输入。

### 二、命令行执行

```powershell
python run_batch_of_slides.py --task coords \
  --wsi_dir {{WSI数据目录}} \
  --job_dir {{trident输出目录}} \
  --mag {{放大倍数，如20}} \
  --patch_size {{patch尺寸，如256}} \
  --overlap {{重叠，如0}} \
  --gpus {{GPU编号}} \
  --search_nested
```

### 三、参数说明

| 参数 | 本次取值 | 作用 |
|---|---|---|
| `--task` | `coords` | 坐标提取任务 |
| `--mag` | `{{放大倍数}}` | 目标放大倍数 |
| `--patch_size` | `{{patch尺寸}}` | patch 边长（像素） |
| `--overlap` | `{{重叠}}` | patch 重叠比例（必须小于 patch_size） |
| `--gpus` | `{{GPU编号}}` | GPU 设备 |

### 四、结果

坐标与可视化结果保存在 `{{trident输出目录}}/{{mag}}x_{{patch_size}}px_...`。可视化示例：

`{{插入 patch 可视化图路径}}`

## 步骤三：病理切片特征提取

### 一、目的

基于坐标从 WSI 中提取 patch，并用编码器生成特征向量，供 CLAM 训练/评估使用。

### 二、命令行执行

```powershell
python run_batch_of_slides.py --task feat \
  --wsi_dir {{WSI数据目录}} \
  --job_dir {{trident输出目录}} \
  --patch_encoder {{编码器，如 uni_v1 / conch_v15 / resnet50}} \
  --mag {{放大倍数}} \
  --patch_size {{patch尺寸}} \
  --gpus {{GPU编号}} \
  --search_nested
```

### 三、参数说明

| 参数 | 本次取值 | 作用 |
|---|---|---|
| `--task` | `feat` | 特征提取任务 |
| `--patch_encoder` | `{{编码器}}` | 特征编码器（离线环境先配置本地权重） |
| `--mag` / `--patch_size` | `{{放大倍数}} / {{patch尺寸}}` | 与 coords 保持一致 |
| `--gpus` | `{{GPU编号}}` | GPU 设备 |

### 四、结果

特征以 h5 格式保存（含 `features` 与 `coords`）。TRIDENT 只输出 h5；CLAM 侧建议用 H5 直通（见下）。

# 第二部分：分类 / 亚型预测模型搭建（CLAM）

## 一、目的

基于预提取的 patch/slide 特征，用 CLAM（MIL）建立分类或亚型预测模型。

## 二、数据集

- 标签定义：`{{label定义，如 类别A=0, 类别B=1, ...}}`
- 总体样本：`{{各label样本数}}`
- 训练/验证/测试划分：`{{划分方式与数量}}`

> 注意：CLAM 的数据拆分是蒙特卡洛随机拆分（`--k` 为重复次数），不是 K 折交叉验证；按患者分层，同一患者不会跨 train/test。

## 三、模型与训练配置

| 配置项 | 本次取值 |
|---|---|
| 模型类型 | `{{clam_sb / clam_mb / mil}}` |
| 模型尺寸 | `{{small / big}}` |
| 类别数 | `{{n_classes}}` |
| bag/instance 损失 | `{{bag_loss=ce/svm, inst_loss=ce/svm}}` |
| 学习率 / 正则 | `{{lr}} / {{reg}}` |
| 最大 epoch / batch | `{{max_epochs}} / {{B}}` |
| 数据拆分 | `{{k}}` 次蒙特卡洛随机拆分 |
| 加权采样 | `{{true/false}}` |
| 任务类型 | 分类（不加 `--subtyping`）/ 亚型（必须加 `--subtyping`） |

## 四、实验流程

1. 准备数据集 CSV（`case_id`、`slide_id`、`label`）。
2. 用 `patch_clam_h5_training.py` 给 CLAM 加 `--use_h5`，直接读 TRIDENT h5（或备用 `h5_to_pt.py` 转 pt）。
3. 在 `create_splits_seq.py` / `main.py` / `eval.py` 中配置任务。
4. 训练（默认输出扩展指标与学习率/指标曲线），逐折完成后评估。

## 五、结果

### 1. 基本情况

`{{插入 train/val/test 样本数与 ACC/AUC 汇总表}}`

### 2. 混淆矩阵

`{{插入混淆矩阵图路径}}`

### 3. ROC 曲线

`{{插入 ROC 曲线图路径}}`

### 4. 校准曲线

`{{插入校准曲线图路径}}`

### 5. 分类报告

`{{插入 precision/recall/F1 表}}`

# 第三部分：热图生成（CLAM）

## 一、目的

用训练好的 CLAM 模型生成注意力热图，可视化模型关注区域与预测置信度。

## 二、配置要点

| 配置块 | 关键项 |
|---|---|
| 输出位置 | `exp_arguments.raw_save_dir / production_save_dir / save_exp_code` |
| 处理列表 | `data_arguments.process_list`（哪些切片做热图）+ `data_dir` |
| 预处理方法 | `data_arguments.preset` + `slide_ext` |
| 标签映射 | `data_arguments.label_dict`（与训练一致） |
| 权重 | `model_arguments.ckpt_path` 指向 `results/{{exp_code}}/s_*_checkpoint.pt` |
| 编码器 | `encoder_arguments.model_name`（与预处理/训练一致） |
| patch 采样 | `patching_arguments.patch_size`、`sample_arguments.samples[].k/mode` |

> 制作热图前先询问：基于哪些切片、用哪个模型权重、是否与训练同批数据。若特征由 TRIDENT 提取，默认用独立脚本 `trident_heatmap.py` 直接读 TRIDENT h5 生成热图；不要依赖 CLAM 自带的 `create_heatmaps.py` 重新提特征。

## 三、结果

### 1. 热图

`{{插入热图路径}}`

### 2. 关键 Patch 筛选

`{{插入 sampled_patches 示例图路径}}`

### 3. 应用价值

- 可视化模型决策依据，提升可解释性
- 标识高风险区域
- 辅助人工复核
