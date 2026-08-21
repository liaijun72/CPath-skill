# 实战经验笔记（用户经验库）

Codex 在生成命令前**必须先阅读本文件**并遵守其中的规则；每条经验尽量标注来源与日期。本文件按“实际工作流顺序”整理，便于定位问题。

## 目录

1. [总体工作流与工具分工](#总体工作流与工具分工)
2. [环境与安装](#环境与安装)
3. [数据与路径约定](#数据与路径约定)
4. [TRIDENT 预处理与模型权重](#trident-预处理与模型权重)
5. [CLAM 数据集与训练](#clam-数据集与训练)
6. [热图生成](#热图生成)
7. [HoverNet 核分割与形态学统计](#hovernet-核分割与形态学统计)
8. [预测结果分析](#预测结果分析)
9. [CLAM 增强与补丁](#clam-增强与补丁)
10. [常规流程后的创新扩展](#常规流程后的创新扩展)

## 维护方式

- 用户每次提供的经验建议，按主题归类追加到对应章节。
- 每条经验说清“在什么情况下应该怎么做”。
- 若新经验与旧条目冲突，以最新一条为准，并注明更新日期。
- 来源标注 `（用户提供，YYYY-MM-DD）` 以便追溯。

## 总体工作流与工具分工

（用户经验 #2、#3、#4、#12、#16，2026-08-18；推荐架构补充，2026-08-20）

- 任务开始前先备份：运行任何可能写入或覆盖数据的命令（切块、特征提取、训练、热图等）之前，先备份原始 WSI、CSV 文件与已有结果目录。
- 处理新一批数据前，先确认数据与标签 CSV 齐备、格式正确（见“数据与路径约定”），再启动耗时任务。
- 优先使用 `.svs` 格式的病理切片；使用其它格式（`.ndpi`、`.tiff`、`.mrxs` 等）时先确认工具兼容，必要时先转换（TRIDENT `trident convert` 可转金字塔 TIFF）。
- **两种流程都支持**：
  - 预处理：用 TRIDENT 分阶段完成组织分割（seg）→ patch 裁切（coords）→ 特征提取（feat）；CLAM 也能完成同类预处理，但方法与可用编码器较少。
  - 训练 / 评估：用 CLAM 完成数据拆分、训练和评估。
  - 热图：基于 TRIDENT 特征时，用独立脚本 `trident_heatmap.py` 直接读 TRIDENT h5；CLAM-only 流程则用 CLAM 自带的 `create_heatmaps.py`。
  - 可选后处理：热图生成的 `sampled_patches` 可继续做 HoverNet 核实例分割与形态学统计。
- **CLAM-only 全流程同样支持**：`create_patches_fp.py` → `extract_features_fp.py` → `create_splits_seq.py` → `main.py` → `eval.py` → `create_heatmaps.py`。当用户明确希望只用 CLAM，或已有 CLAM 特征 / 流程时，不要强行切换到 TRIDENT。
- 使用 TRIDENT 时**分步骤完成任务**：先 `--task seg`，再 `--task coords`，再 `--task feat`（同一 `--job_dir` 自动续跑），每步检查输出确认无误后再进入下一步，便于发现错误并排查；`--task all` 仅用于验证稳定的常规重跑。
- **执行每个步骤前先询问用户是否要更改参数**，并简要说明关键参数的作用（见 `cli-trident.md` / `cli-clam.md`）；用户不更改时采用默认设置。不要静默使用非默认参数，也不要擅自改动用户已确认的参数。
- 开始前先询问用户使用现有 Python 环境还是新建环境；若在现有环境安装包，记录并告知安装了哪些包、哪些已有包被升级 / 改动。
- 训练是长时间任务（单折训练时间可能持续数十分钟）：用后台进程运行并记录日志，定期监控；**至少完成一整折并产出曲线后再询问是否更换模型 / 超参数**，不要在折内中断（CLAM 无折内断点续训，中断需重跑该折）。

## 环境与安装

（用户经验 #1、#16，2026-08-18）

CLAM 与 TRIDENT 都要求 **Python 3.10**，且官方依赖清单大多未锁定版本，直接照装容易装成最新版、运行时反而报错。正确顺序：

0. **先询问用户使用已有的 Python 环境，还是创建新环境**：无论用哪种，安装 Python 包时都可能升级 / 改动已有包的版本，最后造成版本与目标不一致。

1. **若创建新环境（推荐）**：

   ```powershell
   conda create -n pathology python=3.10 -y
   conda activate pathology
   ```

   若用户选择使用已有环境，先确认它是 Python 3.10、未被其它关键项目占用，并提醒“装包可能改动其中已有包版本”。

2. **不要**直接使用官方安装方式中的依赖清单：CLAM 的 `env.yml` 与 TRIDENT 的 `pyproject.toml` 中，绝大多数 Python 包没有版本约束（仅少数包有下限/上限）。直接安装会解析到最新版本，运行阶段可能出现兼容性错误。
3. **以 [requirements-verified.txt](requirements-verified.txt) 为版本基准**——以用户本机实测可同时运行 CLAM 与 TRIDENT 的包版本为基础，并按 TRIDENT 官方版本约束校正后的清单：
   - 该清单源自整机环境的 `pip freeze` 快照，包含一些与两个框架无关的包（如 Jupyter 系列）；可整体安装，也可只挑相关包，但版本以清单为准。
   - 已按 TRIDENT 官方约束调整（2026-08-18）：`timm` 0.9.8 → **0.9.16**、`transformers` 5.0.0 → **4.57.3**、`huggingface_hub` 1.3.7 → **0.36.0**（transformers 4.x 要求 <1.0），并补充 TRIDENT 必需的 **`scikit-image==0.22.0`**（要求 >=0.20）；`tokenizers==0.22.2` 与 transformers 4.57.3 兼容，保持不变。
   - 清单中**未列出** `torch` / `torchvision`：需单独安装，版本必须匹配 Python 3.10 与用户的 CUDA/显卡，参照 PyTorch 官方安装命令（如 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX`）。
   - 若后续遇到与具体模型相关的版本错误，按该框架官方声明调整对应包即可，其余保持清单版本。
4. **依赖就绪后再装框架本体**：
   - TRIDENT：在仓库根目录 `pip install -e .`（依赖已按上述版本装好，不会随意升级）。
   - CLAM：本质是脚本仓库，无需 pip 安装；依赖就绪后从仓库根目录直接运行脚本。
5. **其它功能按需补装**：如受限 HF 模型需要 `huggingface-cli login`、`gigapath` / `prism2` 需要 flash-attn、CONCH 需要 `pip install git+https://github.com/MahmoodLab/CONCH.git` 等，按官方对应说明安装，保持核心包版本不变。
6. 运行报错时，先核对已装包版本与 `requirements-verified.txt` 是否一致，再考虑调整单个包。
7. **记录并告知变更**（尤其在使用现有环境时）：记录本次是否安装了 Python 包、安装了哪些包、哪些已有包的版本被升级 / 改动；安装结束后把这些变更如实告诉用户，并核对最终版本与 `requirements-verified.txt` 是否一致。
8. **TIAToolbox / HoverNet 使用独立环境**：HoverNet 推理依赖 `tiatoolbox`，和 CLAM / TRIDENT 的依赖不同，使用前应单独创建环境（本机实测 `tiatoolbox-2.1.3` 在 Python 3.11 可用，如 `conda create -n hovernet python=3.11 -y`），避免污染病理流水线环境。依赖版本参考 [requirements-tiatoolbox.txt](requirements-tiatoolbox.txt)。
   - `hovernet_segment.py`（推理）必须用该 TIAToolbox 环境。
   - `aggregate_hovernet.py` 与 `morphology_stats.py` 不依赖 tiatoolbox，但需要 `pandas` / `numpy` / `scipy` / `seaborn` / `pyarrow` / `shapely` 等 Python 包；建议也装在该 TIAToolbox 环境中，以便整条 HoverNet 流程在同一环境完成，避免切换环境。
   - 本项目内的 TIAToolbox 为 `tiatoolbox-2.1.3`，其 `NucleusInstanceSegmentor` 已弃用、`.predict()`/`.dat` 输出已移除，统一改用 `MultiTaskSegmentor`（见 HoverNet 小节）。
   - `requirements-tiatoolbox.txt` 已移除 `torch` / `torchvision`，请按用户自己的 CUDA 版本安装；其中 **`numcodecs==0.15.1` 很关键**，版本不匹配会报错（本机曾因此出 bug）；`seaborn` / `pyarrow` **不是 tiatoolbox 运行必需**，但建议直接装在该环境里，便于 `aggregate_hovernet.py`（Parquet 输出）与 `morphology_stats.py`（绘图）直接产出最终统计结果。

## 数据与路径约定

（用户经验 #2、#17，2026-08-18）

- 数据集 CSV 至少包含三列：`case_id`、`slide_id`、`label`。
- `case_id` = 患者 ID；一个患者可以有多张切片，因此同一 `case_id` 可对应多行 `slide_id`（`slide_id` 全局唯一）。
- `slide_id` 中**不要包含文件后缀名**（如写 `PrimaryTumor_HE_029`，而不是 `PrimaryTumor_HE_029.svs`），且必须与特征文件（`.pt` / `.h5`）的基本名一致。CLAM 训练会按患者分层划分 splits，保证同一患者不会跨 train/test。
- 切片优先 `.svs` 格式；相关参数（CLAM `--slide_ext`、TRIDENT `--wsi_ext` / 读取器）默认按 `.svs` 处理，改用其它格式时需显式指定。
- WSI 数据目录由使用者确定、不固定；建议以分组命名文件夹，文件夹内每张切片以 `slide_id` 命名。
- 分组信息（文件夹名）、`slide_id`（切片文件名）、`case_id`（患者 ID）是三个不同概念：分组仅用于组织数据或可能隐含标签，不能当作 `slide_id` 或 `case_id`。
- `case_id` 与 `slide_id` 的匹配关系可由单独文件（如映射 CSV）提供。
- 数据集 CSV 不一定是用户直接提供的；常见情况是需根据患者提供的总目录自行提取 / 生成。
- **根据数据目录与映射生成数据集 CSV**：
  1. 从数据目录收集 `slide_id`（每张切片的文件名去后缀；文件夹名仅用于分组，不等同于 `slide_id`，也不等同 `case_id`）。
  2. 有映射文件时，按 `slide_id` 关联 `case_id`（若映射中带标签，一并取 `label`）。
  3. 未提供 `case_id` 且 `slide_id` 全局唯一时，用 `slide_id` 作为 `case_id`。
  4. `label` 需来自用户提供的标签信息（映射文件、分组 / 文件夹名若明确对应类别，或直接向用户确认）；不能凭分组名或文件名凭空推断 `case_id` / `slide_id`。
  5. 生成后先向用户确认，再用于后续任务。

## TRIDENT 预处理与模型权重

（用户经验 #5、#6，2026-08-18；另有 2026-08-20 补充）

TRIDENT 组织分割默认 `--segmenter hest`，需要从 HuggingFace（`MahmoodLab/hest-tissue-seg`）下载权重；国内网络通常无法直接下载，需手动下载并在 `local_ckpts.json` 中填写本地路径。

### 分割模型权重

1. **运行分割前先询问用户是否已有分割模型权重**：
   - 没有权重（且无法下载）→ 使用 `--segmenter otsu`（经典 Otsu 阈值，纯 CPU，无需权重；配合 `--gpus -1`）。
   - 已有 `hest` 权重 → 确认 `local_ckpts.json` 已填写后使用 `--segmenter hest`。
   - 选择其它模型（如 `grandqc`）→ 同样需要先在 `local_ckpts.json` 补充对应权重路径。
2. **权重配置文件**：TRIDENT 根目录下 `trident\segmentation_models\local_ckpts.json`，键名与所需权重文件：

   | 键 | 所需权重文件 | 何时需要 |
   |---|---|---|
   | `hest` | `deeplabv3_seg_v4.ckpt` | `--segmenter hest`（默认） |
   | `grandqc` | `Tissue_Detection_MPP10.pth` | `--segmenter grandqc` |
   | `grandqc_artifact` | `GrandQC_MPP1_state_dict.pth` | `--remove_artifacts` / `--remove_penmarks` |

   权重均来自 HuggingFace `MahmoodLab/hest-tissue-seg`。
3. **路径写法**：推荐填写绝对路径；若填相对路径，TRIDENT 会相对于 `trident/segmentation_models/model_zoo/` 解析。路径指向的文件必须真实存在，否则会被当作“无权重”，在无网络时直接报 `FileNotFoundError`。
4. 机器能联网时 TRIDENT 会自动下载（无需改配置）；离线 / 国内网络下不要依赖自动下载，务必先手动配置。

### GrandQC 分割精度（fp16 → fp32）

（用户经验，2026-08-20）

`--segmenter grandqc`（组织检测）在 TRIDENT 中默认使用 fp16 推理（`trident/segmentation_models/load.py` 的 `GrandQCSegmenter._build` 中 `self.precision = torch.float16`）。fp16 可能产生 NaN，导致整张切片被输出为空掩膜（看不到组织）。建议改为 fp32：把该行改成 `self.precision = torch.float32` 后重跑即可；`grandqc_artifact`（`GrandQCArtifactSegmenter`）默认已是 fp32。若发现分割结果全空 / 无组织，优先检查这一点。

### Patch 特征提取权重

（用户经验 #6，2026-08-18）

TRIDENT patch 特征提取（`--patch_encoder`，如 `uni_v1`、`conch_v15`、`virchow` 等）同样需要从 HuggingFace 下载模型权重，国内网络无法直接下载。

1. **使用前先询问用户是否已更新权重地址**：
   - 已更新 → 确认配置无误后运行。
   - 未更新 → 提示先手动下载对应编码器权重并更新配置（或提供路径），再运行；无网络时直接运行会因下载失败 / 找不到权重而报错。
2. **两种配置方式（任选其一）**：
   - 编辑 `TRIDENT\trident\patch_encoder_models\local_ckpts.json`，将对应编码器键（如 `uni_v1`）的值改为本地权重文件的绝对路径。
   - 或在命令中加 `--patch_encoder_ckpt_path <本地路径>`（支持 `.pt` / `.pth` / `.bin` / `.safetensors`；仅对 `--patch_encoder` 生效）。
3. 权重来源为各编码器的 HuggingFace 仓库（如 `MahmoodLab/UNI`、`MahmoodLab/CONCH`、`paige-ai/Virchow` 等）；受限模型需先申请 HF 访问权限并登录。
4. 路径规则与分割权重相同：绝对路径优先；相对路径相对 `trident/patch_encoder_models/model_zoo/` 解析；文件不存在视为未配置，无网络时直接报错。
5. `--slide_encoder` 的权重配置在 `TRIDENT\trident\slide_encoder_models\local_ckpts.json`（如 `chief`、`madeleine` 默认已有相对路径），机制相同。

### resnet50 本地权重加载的 suffix 问题

（用户经验，2026-08-20）

TRIDENT 的 `resnet50` patch 编码器在加载本地权重时用 `weights_path.suffix == ".safetensors"` 判断是否为 safetensors。`get_weights_path()` 返回的是字符串，`.suffix` 是 `pathlib.Path` 的属性，直接调用会因 `'str' object has no attribute 'suffix'` 报错（或对多段扩展名判断不可靠）。建议改为 `os.path.splitext(weights_path)[1] == ".safetensors"`；若当前版本已有该 bug，可在 `trident/patch_encoder_models/load.py` 的 `ResNet50InferenceEncoder._build` 中修改。

## CLAM 数据集与训练

### 蒙特卡洛验证（不是 K 折交叉验证）

（用户经验 #7，2026-08-18）

- CLAM 的数据集拆分**不是 K 折交叉验证**，而是**蒙特卡洛验证**（Monte Carlo validation，也叫 repeated random subsampling / 随机子抽样重复验证）。
- 机制（已核对源码）：`create_splits_seq.py` 按 `--val_frac` / `--test_frac` 比例，对每个类别**独立随机**抽取验证集和测试集（先抽 val，再从剩余中抽 test，余下为 train）；`--k` 表示重复该随机划分的次数，各次划分互不依赖。
- 含义：不同 split 之间样本**可以重叠**——同一患者可能在多个 split 的测试集中出现，也可能在某个 split 中只在训练集。不能像 K 折交叉验证那样保证“每个样本恰好被测试一次”。
- 仍然是**按患者分层**：同一患者的所有切片始终落在同一集合（train / val / test 之一），不会跨集合。
- 使用时要向用户说明该方法；报告结果时通常报告 k 次 split 的平均性能 ± 标准差。
- **`--k` 的取值不要固定**：应根据数据量合理选择划分次数（数据量少时 k 不必设得过大，数据量大时可适当减少或保持适中），并向用户说明选择依据；不要无脑固定为某个 k。

### 任务配置：分类 vs 亚型

（用户经验 #8，2026-08-18）

- 使用 CLAM 做数据集拆分、训练、评估时，都要先在其脚本文件中配置任务：编辑 `create_splits_seq.py` / `main.py` / `eval.py` 中对应任务的分支（`csv_path`、`data_dir`、`label_dict`、`label_col`、`n_classes` 等），并把任务名加入 `--task` 的 choices。
- **分类任务**（如肿瘤 vs 正常，2 类）：
  - `label_dict` 为二分类映射（如 `{'normal_tissue':0, 'tumor_tissue':1}`），`n_classes=2`。
  - 训练时**不加** `--subtyping`。
- **亚型任务**（多分类，如 3 类亚型）：
  - `label_dict` 为多类别映射，`n_classes=类别数`；splits 脚本中常用 `patient_voting='maj'`。
  - 训练时**必须加** `--subtyping`——`main.py` 中有 `assert args.subtyping`，漏加会直接报错。
- **评估**：`eval.py` 没有 `--subtyping` 参数；只需在 `eval.py` 中配置好对应任务的数据集并传 `--task`，`--model_type` / `--embed_dim` 等须与训练一致。
- 切换任务时三个脚本要同步修改，不要只改命令行参数。
- 是分类任务还是亚型任务可以根据数据存储目录和数据集CSV文件推断，最好经由用户确认。

### TRIDENT 特征 → CLAM 训练

（用户经验 #9，2026-08-18）

已确认：TRIDENT 命令行（`--task feat`）只输出 h5（`features_<enc>/<slide>.h5`，含 `features` 与 `coords` 数据集）；CLAM 的 `Generic_MIL_Dataset` **默认从 `data_dir/pt_files/<slide_id>.pt` 加载**（`main.py` / `eval.py` 未启用 h5 开关）。推荐统一走 H5 直通，避免 h5→pt 转换。

- **方案 A（H5 直通，推荐）**：使用本 skill 的 [scripts/patch_clam_h5_training.py](../scripts/patch_clam_h5_training.py) 给 `main.py` / `eval.py` 加 `--use_h5`，把 TRIDENT 的 h5 放到 `data_dir/h5_files/<slide_id>.h5`，训练 / 评估时加 `--use_h5` 即可直接读 h5，无需 pt 转换。默认不启用，需用户要求后应用。
- **方案 B（pt 转换，备用）**：用本 skill 的 [scripts/h5_to_pt.py](../scripts/h5_to_pt.py) 把 h5 转换为 CLAM 的 `pt_files`：

  ```powershell
  python <ROOT>\CPath-skill\scripts\h5_to_pt.py --h5_dir .\trident_processed\20x_256px_0px_overlap\features_uni_v1 --output_dir .\clam_data
  ```

  生成 `clam_data/pt_files/<slide_id>.pt`（每张切片一个文件，仅含特征张量），CLAM 的 `data_dir` 指向 `clam_data`；`slide_id` 须与 CSV 一致（不含后缀）。加 `--include_h5` 可同时把 h5 复制到 `clam_data/h5_files/`。

## 热图生成

### 推荐：TRIDENT 特征 + 独立脚本 trident_heatmap.py

（用户经验，2026-08-20）

基于 TRIDENT 特征生成热图时，默认使用独立脚本 [scripts/trident_heatmap.py](../scripts/trident_heatmap.py) + [scripts/trident_heatmap_template.yaml](../scripts/trident_heatmap_template.yaml)，不再依赖 CLAM 自带的 `create_heatmaps.py`。制作前先确认：① 基于哪些切片制作热图；② 用哪个训练得到的模型权重（哪个 `exp_code` / 哪一折的 checkpoint）；③ 是否需要精细热图（若需要则准备 TRIDENT 重叠特征）。**不要默认使用第 0 折模型权重**：应选择训练 / 评估结果中验证指标最优的那一折（如 val AUC 最高 / val loss 最低），或由使用者明确指定。

**为什么不用 CLAM `create_heatmaps.py` 处理 TRIDENT 特征**：

1. **热图覆盖不全（一块一块）**：CLAM `visHeatmap` 假设坐标是 level-0、间距 = `patch_size` 的连续网格，把每个注意力画成 `patch_size × scale` 的块；而 TRIDENT 按目标倍率 / 名义物理尺度采样，level-0 坐标步长 = `patch_size × 原生倍率 ÷ 目标倍率`，随切片扫描分辨率变化（80x 片 1024px、40x 片 512px），画布间距大于块尺寸时即出现空洞。
2. **冗余特征提取**：若让 CLAM 原逻辑处理 TRIDENT 特征，raw 结果里仍会生成 CLAM 自提的 `.h5` / `.pt`，浪费数分钟。
3. **采样 patch 物理尺寸不统一**：CLAM 在 `patch_level 0` 裁 256px，80x 片约 31µm、40x 片约 62µm，同一脚本产出的采样图物理尺度随切片不同。

根因是采样哲学相反：

- TRIDENT：固定目标放大倍率，按名义倍率归一化 patch 尺寸，level-0 像素步长随原生倍率变（存于 h5 attrs 的 `patch_size_level0`）；同 mpp / 同名义倍率切片物理 patch 一致，mpp 不同时实际物理尺寸仍可能不同。
- CLAM `create_patches_fp` 默认 `patch_level 0`：固定像素（level-0 步长恒为 `patch_size`），物理尺寸随原生倍率变。

另注意：若切片倍率与类别相关（例如某批数据中 Hypopharynx 5/8 为 80x、Larynx 9/10 为 40x），CLAM level-0 特征会让模型靠扫描倍率分类（混淆因子）；用 TRIDENT 按目标倍率归一化可避免。目标倍率按分析需求选择，`--mag 20` 仅是示例，非强制。

**推荐解耦方案**：

- 预处理：TRIDENT 分阶段 seg → coords → feat，特征 h5 自带 `coords` 与 attrs（`patch_size_level0`、`level0/target_magnification`）。
- 训练 / 评估：只用 CLAM（数据集 CSV、蒙特卡洛划分、`main.py` / `eval.py`），不改其热图代码。
- 热图：独立脚本 `trident_heatmap.py` + `trident_heatmap_template.yaml`，只保留 CLAM 的模型推理（`initiate_model + attention`）与渲染思想（`score2percentile`、alpha、cmap、top-k 采样）。

**`trident_heatmap.py` 要点**：

1. 零预处理：YAML 只有 `model` / `data` / `heatmap` / `sample` 四块；直接读 TRIDENT h5（features + coords + attrs），`bag_size` 用 TRIDENT 特征数，无冗余提取。
2. 画法 B（默认 `draw_mode=unified`）：画布统一到同一目标倍率尺度，块 = 坐标步长，天然连续；用全批次最大画布计算统一缩放系数。当切片 mpp 一致时，输出画布可跨片直接比较；若切片 mpp 不同，实际 µm/px 仍可能不同，见"采样图 mpp 规则"。画法 A（`draw_mode=extraction`）保留：在 TRIDENT 提取层绘制。
3. 采样 patch 统一目标倍率视野：在目标倍率视野下裁切 `sample_size × sample_size` 的 patch，全切片统一；尺寸可配置，默认 512×512。
4. 组织掩膜可选：读 TRIDENT `contours_geojson`，热图只覆盖组织。
5. 内存控制：切片只读一次，粗/细热图顺序绘制、存盘后显式 `del` + `gc.collect()`；`max_canvas_pixels` 自动限制画布；分块 colormap 避免整幅 float64 转换。

**避坑清单**：

- 画热图时块尺寸必须取 attrs 的 `patch_size_level0`（或坐标步长），不要用名义 `patch_size`。
- 复用一个输出目录时务必换 `save_exp_code`，避免复用旧 blockmap / 旧产物。
- 需要精细热图时，先按需用 TRIDENT 提取重叠特征；生成后核对预测概率与训练 / 评估结果是否一致。

### CLAM-only 全流程中的 create_heatmaps.py

（用户经验 #10，2026-08-18）

在 CLAM-only 流程中，特征来自 CLAM `extract_features_fp.py`，热图使用 `create_heatmaps.py`。制作前先询问用户三件事：① 基于哪些切片制作热图；② 用哪个训练得到的模型权重（哪个 `exp_code` / 哪一折的 checkpoint）；③ 本次热图所用数据是否与训练同一批，如果是同一批，要注意制作热图时会重新提取特征，此时预测的结果可能会与训练时不一致（除非想办法保证提取的特征与训练时相同）。

重点配置项：

| 内容 | 配置键 |
|---|---|
| 输出位置 | `exp_arguments.raw_save_dir`、`production_save_dir`、`save_exp_code` |
| 哪些切片做热图 | `data_arguments.process_list` + `data_dir` |
| 预处理方法 | `data_arguments.preset` + `slide_ext` |
| 类别标签映射 | `data_arguments.label_dict`（必须与训练一致） |
| 模型权重 | `model_arguments.ckpt_path` |

关键约束：

- **权重地址**：`model_arguments.ckpt_path` 指向训练产物 `results/<exp_code>/s_{折}_checkpoint.pt`（每折一个；`save_checkpoint` 只在验证损失下降时覆盖保存，因此该文件即该折的最佳权重）。**不要默认使用第 0 折**：应选择训练 / 评估结果中验证指标最优的那一折（如 val AUC 最高 / val loss 最低），或由使用者明确指定；先检索 `results/<exp_code>/` 与 summary 确认后再置换路径。
- **编码器与模型参数**：`encoder_arguments.model_name` 应与提取 patch 特征时所用编码器相同；`model_type` / `model_size` / `drop_out` / `embed_dim` 与训练一致。CLAM 热图目前只支持 `resnet50_trunc` / `uni_v1` / `conch_v1`。
- **CLAM 会重新提取特征**：`create_heatmaps.py` 会按 `encoder_arguments` 从原始切片重新提取 patch 特征，并把每个案例的 `Pred_*` / `p_*` 写入 `heatmaps/results/`。标准 CLAM 不会直接读取预处理阶段的特征文件。
- **热图内部两次提特征**：先以 `step_size = patch_size`（不重叠）提特征，用于整片预测概率与粗热图；再用 `step_size = patch_size × (1 - overlap)`（重叠）提特征生成细热图。两次使用同一编码器与同一 `patch_size` / `patch_level` / `custom_downsample`，仅 overlap 不同。
- **CLAM 两次提特征仍不足以匹配 TRIDENT 预处理**：CLAM 会用自己的分割参数重新做组织分割，与 TRIDENT 的分割结果不同，即使特征提取参数一致，patch 集合也不同。因此 TRIDENT 特征请使用 `trident_heatmap.py`。
- **国内 / 离线环境**：CLAM 制作热图同样可能无法联网下载权重；先询问用户是否有本地权重及路径，如 `uni_v1` / `conch_v1` 设置 `UNI_CKPT_PATH` / `CONCH_CKPT_PATH`。
- **不要混淆内置示例**：仓库自带的 `heatmaps/demo/`、`config_template.yaml`、`heatmap_demo_dataset.csv` 是演示案例，制作自己的热图时必须替换为实际路径与标签。
- **sampled_patches**：采样图由 `wsi_object.wsi.read_region(coords, patch_level, (patch_size, patch_size))` 保存。默认 `patching_arguments.patch_level: 0` 为最高倍率；`patching_arguments.patch_size` 可按需调整（如 512 即 512×512）；采样数量 / 策略由 `sample_arguments.samples[].k` 与 `mode` 控制。挑选出的 patch 可进一步做 HoverNet 核实例分割（见下一节）。

然后从 CLAM 根目录运行：

```powershell
$env:CUDA_VISIBLE_DEVICES="0"; python create_heatmaps.py --config_file <your_config>.yaml
```

## HoverNet 核分割与形态学统计

（用户经验 #10 相关部分，2026-08-18；框架无关目标产物，2026-08-20 整理）

热图生成 `sampled_patches` 后，先询问用户是否需要对采样 patch 做核实例分割与形态学统计。核分割不限于 TIAToolbox，其它框架 / 模型也可用，但最终产物必须满足统一约定。

### 采样图 mpp 规则（必读）

- **CLAM `create_heatmaps.py` 采样图**：从 level-0 直接裁切，未 resize，因此每张图的 mpp = 该切片的 level-0 mpp。
- **`trident_heatmap.py` 采样图**：统一保存到 `<production_save_dir>/<save_exp_code>/sampled_patches/<tag>/<sample_name>`；从 level-0 裁切后 resize 到 `sample_size`，因此 mpp = `patch_mpp` = `mpp0 × patch_size_level0 / patch_size`。
- 不要把所有采样图统一当成 level-0 mpp 处理，尤其是 TRIDENT 热图输出。

### 调用顺序

```text
check_tiatoolbox_api.py → extract_slide_metadata.py → hovernet_segment.py --slide_metadata/--sampling_source → aggregate_hovernet.py → morphology_stats.py
```

### 本 skill 的 TIAToolbox 实现

- **环境隔离**：`hovernet_segment.py` 使用独立 TIAToolbox 环境；`aggregate_hovernet.py` / `morphology_stats.py` 所需包建议也装在该环境（见“环境与安装”）。
- **先做 API 核对**：运行 `python check_tiatoolbox_api.py --tiatoolbox_root <tiatoolbox仓库根目录>`（只读、不跑推理），确认 `MultiTaskSegmentor` 的构造参数为 `model` / `weights` / `device` / `num_workers`、存在 `run()` 且支持 `patch_mode` / `output_type` / `save_dir` / `wsireader_kwargs` / `overwrite`。TIAToolbox 每次更新后都要先跑一次；若出现 FAIL / 明显 WARN，先按差异调整 `hovernet_segment.py`，不要直接批量推理。
- **分割**：`python hovernet_segment.py --input_dir <sampled_patches目录> --output_dir <结果目录> --device cuda --weights <本地权重路径> --slide_metadata slide_metadata.json --sampling_source clam`；TRIDENT 采样图加 `--sampling_source trident --trident_h5_dir <features_dir>`。分割模型可用 `--model` 更换；优先用本地权重（`--weights`），联网下载可能失败。脚本内部用 `patch_mode=False`（WSI/切块模式）配合 AnnotationStore 输出，自动把任意大小的 patch 切成 256×256 子块并合并，最后导出与 `aggregate_hovernet.py` 兼容的 `.dat`，并生成结果目录下的按 slide 去重的 `_pixel_size.csv`。
- **汇总**：`aggregate_hovernet.py --input_dir <processed结果目录> --output_dir <汇总目录> --format parquet --pixel_size_csv <hovernet结果目录/_pixel_size.csv>` 把 `.dat` 转为分析表（含 `slide_id` / `type` / `centroid` / `box` / `area` / `major_axis_length` / `minor_axis_length` / `roughness`），全量存 Parquet，前 5 行存 `preview.csv`；分组固定按输入根目录第一级目录并清理组名。
- **统计**：`morphology_stats.py --input all_predictions.parquet --group_col group --out_dir <结果目录> --test_method nonparametric --percentile_range 1,99`。
- **参数 vs 非参数**：形态学特征常右偏、长尾、组样本量不等，默认用非参数检验（≥3 组 Kruskal-Wallis、2 组 Mann-Whitney U，事后两两 Mann-Whitney U）；`--test_method auto` 会先做 Shapiro-Wilk 正态性和 Levene 方差齐性检验，仅在满足时改用参数检验。
- **异常值 / 长尾截断**：`--percentile_range` 仅控制绘图 x 轴范围，统计检验仍在全量数据上进行。

### 框架无关的目标产物

无论用 TIAToolbox、自定义 PyTorch 推理、MMDetection、timm 或其它细胞分割模型（HoverNet / HoverNetPlus / MicroNet / 自训练模型），最终都要产出下面三样东西，后续流程才能复用：

1. **分割前后对比图**：
   - 原始 patch 与分割叠加图并排展示；叠加图用颜色区分不同细胞类型。
   - 必须带图例，图例放在图像外侧右上角、不与图像重叠；图例文字用细胞类型名（例如 Neoplastic / Inflammatory / Connective / Dead / Non-Neoplastic Epithelial），并与颜色一一对应。
   - 这张图既是质控，也是后续人工抽检细胞类型识别是否正确的依据。
2. **单细胞实例记录（复用现有 `.dat` 约定）**：
   - 每个细胞核一条记录，至少包含：`type`（细胞类别）、`centroid`（质心）、`box`（包围盒）或 `contour`（轮廓）、`prob`（置信度，可选）。
   - **坐标必须是原始 patch 像素坐标**，不能是重采样 / 缩放后的坐标；若方法内部有缩放，必须按缩放系数换算回原始像素并记录该系数。
   - 本 skill 约定 `.dat` 为 `{核id: {"type": int, "centroid": [x,y], "box": [xmin,ymin,xmax,ymax], "prob": float, "contour": [[x,y],...]}}`；只要整理成这个格式，`aggregate_hovernet.py` 就能直接复用；若换成等价表格，也需同步扩展汇总脚本。
3. **分辨率信息衔接（供形态学分组比较）**：
   - 每张采样图必须能追溯到自己的 mpp；CLAM 与 TRIDENT 的来源规则见本节开头的“采样图 mpp 规则”。
   - 推理时把 slide 级 mpp 信息通过 `hovernet_segment.py --slide_metadata ... --sampling_source clam|trident` 传入；`--mpp` / `--mpp_csv` 仅作为手动覆盖或所有 patch 同源时的快捷方式。汇总时用 `hovernet_segment.py` 输出的 `_pixel_size.csv` 传给 `aggregate_hovernet.py --pixel_size_csv`，把像素面积 / 轴长换算成 µm / µm²。

### 分析补充步骤（建议）

1. **环境隔离与依赖**：TIAToolbox / HoverNet 推理使用独立环境，不与 CLAM / TRIDENT 混用；`aggregate_hovernet.py` / `morphology_stats.py` 所需包建议同样装在该环境，以便整条流程不切换环境跑完。不要假定 base 环境已有这些包。
2. **输入质控**：确认 sampled_patches 来自预期物理分辨率：CLAM 热图为 level-0 裁切，TRIDENT 热图为目标倍率裁切后 resize；图片无明显压缩伪影，必要时重新裁切。
3. **推理后质检**：抽样查看 HoverNet 生成的 `overlay.png`，核对细胞轮廓与类型是否正确。
4. **单位换算**：先用 [scripts/extract_slide_metadata.py](../scripts/extract_slide_metadata.py) 读取切片的 `openslide.mpp-x/y` 与倍率，生成 slide JSON。CLAM sampled_patches 直接用 level-0 mpp；TRIDENT sampled_patches 由 `hovernet_segment.py --sampling_source trident --trident_h5_dir` 计算目标倍率 mpp。推理阶段把每张图的 mpp 传给 `hovernet_segment.py`（PNG/JPEG 补丁通常没有 mpp 元数据，必须显式给出），汇总阶段把 `hovernet_segment.py` 输出的 `_pixel_size.csv` 传给 `aggregate_hovernet.py --pixel_size_csv` 换算为 µm / µm²。
5. **大表存储**：全量结果存 Parquet / Feather，仅前几行存 CSV 供预览，避免大 CSV 拖慢后续分析。
6. **数据清洗**：统计前可过滤 `type=0`（背景）、低置信度 `prob`、缺失或明显异常值，并记录过滤条件。
7. **统计与绘图**：默认非参数检验；用 `--percentile_range` 截断绘图长尾，但统计检验仍用全量数据。
8. **结果复核**：重点检查组间样本量、检验方法是否与数据分布匹配，必要时人工抽检原始图像。

## 预测结果分析

（用户经验，2026-08-18）

- 可用 [scripts/analyze_predictions.py](../scripts/analyze_predictions.py) 把预测结果 CSV 与 splits CSV 合并，计算 accuracy / AUC / 分类报告，并输出混淆矩阵、ROC、PR、校准曲线、DCA。
- 热图 CSV 列为 `label` / `Pred_*` / `p_*`，eval fold CSV 列为 `Y` / `Y_hat` / `p_*`；两者的 `p_*` 都表示各类别预测概率，脚本会自动识别并统一处理，支持二分类与多分类。
- 使用前先确认 `slide_id` 与 splits 的对齐；`--label_mapping` 必须与训练时的 `label_dict` 一致（`p_*` 的类别索引来自训练 `label_dict`），不要依赖自动按字符串排序推断；二分类时确认正类与 `p_*` 含义。
- 该脚本是便捷工具，**可能因输入列结构、映射或 splits 不对齐而生成错误图像或指标**，因此生成后必须人工抽检：打开混淆矩阵、ROC / 校准图核对是否合理，并与训练 / 评估的 summary 指标比对后再采信。

## CLAM 增强与补丁

### Windows 运行修复

（用户经验 #11，2026-08-18）

已确认以下问题并修复（补丁已固化到 skill，可应用到任意 CLAM-master 副本）：

1. `extract_features_fp.py`：DataLoader 的 `num_workers` 8 → 0（Windows 上多进程加载易挂起/报错）。
2. `vis_utils/heatmap_utils.py`：`get_simple_loader` 的 `num_workers` 8 → 0（原因同上）。
3. `utils/utils.py`：训练/验证/测试 DataLoader（`get_split_loader` / `get_simple_loader`）的 `num_workers` 改为 0（原因同上；原版 CUDA 下 `get_split_loader` 固定 4 worker，Windows spawn 会重复执行脚本顶层代码导致拖慢/挂起）。
4. `vis_utils/heatmap_utils.py`：`score2percentile` 增加 `ref.ndim > 1` 时先 `ref.flatten()` 再调用 `percentileofscore`（原版对二维 ref 会直接报错）。

以上 1–3 的 `num_workers` 修复**仅 Windows 生效**：`patch_clam.py` 会给这些补丁打平台标记，在 Linux/macOS（fork 多进程加载正常）下自动跳过，保留并行加载。

使用 [scripts/patch_clam.py](../scripts/patch_clam.py) 一键应用（幂等、可重复运行；`--dry-run` 可预览；`--clam-root` 可指定仓库位置）。**首次在 Windows 上使用 CLAM 前运行一次**。

### 训练指标与曲线图扩展

（用户经验 #14，2026-08-18）

CLAM 训练已扩展：逐 epoch 记录 train/val loss、error、AUC、balanced accuracy、precision/recall/F1（macro）、specificity（macro）与学习率；每折按指标单独输出 300 dpi PNG（loss / accuracy / AUC / precision / recall / F1 / balanced accuracy / specificity / learning rate）与 `training_history.json`，跨折同样按指标单独输出均值 ± 标准差的汇总 PNG 与 `training_histories.json`。新增 `--lr_scheduler {none,cosine,plateau}`（默认 `none`，保持原训练行为）。绘图样式参考了用户其它项目 `train.py` 的多面板方法（该文件仅作参考，未修改）。实现位于 `utils/training_metrics.py`，随 `patch_clam.py` 分发。

### 如何让其他用户获得这些更改

（用户经验 #15，2026-08-18）

所有 CLAM 改动（Windows 兼容修复、训练指标/曲线扩展）都已固化到 skill 的 `assets/clam_patches/`（补丁定义 + `training_metrics.py`），其他用户拿到 skill 后即可复用：

1. 把 `CPath-skill` 放到自己的项目里（或直接引用该目录）。
2. 运行 `python CPath-skill\scripts\patch_clam.py --clam-root <自己的CLAM路径>`——自动把 `main.py` / `utils/core_utils.py` / `extract_features_fp.py` / `vis_utils/heatmap_utils.py` 的修改应用到任意一份 CLAM-master 副本，并复制 `utils/training_metrics.py`。
3. 脚本幂等且安全：已应用则跳过；仅当文件与 CLAM-master 原始代码一致时才替换；文件内容不符时警告并跳过（不会覆盖用户自定义修改）。`--dry-run` 可先预览。

H5 直通补丁（`patch_clam_h5_training.py`）与 `h5_to_pt.py`（pt 备用）同样随 skill 分发，按需使用。补丁定义已通过“反向还原 → 正向重放逐字节一致”和端到端幂等测试。

## 常规流程后的创新扩展

（用户经验 #13，2026-08-18）

- 在完成常规全流程（数据准备 → 分割 / 切块 → 特征 → 训练 → 评估 → 热图）后，询问用户是否需要“创新”。
- 主要创新方向：
  1. **模型改进**（主要）：更改训练所用模型（如 CLAM 的 `clam_sb` / `clam_mb` / `mil`，或引入新的 MIL / 注意力模型）。
     - 用户有参考代码 → 依据参考代码实现；没有 → 检索并综合网上资料设计。
     - **注册后才能调用**：在 `models/` 下实现模型类，并在 `utils/eval_utils.py` 的 `initiate_model`（及 `main.py` 模型加载处）导入并添加分支；新增超参数要加入 `main.py` / `eval.py` 的 argparse（如新的 `--model_type` 取值或自定义参数）。
  2. **损失函数**：更换 / 组合 bag loss（`ce` / `svm`）与 instance loss，或实现自定义损失。
  3. **采样机制**：训练时样本是否均衡（`--weighted_sample` / `WeightedRandomSampler`）及采样策略调整。
- 修改后先小规模验证（单折或少量数据跑通），再进入全流程。
