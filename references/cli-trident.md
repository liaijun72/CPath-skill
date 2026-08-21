# TRIDENT CLI 参考

仓库根目录：TRIDENT 仓库所在目录（推荐 `<ROOT>\TRIDENT`，但位置与文件夹名可由使用者指定；见 SKILL.md 的"默认项目布局"）。所有命令从该目录运行。

## 入口

- 仓库脚本（始终可用）：`python run_single_slide.py --slide_path <文件> ...`（单张）、`python run_batch_of_slides.py ...`（批量）
- 依赖安装：不要直接依赖 `pyproject.toml` 解析全部依赖（多数未锁定版本）。先按 [experience-notes.md](experience-notes.md) 的"环境与安装"装好已核实版本（[requirements-verified.txt](requirements-verified.txt)），再 `pip install -e .`。
- 安装后的统一 CLI（`pip install -e .` 后）：`trident single -- ...`、`trident batch -- ...`、`trident convert ...`、`trident doctor -- --profile base`。工具自身参数前需加 `--`。
- 大任务前预检：`trident-doctor --profile base`（或 `--profile full --check-gated`）。

## 流水线与 `--task`

流水线为 `seg → coords → feat`，`--task all` 依次执行三个阶段。除 `all` 外，任务**不会自动运行前置步骤**：

- `--task all`：需带 `--patch_encoder` 或 `--slide_encoder`，总是产出特征。
- `--task seg`：仅组织分割。
- `--task coords`：仅切块坐标；要求 `--job_dir` 中已有分割结果。
- `--task feat`：仅特征提取；要求已有坐标（或提供 `--coords_dir`）并指定编码器。
- 只要分割+切块不要特征：先 `--task seg` 再 `--task coords`，使用同一 `--job_dir`。
- 用户建议**分阶段执行**（seg → coords → feat，同一 `--job_dir` 自动续跑），每步验证输出后再进入下一步，便于发现并排查错误；`--task all` 仅用于验证稳定的常规重跑。

## 核心参数（已核实默认值）

| 参数 | 默认 | 用途 |
|---|---|---|
| `--task` | `seg` | `{seg,coords,feat,all}` 流水线阶段 |
| `--wsi_dir` | 必填 | WSI 所在目录 |
| `--job_dir` | 必填 | 输出目录（可续跑） |
| `--gpus` | None | `0 1` 跨 GPU 分片；`-1` 强制 CPU（重复 `-1` 为多 CPU worker） |
| `--segmenter` | `hest` | `{hest,grandqc,otsu}`；`otsu` 为纯 CPU 回退 |
| `--seg_conf_thresh` | 0.5 | 降低（如 0.4）可保留更多组织 |
| `--remove_holes` / `--remove_artifacts` / `--remove_penmarks` | 关 | 掩膜后处理 |
| `--mag` | 20.0 | 提取倍率（允许浮点，如 1.25） |
| `--patch_size` | 512 | 切片边长（像素） |
| `--overlap` | 0 | 绝对像素；必须小于 `--patch_size` |
| `--min_tissue_proportion` | 0.0 | 0.3–0.7 可去掉弱边缘切片 |
| `--patch_encoder` | `conch_v15` | 补丁编码器名（见下表） |
| `--slide_encoder` | None | 切片编码器名（见下表） |
| `--patch_encoder_ckpt_path` / `--patch_encoder_img_size` | None | 覆盖权重 / 输入尺寸（仅对 patch encoder 生效） |
| `--batch_size` / `--seg_batch_size` / `--feat_batch_size` | 64 / auto / auto | 各阶段 batch；OOM 时调低 |
| `--max_workers` | auto | DataLoader worker 数；`0` 为单进程 |
| `--skip_errors` | 关 | 继续处理失败的切片 |
| `--clear_dead_locks` / `--dead_lock_max_age_hours` | 关 / 24 | 安全清理过期 `.lock` |
| `--search_nested` | 关 | 在嵌套子目录中查找切片 |
| `--custom_list_of_wsis` | None | 只处理 CSV 中的子集 |
| `--custom_mpp_keys` / `--reader_type` | None | mpp 元数据覆盖 / 强制读取器 `{openslide,image,cucim,sdpc,omezarr,czi}` |
| `--wsi_cache` / `--cache_batch_size` | None / 32 | 慢速存储时在本地 SSD 暂存切片 |
| `--coords_dir` | None | `--task feat` 复用已有切块坐标 |
| `--dump_patches*` | 关 | `coords` 阶段写出切片图像用于 QC |

## 分割模型权重（离线 / 国内网络）

`hest`（默认）与 `grandqc` 都需要模型权重，离线 / 国内网络无法自动下载时需手动配置：

- 权重配置文件：`TRIDENT\trident\segmentation_models\local_ckpts.json`（键：`hest`、`grandqc`、`grandqc_artifact`）。
- 所需权重：`hest` → `deeplabv3_seg_v4.ckpt`；`grandqc` → `Tissue_Detection_MPP10.pth`；`grandqc_artifact` → `GrandQC_MPP1_state_dict.pth`（`--remove_artifacts` / `--remove_penmarks` 时需要）。均来自 HuggingFace `MahmoodLab/hest-tissue-seg`。
- 推荐填绝对路径；相对路径相对于 `trident/segmentation_models/model_zoo/` 解析。文件不存在会被当作"无权重"，无网络时直接报 `FileNotFoundError`。
- 没有权重且无法下载 → 使用 `--segmenter otsu`（纯 CPU，无需权重，配 `--gpus -1`）。完整决策与配置步骤见 [experience-notes.md](experience-notes.md) 的"TRIDENT 预处理与模型权重 → 分割模型权重"。

## 编码器权重（离线 / 国内网络）

patch 特征提取（`--patch_encoder`）同样需要从 HuggingFace 下载权重：

- 配置文件：`TRIDENT\trident\patch_encoder_models\local_ckpts.json`，键为编码器名（`uni_v1`、`conch_v15`、`virchow` 等），值为本地权重路径（推荐绝对路径）。
- 或在命令中加 `--patch_encoder_ckpt_path <路径>`（支持 `.pt` / `.pth` / `.bin` / `.safetensors`；仅对 `--patch_encoder` 生效，`--slide_encoder` 时被忽略）。
- 使用前先确认用户是否已配置权重；未配置且无网络时会报错。slide 编码器权重配置在 `TRIDENT\trident\slide_encoder_models\local_ckpts.json`，机制相同。
- 完整决策流程见 [experience-notes.md](experience-notes.md) 的"TRIDENT 预处理与模型权重 → Patch 特征提取权重"。

## 编码器 → patch_size / mag 配对（不可偏离）

每个编码器在特定分辨率下训练；配错会得到无意义特征。

常用补丁编码器：

| 编码器 | 维度 | 必需参数 |
|---|---:|---|
| `uni_v1` | 1024 | `--patch_size 256 --mag 20` |
| `uni_v2` | 1536 | `--patch_size 256 --mag 20` |
| `conch_v1` | 512 | `--patch_size 512 --mag 20` |
| `conch_v15` | 768 | `--patch_size 512 --mag 20` |
| `virchow` | 2560 | `--patch_size 224 --mag 20` |
| `virchow2` | 2560 | `--patch_size 224 --mag 20` |
| `virchow2-cls` | 1280 | `--patch_size 224 --mag 20`（仅 CLS；PRISM2 使用） |
| `phikon` | 768 | `--patch_size 224 --mag 20` |
| `phikon_v2` | 1024 | `--patch_size 224 --mag 20` |
| `gigapath` | 1536 | `--patch_size 256 --mag 20` |
| `gigapath-flash` | 384 | `--patch_size 256 --mag 20` |
| `hoptimus0` / `hoptimus1` | 1536 | `--patch_size 224 --mag 20` |
| `musk` | 1024 | `--patch_size 384 --mag 20` |
| `ctranspath` | 768 | `--patch_size 256 --mag 10` |
| `resnet50` | 1024 | `--patch_size 256 --mag 20` |

完整注册表为 `run_batch_of_slides.py` 中 `--patch_encoder` 的全部选项（33 个编码器，含 KEEP、Hibou、Midnight、Mascaret、Gemma 4、Kaiko、Lunit 等）。

切片编码器（每个硬绑定一个补丁编码器——必须使用切片编码器要求的 patch size/mag）：

| 切片编码器 | 使用的补丁编码器 | 必需参数 |
|---|---|---|
| `titan` | conch_v15 | `--patch_size 512 --mag 20` |
| `threads` | conch_v15 | `--patch_size 512 --mag 20`（即将推出） |
| `prism` | virchow | `--patch_size 224 --mag 20` |
| `prism2` | virchow2-cls | `--patch_size 224 --mag 20` |
| `chief` | ctranspath | `--patch_size 256 --mag 10` |
| `gigapath` | gigapath | `--patch_size 256 --mag 20` |
| `gigapath-flash` | gigapath-flash | `--patch_size 256 --mag 20` |
| `madeleine` | conch_v1 | `--patch_size 256 --mag 10` |
| `feather` | conch_v15 | `--patch_size 512 --mag 20` |
| `feather_uni_v2` | uni_v2 | `--patch_size 256 --mag 20` |
| `care` | conch_v15 | `--patch_size 512 --mag 20` |
| `abmil` | 任意 | 仅 Python API（未训练的聚合器；`--slide_encoder abmil` 会报 TypeError） |

切片编码器运行也会写出中间补丁特征（`features_<patch_encoder>/`）——目录名按**补丁**编码器命名，而非切片编码器。`prism2` 使用 `virchow2-cls`，**不是** `virchow2`。

## 输出（`--job_dir` 下）

```
thumbnails/<slide>.jpg                    切片缩略图
contours/<slide>.jpg                      缩略图 + 组织轮廓叠加
contours_geojson/<slide>.geojson          组织多边形（可在 QuPath 编辑）
<mag>x_<ps>px_<ov>px_overlap/
    patches/<slide>_patches.h5            切块坐标（dataset `coords`，(n,2)）
    visualization/<slide>.jpg             切块网格叠加图
    patch_images/<slide>/*.png            仅 `--dump_patches` 时
    features_<enc>/<slide>.h5             补丁特征：`features` (n,dim) + `coords`
    slide_features_<enc>/<slide>.h5       切片特征：`features` (dim,)
    _config_*.json / _logs_*.txt          各阶段配置与日志
summary.md                                人类可读运行报告
runs/<id>.json                            机器可读运行清单
wsi_states/<slide>__<hash>.json           逐切片任务、尝试、错误、续跑信息
<output>.lock                             运行中的临时锁
```

特征 `.h5` 自带坐标（`coords` 与 `features` 同存）。用 `h5py` 检查。

TRIDENT 的 h5 特征用于 CLAM 训练时，推荐 H5 直通：用 [scripts/patch_clam_h5_training.py](../scripts/patch_clam_h5_training.py) 加 `--use_h5` 直接读 `h5_files/`；备选用 [scripts/h5_to_pt.py](../scripts/h5_to_pt.py) 生成 `pt_files/`。详见 [experience-notes.md](experience-notes.md) 的"TRIDENT 特征 → CLAM 训练"。

## 续跑、重试与锁

- 同一 `--job_dir` 重跑会跳过已完成的 (切片, 任务) 对并重试失败的。
- 改变 `--mag` / `--patch_size` / `--overlap` / 编码器会生成**新**输出目录（不续跑）。
- 过期 `.lock`（进程被杀后遗留）用 `--clear_dead_locks --dead_lock_max_age_hours 24` 清理；活动锁不会被删除。

## 转换为金字塔 TIFF

```powershell
trident convert --input_dir .\wsis --mpp_csv .\wsis\to_process.csv --job_dir .\pyramidal_tiff --downscale_by 1 --num_workers 1
```

`--mpp_csv` 必填：列为 `wsi,mpp`（wsi=文件名，mpp=微米/像素）。

## 处理自定义列表 / 补充 mpp

`--custom_list_of_wsis` 传入 CSV：

```csv
wsi,mpp
slide_001.tiff,0.5
slide_002.tiff,0.25
```

`wsi` 值相对 `--wsi_dir`；`mpp` 列为没有内嵌元数据的切片提供数值。仅当 mpp 已在切片元数据的非标准键中时使用 `--custom_mpp_keys`。

## 坑

- `--overlap >= --patch_size` 会令切块步长为 0 并**永久挂起**——无任何报错。
- `--task coords` / `--task feat` 在全新 `--job_dir` 上静默跳过（无前置阶段）。
- 只给 `--slide_encoder` 而用默认 `--task seg` → 只做分割，不产出特征。
- 无 GPU 机器必须显式 `--segmenter otsu`（默认 `hest` 需要 GPU）并配 `--gpus -1`。
- 分割模型权重（`hest` / `grandqc`）未配置且无网络时直接报 `FileNotFoundError`：先在 `local_ckpts.json` 填好本地权重路径，或改用 `--segmenter otsu`。
- `--segmenter grandqc` 默认 fp16 推理，可能产生 NaN 导致空掩膜；建议把 `trident/segmentation_models/load.py` 中 `GrandQCSegmenter._build` 的 `self.precision = torch.float16` 改为 `torch.float32`。
- `--patch_encoder resnet50` 加载本地权重时用 `weights_path.suffix` 判断格式，而该值可能是 `str`，会因 `str` 没有 `.suffix` 报错；建议改用 `os.path.splitext(weights_path)[1]`（位置 `trident/patch_encoder_models/load.py` 的 `ResNet50InferenceEncoder._build`）。
- patch / slide 编码器权重未配置且无网络时直接报错：先配置 `patch_encoder_models/local_ckpts.json`（或 `--patch_encoder_ckpt_path`），slide 编码器配置 `slide_encoder_models/local_ckpts.json`。
- `timm` 须为 `>=0.9.16,<2`；`transformers` 保持 4.x（5.x 会破坏 Hibou-L 和 TITAN；`gemma4-*` 是例外，需独立环境 + transformers 5）。
- `gigapath` / `gigapath-flash` / `prism2` 需要 FlashAttention；Blackwell GPU 上安装 `flash-attn>=2.7.3`（PyPI 只有 sdist）。
- 受限 HF 模型（UNI、CONCH、Virchow…）需要已批准的 HF 账号并 `huggingface-cli login`。
- `--remove_artifacts` 可能清空整张切片（如软焦 `.mrxs`）。检查 `wsi_states/` 中的 `artifact_removal_emptied_tissue`；该切片改用 `--remove_penmarks` 重跑。
- 在已有 `--job_dir` 上修改 `--min_tissue_proportion` / 分割设置重跑无效——坐标目录只按 mag/patch/overlap 命名。需要全新 `--job_dir`。
- `--patch_encoder_img_size` / `--patch_encoder_ckpt_path` 在 `--slide_encoder` 下会被静默忽略。
- 读取器自动识别错误时用 `--reader_type` 强制指定。

## 旧版 CLAM 坐标 → TRIDENT 特征

```powershell
python run_batch_of_slides.py --task feat --wsi_dir .\wsis --job_dir .\legacy_dir --patch_encoder uni_v1 --mag 20 --patch_size 256 --coords_dir .\extracted_mag20x_patch256_fp
```

`--wsi_dir` 仍然必填（特征从 WSI 像素读取）。
