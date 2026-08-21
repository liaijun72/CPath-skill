# 版本基线与本 skill 的适用范围

本 skill 的命令与补丁基于以下仓库版本编写、验证：

| 仓库 | 基线（commit / tag） | 提交时间 | 远程 |
|---|---|---|---|
| TRIDENT | `f3eb7f3`（tag `v0.3.2`，`pyproject.toml` 中 `version = 0.3.2`） | 2026-08-07 | https://github.com/mahmoodlab/TRIDENT.git |
| CLAM | `53e2409`（master） | 2025-04-14 | https://github.com/mahmoodlab/CLAM.git |
| TIAToolbox | `2.1.3`（目录 `tiatoolbox-2.1.3`） | — | https://github.com/TIA-Lab/tiatoolbox |

命令以各仓库当前 checkout 为准；TRIDENT 的 `pip` 包版本可能与仓库版本不同。补丁定义在 `assets/clam_patches/clam_patches.py`，目标是 CLAM 上述 commit 的原始文件。

## 上游更新后怎么办

1. **优先保持基线版本**：需要复现或稳定运行时，建议继续使用上述已下载的版本；若要更新，先备份旧版本。
2. **补丁脚本自带保护**：`scripts/patch_clam.py` 只会在"文件与 CLAM-master 原始片段一致"时替换，否则警告并跳过。因此 CLAM 更新后，脚本不会盲目覆盖，会提示需要人工检查。
3. **TRIDENT**：更新后先运行 `trident-doctor --profile base`，并用本 skill 的编码器表核对 `--patch_size` / `--mag` 配对；若参数新增或改名，以新版本 `python run_batch_of_slides.py -h` 为准。
4. **CLAM**：更新后先运行 `patch_clam.py --dry-run` 查看哪些补丁失配；如需要，更新 `assets/clam_patches/clam_patches.py` 中的原始/补丁片段并重新做"反向还原 → 正向重放逐字节一致"测试。
5. **TIAToolbox**：本 skill 的 HoverNet 流程按 `2.1.3` 的新 API 编写（`NucleusInstanceSegmentor` 已弃用，改用 `MultiTaskSegmentor`；`.predict()`/`.dat` 输出已移除，`hovernet_segment.py` 改为 `run()` + AnnotationStore 后自行导出 `.dat`）。更新后先运行 `python scripts/check_tiatoolbox_api.py --tiatoolbox_root <tiatoolbox仓库根目录>` 做只读核对：出现 `FAIL` 或明显 `WARN` 时，按报告调整 `hovernet_segment.py`，再写回本文件的版本号。若换用更早版本（仍用 `NucleusInstanceSegmentor`/`pretrained_model`）或更高版本，需同步调整 `hovernet_segment.py` 的调用方式。
6. **把验证过的新版本写回本文件**，保持 skill 与仓库版本一致。
