# CPath-skill 使用说明

`CPath-skill` 是由李艾钧工作室基于自身实践经验与文献总结开发的计算病理学命令行工作流 skill。它基于本地 CLAM、TRIDENT 与 TIAToolbox 仓库，将「组织分割 → patch 裁切 → 深度特征提取 → 弱监督 MIL 训练 / 评估 → 注意力热图 → 核实例分割与细胞形态统计」这条常见分析链路固化下来，并附带可复用的补丁、依赖基准、报告模板与 API 检查器。

详细操作以 [SKILL.md](SKILL.md) 和 [references/experience-notes.md](references/experience-notes.md) 为准；本文只做概览。

## 优点

1. 打通 TRIDENT 与 CLAM 框架，并对其中的常见坑点做了防御性处理。
2. 在注意力热图基础上，规范了用 HoverNet 进行核分割与形态学分析的后续流程，进一步提升研究的可解释性与落地价值。
3. 对实践中的常见错误与分析路径做了针对性优化。

## 使用前准备

- **创建 Python 环境**：具体配置可参考 [SKILL.md](SKILL.md) 与 [references/experience-notes.md](references/experience-notes.md)，也可让智能体依据 skill 提示完成安装。
- **放置 skill**：将本 skill 下载到 Codex 的 skills 目录下。
- **准备仓库与数据**：在项目目录下用 `git clone` 获取 CLAM 与 TRIDENT 仓库；下载 TIAToolbox 2.1.3 压缩包并解压到项目目录；将包含病理切片的数据目录也放在项目目录下。注意备份，数据存储格式见 [SKILL.md](SKILL.md) 与 [references/experience-notes.md](references/experience-notes.md)，也可直接在 Codex 中询问获取建议。
- **执行方式**：让 Codex 以项目文件夹作为 Project 根目录执行任务，提示智能体按本 skill 分析数据，推荐使用 PLAN 模式。
- **学习资料**：后续李艾钧工作室公众号会发布如何使用 Codex 利用该 skill 分析的视频，供零基础同学参考。

## 目录结构

```text
CPath-skill/
├─ SKILL.md                         # 入口与操作规则
├─ README.md                        # 本文档
├─ agents/openai.yaml
├─ assets/clam_patches/             # CLAM 补丁与训练指标实现
├─ references/                      # CLI 参考、经验笔记、依赖基准、版本基线
├─ scripts/                         # 可执行脚本（补丁、HoverNet、统计、检查器等）
└─ templates/                       # 脱敏分析报告模板
```

## 免责说明

- 本 skill 及其脚本、命令、报告模板仅用于学术研究与技术交流，输出结果（模型预测、热图、统计分析等）不构成医学诊断或临床决策依据。
- 使用者应自行备份原始数据与重要结果；因使用本 skill 造成的任何数据丢失、覆盖、误操作或结果偏差，本 skill 及作者不承担责任。
- 本 skill 依赖的第三方仓库、模型权重与依赖库，其版权、许可与可用性归各自上游所有；使用者需自行确认并遵守相应许可（尤其 gated / 受限模型）。
- 命令与参数基于特定版本仓库编写，上游更新后可能失效，请以实际仓库帮助信息为准，并在运行前核对。
