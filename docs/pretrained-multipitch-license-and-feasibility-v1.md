# 预训练多音高模型许可与可行性评估 v1

评估截止日期：2026-11-23。

## 1. 结论

本轮没有发现可以直接进入生产分发的预训练多音高权重。

唯一满足“代码许可、模型仓声明、训练数据许可均可追溯”并已在本地完成
安全加载与最小推理复现的候选，是 MR-MT3 模型仓中的
`slakh_f1_0.65.pth`。它是使用 Slakh 从零训练的 MT3 基线，不是
MR-MT3 的 memory-retaining checkpoint。MR-MT3 代码仓声明 MIT，
对应 Hugging Face 模型仓声明 MIT，训练脚本将该基线固定为
`dataset="Slakh"`，Slakh2100-redux 官方记录声明 CC BY 4.0。
[cite:1](#source-1) [cite:2](#source-2) [cite:3](#source-3)
[cite:4](#source-4)

该候选只获得“研究级技术审计”准入，不获得生产准入。原因是模型仓的统一
MIT metadata 不是针对每个权重的独立模型卡，且生产分发仍需对权重来源、
训练数据归属、归因义务和依赖许可证做一次独立法律复核。

现有 Worker 自动下载的 `mt3.pth` 不是上述 Slakh-only 候选。MR-MT3
训练脚本把它明确称为 “MT3 official checkpoint”；官方 MT3 的混合任务包含
MAESTRO、GuitarSet、URMP、MusicNet、Cerberus4 和 Slakh，其中 MAESTRO
采用 CC BY-NC-SA 4.0。因此，即使承载该文件的模型仓声明 MIT，也不能把
`mt3.pth` 描述为许可已清晰的生产权重。[cite:2](#source-2)
[cite:5](#source-5) [cite:6](#source-6)

## 2. 准入标准

候选必须同时满足以下条件：

1. 代码许可证可定位到实际推理实现及其 vendored 依赖。
2. 权重有明确发布者、固定文件、内容哈希和适用于该制品的许可声明。
3. 训练数据集与配方可追溯，且不存在未解决的非商用、禁止衍生或用途限制。
4. 输出包含可映射到秒和 MIDI pitch 的多音高事件或激活。
5. checkpoint 可用安全模式加载；不接受必须执行任意 pickle 对象的制品。
6. 本地最小推理可复现，且完整校准的资源成本可由受控执行器承担。

代码许可、权重许可和训练数据许可分别判断。任何一层未知都不能由另一层的
宽松许可证补足。

## 3. 统一比较

| 候选 | 代码 | 权重声明 | 训练来源与许可 | 本地状态 | 决策 |
| --- | --- | --- | --- | --- | --- |
| Slakh-only MT3 `slakh_f1_0.65.pth` | MR-MT3: MIT | HF 模型仓: MIT | Slakh2100: CC BY 4.0 | 安全加载和 4 秒推理成功 | 条件准入研究审计 |
| MR-MT3 scratch memory checkpoints | MR-MT3: MIT | HF 模型仓: MIT | 配方指向 Slakh | 未完成逐制品安全加载 | 暂缓，优先级低于已复现基线 |
| Official MT3 `mt3.pth` | MT3: Apache-2.0；适配器: MIT | 承载仓统一标记 MIT | 六数据集混合；MAESTRO 为 CC BY-NC-SA 4.0 | 已存在项目适配 | 生产阻断，仅研究 |
| YourMT3+ | GitHub: GPL-3.0；HF Space: Apache-2.0 | Space 内有 checkpoint，但无独立权重条款 | 多数据集混合，包含 MAESTRO 等 | 未进入本轮复现 | 淘汰 |
| Jointist | 未找到可核验的正式代码许可证 | 演示页未给出制品级权重许可 | 论文使用 Slakh2100 | 无可审计发布包 | 淘汰 |
| Omnizart music | MIT | 外部下载 checkpoint 无独立模型卡 | 文档支持 MusicNet；MusicNet 为 CC BY 4.0 | 官方说明 ARM macOS 不兼容 | 暂缓 |
| Timbre-Trap | MIT | HF Space 提供 `tt-orig.pt`，无 license metadata | 训练脚本使用 URMP mixtures | 未复现 | 暂缓 |
| FretNet / TabCNN | FretNet: MIT；部分 TabCNN 实现无许可证 | 未找到官方、固定、许可明确的预训练包 | GuitarSet 六折训练 | 不满足预训练候选定义 | 淘汰 |
| piano transcription | Apache-2.0；推理仓 MIT | Zenodo checkpoint: CC BY 4.0 | MAESTRO: CC BY-NC-SA 4.0 | 仅钢琴域 | 淘汰 |
| Harmonica | 未公开 | 未公开 | 论文描述多源训练，未发布可核验清单 | 只有论文和产品演示 | 观察 |

说明：

- GuitarSet 当前 Zenodo 记录声明 CC BY 4.0；本轮不沿用旧的
  “CC BY-NC” 二手描述。[cite:7](#source-7)
- MusicNet 当前 Zenodo 记录声明 CC BY 4.0。[cite:8](#source-8)
- 表中“淘汰”只表示不能进入本项目当前预训练多音高审计，不评价论文质量。

## 4. 主要候选证据

### 4.1 Slakh-only MT3

MR-MT3 仓库 README 和 LICENSE 均声明 MIT。`train.sh` 的第一项实验明确写为
“trains MT3 from scratch”，并固定 `config_slakh_f1_0.65`、
`model="MT3Net"` 和 `dataset="Slakh"`。Hugging Face 模型仓同时列出
`slakh_f1_0.65.pth`、`mt3.pth` 和多个 MR-MT3 checkpoint，仓级 metadata
声明 MIT。[cite:1](#source-1) [cite:2](#source-2) [cite:3](#source-3)

Slakh2100-redux 官方 Zenodo 记录说明数据由对齐的多轨音频与 MIDI 构成，
包含 2,100 个混音、145 小时数据，并声明 CC BY 4.0。该记录同时警告原始
split 存在重复 MIDI；后续任何重训练必须使用 redux/omitted 规则，不能直接
复用有泄漏的旧 split。[cite:4](#source-4)

本地冻结制品：

- 文件：`slakh_f1_0.65.pth`
- 大小：`183637952` bytes
- SHA-256：
  `a9fc728af2b7e72aa0517c1fe2f4dddb3f01211e7a2da467277593733d6f080b`
- 安全加载：`torch.load(..., weights_only=True)` 成功
- state dict：193 个 key，全部为 Tensor
- 模型装载：missing keys `0`，unexpected keys `0`
- 4 秒输入：生成 46 个 note-on，pitch 范围 `38–71`
- CPU 耗时：`283.954 s`，real-time factor `70.988`
- MPS：同一输入 10 分钟未完成，已停止

268 条校准音频总时长约 3.58 小时。按 CPU 烟雾测试外推超过 250 小时，
当前机器不适合完整审计。该外推只用于资源停止决策，不是模型性能结果。

### 4.2 Official MT3 checkpoint

官方 MT3 代码采用 Apache-2.0，并提供多乐器预训练 checkpoint。
任务注册表的训练 mixture 明确包含 MAESTRO v3、GuitarSet、URMP、
MusicNet-EM、Cerberus4 和 Slakh。[cite:5](#source-5)

MAESTRO 官方页面声明 CC BY-NC-SA 4.0。[cite:6](#source-6)
因此，当前 `mt3.pth` 不能因为承载仓标注 MIT 就被描述为可商用权重。
项目中的 `mr-mt3` 标识只能继续作为适配器兼容 ID，不能作为权重身份。

### 4.3 YourMT3+

YourMT3 GitHub 仓库被 GitHub 标识为 GPL-3.0；Hugging Face Space 的
metadata 则声明 Apache-2.0，并直接存放多个 checkpoint。两处声明的对象和
范围不一致，Space 也没有给目标 checkpoint 单独的权重许可证。
[cite:9](#source-9) [cite:10](#source-10)

Space 文件树包含 MAESTRO、GuitarSet、MusicNet、Slakh、URMP 等数据处理
模块。未获得逐 checkpoint 的训练配方和数据许可闭包前，不进入本地审计。

### 4.4 Omnizart 与 Timbre-Trap

Omnizart 代码仓采用 MIT，文档提供 checkpoint 下载并明确提示当前 ARM
macOS 不兼容。[cite:11](#source-11) 其 music 路线可使用 MusicNet，
而 MusicNet 官方记录声明 CC BY 4.0；但 checkpoint 下载入口没有独立模型卡
或逐制品许可，故暂缓。[cite:8](#source-8)

Timbre-Trap 代码仓采用 MIT，README 指向 Hugging Face Space 中的
`tt-orig.pt`。该 Space 当前没有 license metadata；训练脚本的启用配置以
URMP mixtures 为训练集。代码开放不能替代权重和 URMP 使用条款的核验。
[cite:12](#source-12) [cite:13](#source-13)

### 4.5 Harmonica

Harmonica 论文于 2026-09 发布，描述了一组高效的 instrument-agnostic
模型，项目页称其已用于 BandLab Audio-to-MIDI。论文和项目页都没有提供
官方代码仓、可下载权重、模型许可证或完整训练数据清单，因此只能列为观察项，
不能进行本地技术审计。[cite:14](#source-14) [cite:15](#source-15)

## 5. 技术审计决策

下一次运行只允许使用
`slakh-mt3-candidate-completion-v1-preregistration.md` 中固定的
Slakh-only checkpoint 和数据边界：

1. 先在 CUDA 隔离执行器上做固定资源 pilot。
2. pilot 只验证运行时、schema、确定性和资源预算，不作质量准入。
3. 资源门禁通过后，才运行 268 条 formal-v3 train 内校准分区。
4. 不读取 governed validation、test、sealed 或人工待审核队列。
5. 不创建新 onset group，不训练、不微调、不晋级生产模型。

若没有可用 CUDA 执行器，则该路线保持“技术可复现、完整质量未知”，不会回退到
当前机器上的 250 小时 CPU 任务。

## Sources

<a id="source-1"></a>[cite:1] MR-MT3 source repository and MIT license:
https://github.com/gudgud96/MR-MT3

<a id="source-2"></a>[cite:2] MR-MT3 training commands:
https://github.com/gudgud96/MR-MT3/blob/master/train.sh

<a id="source-3"></a>[cite:3] MR-MT3 Hugging Face model repository:
https://huggingface.co/gudgud1014/MR-MT3

<a id="source-4"></a>[cite:4] Slakh2100-redux dataset record and CC BY 4.0:
https://zenodo.org/records/4599666

<a id="source-5"></a>[cite:5] Official MT3 repository and task mixture:
https://github.com/magenta/mt3

<a id="source-6"></a>[cite:6] MAESTRO dataset and CC BY-NC-SA 4.0:
https://magenta.withgoogle.com/datasets/maestro

<a id="source-7"></a>[cite:7] GuitarSet v1.1.0 and CC BY 4.0:
https://zenodo.org/records/3371780

<a id="source-8"></a>[cite:8] MusicNet and CC BY 4.0:
https://zenodo.org/records/5120004

<a id="source-9"></a>[cite:9] YourMT3 GitHub repository:
https://github.com/mimbres/YourMT3

<a id="source-10"></a>[cite:10] YourMT3 Hugging Face Space:
https://huggingface.co/spaces/mimbres/YourMT3

<a id="source-11"></a>[cite:11] Omnizart source, checkpoint workflow, and ARM note:
https://github.com/Music-and-Culture-Technology-Lab/omnizart

<a id="source-12"></a>[cite:12] Timbre-Trap source and training configuration:
https://github.com/sony/timbre-trap

<a id="source-13"></a>[cite:13] Timbre-Trap Hugging Face Space:
https://huggingface.co/spaces/cwitkowitz/timbre-trap

<a id="source-14"></a>[cite:14] Harmonica paper:
https://arxiv.org/abs/2609.04640

<a id="source-15"></a>[cite:15] Harmonica project page:
https://www.oulongshen.xyz/amt
