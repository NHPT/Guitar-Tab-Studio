# Pitch completion v2 数据处理与复核

此流程处理官方 Guitar-TECHS 和弦、音阶档案、既有 729 条训练候选的隔离
审计和 v2 研究训练。2026-11-25 用户已授权移除全量人工复核启动门禁，
控制协议见 `pitch-completion-v2-training-amendment.md`。第 3–5 节的人工作台
作为可选审核工具保留；其未完成状态不阻塞研究训练。旧 268 条校准记录的
用途保持原样；永久失去的是全新独立验证资格。

## 1. 下载与原始导入

在项目根目录执行，所有缓存、临时文件和输出均留在本项目：

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=services/worker
export TMPDIR="$PWD/.tmp"
export XDG_CACHE_HOME="$PWD/.cache"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"

.venv/bin/python -m stringtrace_ml.download_guitar_techs_polyphonic \
  --output-directory apps/api/data/training/guitar-techs-polyphonic-v2/archives \
  --source-record .tmp/guitar-techs-v2-source.json \
  --report apps/api/data/training/guitar-techs-polyphonic-v2/archive-acquisition.json \
  --workers 16 --chunk-mib 4

.venv/bin/python -m stringtrace_ml.import_guitar_techs_polyphonic \
  --archive-root apps/api/data/training/guitar-techs-polyphonic-v2/archives \
  --output apps/api/data/training/guitar-techs-polyphonic-v2/contract \
  --align
```

续传需要保持已冻结的分块大小。已完成的档案会先校验大小与 MD5；未完成的
分块按 SHA-256 核验后恢复。每次只暂存一个用于对齐的 WAV，不展开整个档案。

导入先固定内容分配，再计算标签与时间修正。40 种练习中，32 种只允许 P1
作为训练候选，8 种只允许 P2 作为验证候选，另一演奏者的对应录音全部隔离。
每个录音的直录与音箱麦克风视图绑定同一用途。

原始 MIDI 的全部事件、重复拨弦、同音和弦及无效品位均保留。时间修正独立
保存；越界与逐弦重叠区域标为未知。标注完整性确认前，不把未标注区间用作
静音负例。

## 2. 新旧数据共同审计

```bash
.venv/bin/python -m stringtrace_ml.pitch_completion_v2_data \
  --formal-manifest apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl \
  --report apps/api/data/training/guitar-techs-polyphonic-v2/existing-pool-component-audit.json \
  --additions apps/api/data/training/guitar-techs-polyphonic-v2/contract/raw-recordings.jsonl \
  --cross-pool-report apps/api/data/training/guitar-techs-polyphonic-v2/cross-pool-identity-audit.json
```

审计从冻结的 formal-v3 训练成员重建 729/268 边界，只使用 729 条候选的
数据谱系，不加载旧模型或受保护评测音频。旧数据的音频、MIDI 哈希来自既有
来源记录；报告明确说明没有重新读取全部旧音频验证这些声明。

符号内容比较统一为按顺序排列的弦、绝对品位与推导音高。新增 P1 绑定旧 P1
演奏者，不能因档案名或音频视图不同而被拆入内部选择。报告中的划分始终是
未准入的可行性草案；缺失谱系证据不会被自动补成“无重叠”。

## 3. P1 对齐复核材料

波形生成依赖 worker 的 `data-audit` 可选依赖。安装依赖时须使用项目内
解释器、缓存和临时目录。

```bash
.venv/bin/python -m stringtrace_ml.prepare_polyphonic_alignment_review \
  --contract apps/api/data/training/guitar-techs-polyphonic-v2/contract \
  --archives apps/api/data/training/guitar-techs-polyphonic-v2/archives \
  --output apps/api/data/training/guitar-techs-polyphonic-v2/P1-alignment-review
```

生成器对每个 P1 训练候选的两种视图抽取前、中、后三个起音位置，产出 WAV、
波形 PNG、冻结抽样配方和空白 CSV。原始 `manual-review.csv` 保持不动，人工
确认真实音头后，在 `manual-review.completed.csv` 副本填写源录音中的观测
秒数、审核者和结论。自动估计值不能冒充人工真值。已有人工 CSV 不允许被
重新生成覆盖。

可选人工审核可检查中位绝对误差 20 ms、95 分位 50 ms 的原始研究目标。
短片段复核不能证明整段标注完整；研究训练使用正例和未知掩码，不等待整段复核。
P2 审核材料和质量结论由隔离审核流程持有，不进入本 P1 材料。

## 4. 来源补证与人工结果校验

```bash
.venv/bin/python -m stringtrace_ml.pitch_completion_v2_gate_audit \
  --formal-manifest apps/api/data/training/governed-v1/formal-training-manifest-v3.jsonl \
  --contract apps/api/data/training/guitar-techs-polyphonic-v2/contract \
  --review-directory apps/api/data/training/guitar-techs-polyphonic-v2/P1-alignment-review \
  --output apps/api/data/training/guitar-techs-polyphonic-v2/gate-evidence
```

该命令核验原始候选音频、旧逐弦 MIDI、原创合成配方和混音元数据，并生成
未填写的完整音频视图检查表及审核声明。它保留未知会话、未核验的源音频和
未保留的中间混音状态，不编造谱系或人工审核结果。

其中 `parent-metadata-exposure-supplement.json` 单独记录衍生来源在冻结训练
元数据中的匹配和历史使用状态。199 条声明均有匹配，49 条指向旧 268 条
已使用记录。该关联不代表这些祖先音频已经重新读取，也不改变当前角色。
已有完整音频审计后，可在上述命令追加 `--parent-metadata-only` 仅更新这份
补证及汇总，不重复音频审计或改写原始清单。

人工复核完成后，在 `review-attestation-template.json` 的另存副本中填写
审核者列表、completed CSV 的 SHA-256、完成时间和人工观测确认。完整性
检查表也另存为 completed 副本，填写每个音频视图的实际完整审核结论。
在上述命令追加以下参数即可校验：

```bash
--reviewed-csv apps/api/data/training/guitar-techs-polyphonic-v2/P1-alignment-review/manual-review.completed.csv \
--attestation apps/api/data/training/guitar-techs-polyphonic-v2/gate-evidence/review-attestation.completed.json \
--completeness-review apps/api/data/training/guitar-techs-polyphonic-v2/gate-evidence/P1-completeness-review.completed.json
```

命令校验固定样本与源身份、观测时间范围、人工声明和完整性检查。起音结果
未全部完成并绑定审核声明之前，不报告残差中位数或 95 分位数。拒绝或无法
判定的样本不会从总体移除。即使 P1 子门禁通过，P2 与完整谱系等 G1 条件
仍须单独满足，命令不会自动放行训练。

## 5. 本地人工复核工作台

在项目根目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/worker \
  .venv/bin/python -m stringtrace_ml.p1_review_server --port 5192
```

打开 [P1 人工复核](http://127.0.0.1:5192/)。端口被占用时指定另一个空闲端口。
服务仅绑定本机回环地址；全部界面、试听和保存操作均在本地执行。

起音入口覆盖冻结的全部 192 条记录。试听并查看波形后，点击实际音头或填写
源录音秒数，必要时用缩放和 1 ms 按钮微调。填写审核者、结论及人工观测确认，
保存本条。审核结果写入 `manual-review.completed.csv`，刷新页面后可以恢复。
自动估计仅作参考线，人工观测初始为空。

整段入口覆盖 64 个完整音频视图。音频按需从 P1 档案分段读取，不展开整个
ZIP；第一次打开时核验对应音频成员哈希。结合六弦时间轴与原始事件表审阅，
逐项确认漏标、误标、连续重复拨弦、弦品位置，保留具体问题。通过结论要求
所有检查完成且问题列表为空。记录保存到
`P1-completeness-review.completed.json`，底稿和源标注保持不变。

保存操作更新 P1 子门禁报告及汇总，拒绝或无法判定的记录保留在总体中。
声明在全部起音记录通过后，由审核者明确确认并导出，保存为
`review-attestation.completed.json`，同时下载副本。声明绑定当前 CSV
SHA-256，修改起音结果后需要重新导出。完整性子门禁仍单独判断。
工作台不会放行 CPU/GPU 训练或打开 P2 音频。

工程验证只使用项目内的独立合成样本：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/worker \
  .venv/bin/python -m unittest services/worker/test_p1_review_workspace.py -v
```

## 6. 训练门禁

CPU/GPU 训练已获用户授权。可执行启动前审计以重新核验真实审核状态、原始
训练来源音频、对齐修正合同及 CPU/MPS 运行环境：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/worker \
  .venv/bin/python -m stringtrace_ml.pitch_completion_v2_preflight
```

该命令仅核验声明为 TRAIN 的原始祖先音频字节，不读取历史 test、review、
sealed 音频或分析旧 268 条标注。199 个原始来源已实际核验，其中 49 个在
当前原始候选子集之外。历史使用关联继续保留，当前训练成员没有变化。

命令同时检查 80 对修正的身份、事件保留、固定方法和幅度上限，明确列出
尚未通过的门禁。P2 仅做原始标注结构盘点，不把原始音符数当作漏音目标数。
结果写入 `training-start-preflight.json` 及对应支撑报告，汇总同步更新。

该审计不执行训练。现有 `train_pitch_completion` 属于已关闭的 residual v1，
不是 v2 训练入口。

当前启动条件是来源身份、自动对齐合同、保守组件隔离、输入和配置哈希冻结。
未知会话保留实际状态；内部选择仅为开发数据。P2 人口和独立性检查在模型
冻结后的评估准入执行，P2 音频不可进入本训练器。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/worker TMPDIR="$PWD/.tmp" \
  .venv/bin/python -m stringtrace_ml.pitch_completion_v2_inputs

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=services/worker TMPDIR="$PWD/.tmp" \
  XDG_CACHE_HOME="$PWD/.cache" PYTORCH_ENABLE_MPS_FALLBACK=0 \
  .venv/bin/python -m stringtrace_ml.train_pitch_completion_v2
```

第一条创建不可覆盖的输入承诺，核验全部旧音频和四份档案，只展开训练获准
的 64 个 P1 音频视图。第二条核验输入与实现哈希，执行 CPU 确定性、有限
梯度、512 组过拟合和单轮质量检查；通过后自动启动从零初始化的完整 MPS
模型。完整训练固定 12 轮，配置在 `configs/pitch-completion-v2-training.json`。
P1 仅监督已知正例辅助任务，稀疏未标注区间保持未知。

实时状态在 `pitch-completion-v2-training-status.md`，完整日志和私有恢复快照
在训练目录。已经启动的冻结实验不能重复执行。快照不表示生产模型已更新。

首次运行曾因诊断 NPY 写入触发磁盘空间保护。一次存储恢复已停用该磁盘
缓存，内存缓存和数值变换保持不变；原训练器和输入承诺未修改。详情见
`pitch-completion-v2-storage-runtime-amendment.md`。该恢复不是质量门禁失败
后的模型重试，原中断状态和日志继续保留。
