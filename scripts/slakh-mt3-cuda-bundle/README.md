# Slakh-only MT3 Windows CUDA 审计包 fast-r3

此包是 `slakh-mt3-candidate-completion-v1` 的完整修复版本，包含冻结模型、
268 条 calibration 输入、候选缓存、审计源码和纯 Python 管理入口。

包内不包含 `.venv`，不会覆盖现有 Python 环境，也不包含 PowerShell 脚本。

## 运行条件

- Windows 10/11 x64
- NVIDIA CUDA GPU
- 已通过 fast-r2 Pilot 的原审计目录
- 原目录中的 `.venv`，Python 3.12 及冻结依赖版本保持不变
- 建议将包根目录保持在短路径，例如 `D:\mt3-audit`

## 覆盖安装

1. 关闭仍在运行的旧审计进程。
2. 使用 Windows 资源管理器将完整 ZIP 解压并覆盖到原审计目录。
3. 不要删除或移动原目录中的 `.venv`。
4. 在该目录打开终端，运行：

```text
.venv\Scripts\python.exe upgrade.py
```

`upgrade.py` 会：

- 检查保留的 `.venv` 和完整包文件；
- 删除旧版 PowerShell 脚本；
- 从 `results/pilot-report.json` 自动迁移已通过的 Pilot 报告；
- 删除 fast-r2 的失败审计日志和不完整结果；
- 保留 Pilot、模型、音频和 Python 环境。

输出中的 `pilot_ready` 为 `true` 时可以直接开始正式审计。

## 正式审计

```text
.venv\Scripts\python.exe audit.py
```

旧 fast-r2 运行没有断点，因此第一次 fast-r3 运行会从 `0/268` 开始。
fast-r3 每完成一条记录就原子保存聚合断点，每 16 条更换一次 CUDA 子进程。
关闭终端、重启电脑或 CUDA 子进程异常后，再执行同一命令即可继续。

不要使用 `--restart`，除非明确需要删除当前断点并从零开始：

```text
.venv\Scripts\python.exe audit.py --restart
```

## 硬件性能与竞争

冻结的推理配置保持批次 16、FP16 autocast、TF32 和 decoder KV cache。
GPU 空闲时按该配置持续运行，不人为限速。

每个子进程启动前默认要求：

- 可用显存至少 `4096 MiB`
- GPU 利用率不高于 `50%`
- 可用系统内存至少 `4096 MiB`
- CPU 利用率不高于 `85%`

条件不满足时控制器每 30 秒检查一次并等待。若游戏或其他负载在子进程运行
期间启动并引发 CUDA/OOM，当前条目不会提交，子进程退出；资源恢复后会从该
条目自动重试。

Windows 审计子进程使用低于普通前台程序的调度优先级。机器空闲时不会人为
限速；出现 CPU 竞争时，游戏和其他前台程序优先获得 CPU 时间。

可提高保守程度：

```text
.venv\Scripts\python.exe audit.py --min-free-gpu-memory-mib 6144 --max-gpu-utilization-percent 20 --min-free-system-memory-mib 8192 --max-cpu-utilization-percent 60
```

CPU 和系统内存由 Windows 调度器正常共享。审计不会动态修改冻结批次或评分
算法，避免因资源竞争改变正式结果。

## Pilot 缺失时

若 `upgrade.py` 输出 `pilot_ready: false`，使用纯 Python 重新运行 Pilot：

```text
.venv\Scripts\python.exe pilot.py
```

Pilot 通过后再运行 `audit.py`。

## 校验与结果

校验完整包内文件：

```text
.venv\Scripts\python.exe tools\verify_bundle.py
```

审计完成后会自动生成：

```text
slakh-mt3-cuda-results.zip
slakh-mt3-cuda-results.zip.sha256
```

需要重新收集已有结果：

```text
.venv\Scripts\python.exe collect.py
```

清理运行缓存和正式审计结果但保留 `.venv` 与 Pilot：

```text
.venv\Scripts\python.exe cleanup.py
```
