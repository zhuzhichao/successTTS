# successTTS

> **bilibili 模型使用许可协议（衍生品合规说明，第 4.1(a) 条及第 3.4 条）**
>
> **该衍生品对原模型所作的任何改动与原模型原始权利人无关，原始权利人对该衍生品不背书、不担保、不承担责任。**
>
> 本项目基于 [bilibili IndexTTS 2.0](https://github.com/index-tts/index-tts) 构建，完整保留原始协议与免责声明文件（[LICENSE](./LICENSE)、[LICENSE_ZH.txt](./LICENSE_ZH.txt)、[DISCLAIMER](./DISCLAIMER)）。
> **下游用户提示**：使用、修改或再分发本衍生品及其产出内容时，须同样遵守《bilibili 模型使用许可协议》（包括但不限于保留原始版权与许可协议、遵守月活/年收入超 1 亿商业许可门槛、不将模型或其衍生品用于改进第三方商业 AI 模型、不用于第 4.2 条禁止的高风险场景等）。本项目不包含任何模型权重，请自行从官方合法渠道获取原模型权重。

---

<p align="center">
  <b>面向大批量角色配音的 IndexTTS 2.0 高性能推理引擎</b><br/>
  单进程微批 · 长度分桶 · 8 GB 显存 FP16 可跑 · 多进程并发 · 防削波审计 · 前端注音与术语表
</p>

<p align="center">
  <img alt="version" src="https://img.shields.io/badge/version-0.1.0-2563eb"/>
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-3776ab"/>
  <img alt="backend" src="https://img.shields.io/badge/backend-ROCm%20%7C%20CUDA-555"/>
  <img alt="license" src="https://img.shields.io/badge/wrapper%20code-MIT-15803d"/>
</p>

## 一眼看懂

同一张 **AMD Radeon RX 6800 XT**、同样 100 句真实长短台词，上游 IndexTTS 2.0 生成 359.9 秒音频要 **506.7 秒**；successTTS 生成 370.2 秒音频只要 **371.3 秒**。在 **NVIDIA RTX PRO 6000 Blackwell** 上开 4 个进程并发，每小时可产出约 **4.9 小时**音频。

| 关注点 | 结论（全部来自真实硬件实测） |
| :--- | :--- |
| **快多少** | RX 6800 XT 上实时倍数（xRT，下文解释）从 **0.73× → 1.19×**（+63%）；NVIDIA L4 上 **1.06× → 2.01×**；Blackwell 4 进程并发 **4.87×** |
| **质量有没有损** | 贪心解码下 48/48 句离散语音码 **100% 逐位一致**，CFM Mel 余弦 `0.999959`，时长差 `0.0000 s`，0 串音；100 句真实台词的 ASR 回读通过率高于上游 |
| **小显存能不能跑** | 8 GB 的 RX 7600M XT 用 FP16 稳定运行，峰值 `6.71 GB`，显存不足时自动降批 `B=2→1→2`，0 崩溃 |
| **会不会爆音** | 每句在 PCM16 量化前限幅到 `0.8899`（上限 `0.89`），并随结果返回审计字段，全平台 0 削波 |
| **怎么用** | `pip install -e ".[audio]"` 后一行 `successtts-server --profile pc_16g ...` 起服务，或直接调用 Python API |

> **指标口径**：本文所有速度都按「生成了多少秒音频」来算，不按「句数」算（台词长短不一，按句数会失真）。
> - **实时倍数 xRT** = 产出音频秒数 ÷ 墙钟耗时秒数。`1.00×` 表示生成 1 秒音频正好耗时 1 秒，越大越快。
> - **实时率 RTF**（Real-Time Factor）= 墙钟耗时秒数 ÷ 产出音频秒数，是 xRT 的倒数，越小越快。
> - **每小时产出音频** = xRT × 60，单位「分钟/小时」。
> - 除特别注明外，耗时都是剔除首次模型加载后的 GPU 稳态耗时。

---

## 近期更新

| 日期 | 亮点 |
| :--- | :--- |
| **2026-12-16** | ⛳️ **纯 GPU 向量化 WaveNet 精确反射填充修复（`8373e7b`）**：修复上游 `s2mel` CFM WaveNet 在 `B>1` 异长微批下尾帧越界补齐/反射到无效零区导致的短句尾音发虚、重影与杂音问题；采用零主机同步的纯 GPU `torch.gather` 精确反射索引（覆盖 `L <= pad` 极短句，与上游 `encodec.pad1d` 逐位对齐）。三平台 2 短 + 2 长真混批 `B=4` 贪心对拍全部 16/16 采样长度一致（RX 6800 XT 最大波形差 `0.0021`、NVIDIA L4 `0.00034`、Blackwell `0.00256`，关闭 TF32 严格 FP32 口径）；150 句真实 1–4 字短句配对实测较上游直调保持 **`1.18×`** 音频秒提速（同句墙钟 `1.09×`），严格双盲复听零声学失真反馈 |
| **2026-12-15** | ⛳️ **四款显卡实测矩阵发布**：AMD ROCm 与 NVIDIA CUDA 两条后端、8 GB 到 96 GB 显存全覆盖（见[性能基准](#性能基准)） |
| **2026-12-15** | **96 GB Blackwell 4 进程并发达到 `4.87×` 实时**：4 个独立进程真并发，GPU 利用率 92–99%，48 句峰值显存 `36.9 / 95.6 GB`，与 L4 产出的声纹相似度中位数 `0.9999` |
| **2026-12-15** | **24 GB L4 FP16 双进程达到 `2.01×` 实时**：较 FP32 单进程提速 +89.5%；单/双进程 48/48 句 WAV 逐比特一致；新增 `colab_l4_fp32` 档位、`model_kwargs` 透传与实际精度属性 |
| **2026-12-15** | 微批执行器支持 `should_stop` 批间停止回调；`save_evidence` 返回每句所属批次（`batch_member_indices` / `segment_batches`） |
| **2026-12-14** | **8 GB 低显存 FP16 + 显存不足自动退避**：`SyncBatchExecutor` 遇显存不足自动降批 `B=2→1→2`，单句失败隔离不拖累整批；仍不够时抛出 `SuccessTTSOOMError` 交给调度方转大显存卡重跑 |
| **2026-12-14** | **单进程微批引擎 + 长度分桶**：`B=2~4` 句同批推理，按长度分桶减少补齐浪费，精确掩码；修复上游 `ConformerEncoder` 补齐泄漏与 `B>1` 串音问题，`pc_16g` 默认 `B=4 W=24` |
| **2026-12-14** | **确定性等价门禁**：三处张量检查点比对 + Whisper 语音识别回读，48/48 句语音码 100% 一致才放行 |
| **2026-12-14** | **前端注音与术语表适配器**：`<word\|reading>` 多音字注音、分层通用/游戏术语表（NFKC 规范化、sha256 校验、残留缩写告警） |
| **2026-12-14** | HTTP 服务加固：Bearer 鉴权、`429` 排队上限、`413` 请求体上限、符号链接防护、GPU 连续失败时 `/health` 返回 `503`；Best-of-N 多候选挑选器 |
| **2026-12-14** | 首个版本：核心引擎、三级异步流水线、`pre_pcm_peak_limit_v2` 防削波限幅与审计证据 |

---

## 性能基准

### 四款显卡：优化前 vs 优化后

![四款显卡实时倍数（xRT）优化前后对比](./docs/assets/benchmark_gpu_xrt.svg)

48 句统一基准（总音频约 192–201 秒），全部为真实硬件实测：

| 显卡 | 显存 · 后端 | 精度与并发配置 | 生成总音频 | 稳态墙钟耗时 | 实时倍数 xRT | RTF（越低越快） | 每小时产出音频 | 峰值显存 | 质量与稳定性 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **AMD Radeon RX 7600M XT** | 8 GB · ROCm | FP16, 1 worker, `B=1` → **`B=2 W=12`** | 194.58 s → 191.52 s | 344.79 s → **303.29 s** | 0.56× → **0.63×**（+12.5%） | 1.772 → **1.584** | 33.9 → **37.9 分钟/h** | **6.71 / 8 GB** | 上游 FP32 在 8 GB 卡上容易显存不足，这里稳定运行；显存不足自动降批 `B=2→1→2`，0 崩溃；与 FP32 产出的声纹相似度均值 `0.8969` |
| **AMD Radeon RX 6800 XT** | 16 GB · ROCm 6.4 | FP32, 1 worker, `B=4 W=24` | 199.40 s | **167.2 s**（上游 272.9 s） | **1.19×**（上游 0.73×） | **0.839**（上游 1.369） | **71.6 分钟/h**（上游 43.8） | **9.34 / 16 GB** | 48/48 贪心语音码 100% 一致；5 轮 240 句连续压测显存零泄漏 |
| **NVIDIA L4** | 24 GB · CUDA 12.8 | FP32 1 worker → **FP16 2 workers**（`B=4 W=24`） | 199.40 s | 188.05 s → **99.25 s** | 1.06× → **2.01×**（+89.5%） | 0.943 → **0.498** | 63.6 → **120.5 分钟/h** | 16.3 GB → **13.1 / 22.5 GB** | 单/双进程 48/48 句 WAV 逐比特一致；FP16 贪心回读通过 32/48，优于 FP32 的 28/48；跨精度声纹相似度均值 `0.9456`；0 显存不足 |
| **NVIDIA RTX PRO 6000 Blackwell** | 96 GB · CUDA 12.8 | FP32, **4 workers 并发**, `B=4 W=24` | 200.91 s | **41.27 s** | **4.87×** | **0.205** | **292.1 分钟/h**（约 4.9 小时/h） | **36.9 / 95.6 GB** | 4 个独立进程真并发，GPU 利用率 92–99%；与 L4 声纹相似度中位数 `0.9999`；停池 4.17 s 显存归零 |

> - **L4 细分**：FP16 单进程 `1 worker` 耗时 157.91 s（`1.26×` / RTF `0.792`）；升级双进程后再提速 +59.1% 到 `2.01×`。240 句双进程持续压测的稳态速度约为 L4 FP32 基线的 1.84 倍，峰值显存 14,622 / 23,034 MiB（63.48%）。
> - **Blackwell** 峰值显存为 48 句小包实测值。
> - **防削波**：所有平台的音频峰值均由 `pre_pcm_peak_limit_v2` 控制在 `0.8899 ≤ 0.89`，零削波。

### 单卡优化演进：AMD Radeon RX 6800 XT

![RX 6800 XT 单卡优化演进与 100 句真实台词对照](./docs/assets/rx6800xt_optimization_journey.svg)

**A. 48 句多场景评测集**（总音频约 199.4 秒，平均 4.15 秒/句，FP32）

| 配置 | 改动 | 稳态耗时 | xRT | RTF | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 上游 IndexTTS 2.0 | `num_beams=3` + 单槽缓存 | 272.9 s | 0.73× | 1.369 | 9.74 GB |
| successTTS `B=1` | `num_beams=1` + 64 槽 LRU 缓存 + 去掉重复计算 | 242.9 s | 0.82× | 1.218 | 7.54 GB |
| successTTS `B=2` | 单进程微批（Micro-Batching） | 194.4 s | 1.03× | 0.975 | 8.13 GB |
| **successTTS `B=4 W=24`（默认）** | 微批 + 长度分桶窗口 `W=24` | **167.2 s** | **1.19×**（+63%） | **0.839** | **9.34 GB** |

`B=4` 等价性验证：48/48 句贪心语音码 100.0% 逐位一致，GPT latent 余弦 `1.000000`，CFM Mel 余弦 `0.999959`，时长差 `0.0000 s`，0 串音；5 轮 240 句连续压测显存零泄漏。

**B. 100 句真实长短台词端到端对照**（平均约 3.65 秒/句）

| | 产出音频 | GPU 稳态耗时 | 端到端耗时（含模型加载） | xRT | RTF | 每小时产出 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化前：上游 IndexTTS 2.0 | 359.86 s | 506.71 s | 550.03 s | 0.71× | 1.408 | 42.6 分钟/h |
| **优化后：successTTS `B=4 W=24`** | **370.18 s** | **371.29 s** | **407.70 s** | **1.00×** | **1.003** | **59.8 分钟/h** |

按音频秒计算效率提升 **+40.4%（1.40 倍）**，GPU 稳态耗时缩短 **135.4 秒（−26.7%）**，ASR 回读通过率高于上游。

### 并发方式怎么选

- **24 GB 及以下显存**（RX 7600M XT / RX 6800 XT）：用单进程微批，所有句子共享同一份权重。实测 RX 6800 XT 上开两个 FP32 进程会因两份权重挤占显存和带宽而变慢，不推荐。
- **NVIDIA L4 24 GB**：FP16 下权重更小，可以开 2 个进程，实测 `2.01×`。
- **96 GB 数据中心卡**：单进程 `B=4` 基础上再开多个进程并发（实测 4 个），48 句峰值显存仅占约 39%。

多进程即启动多个独立的服务进程（各自加载一份权重），由调用方分发任务。

---

## 解决了什么问题

上游 IndexTTS 2.0 合成质量好，但用来批量给大量角色配音时会遇到几类工程问题，successTTS 逐一处理：

| 痛点 | successTTS 的做法 |
| :--- | :--- |
| 一次只能合成一句，GPU 吃不满 | **单进程微批**：`B=2~4` 句同批推理，按文本长度分桶（窗口 `W`）减少补齐浪费，精确掩码保证与单句结果一致 |
| 多角色交替合成时反复提取音色/情绪特征 | `no_grad()` + `.detach()` 的 **64 槽 LRU 特征缓存**（槽数可配置）；`emo_audio == spk_audio` 时跳过重复的 `get_emb` |
| 扩散求解每步重复拼接张量 | 把 `solve_euler` 循环里的 CFG 常量张量（`stacked_prompt_x` / `stacked_style` / `stacked_mu`）提到循环外，不再每步重新拼接，中间结果也不再常驻显存 |
| GPU 在读文件、编码 WAV 时空转 | **三级异步流水线 `AsyncDubbingPipeline`**：CPU 预取、GPU 推理、CPU 编码三段重叠执行 |
| 8 GB 显存跑不动 | FP16 全链路（`use_fp16` + `s2mel_fp16`）+ 显存不足自动降批，单句失败隔离 |
| AMD RDNA2 上开 FP16 反而变慢 | 16 GB AMD 卡保持全 FP32，靠解码与微批提速 |
| 情绪强烈的台词容易爆音、削波 | PCM16 量化前限幅到 `0.8899`，每句返回 `save_evidence` 审计字段 |
| 游戏专有名词、多音字念错 | 前端注音与术语表适配器（见[游戏本地化能力](#游戏本地化能力)） |

---

## 快速开始

### 1. 安装

```bash
git clone <your-repo-url> successTTS
cd successTTS
pip install -e ".[audio]"
```

本项目**不包含模型权重**，请从 IndexTTS 2.0 官方渠道获取 checkpoints，并准备一份上游 [index-tts](https://github.com/index-tts/index-tts) 代码目录。

### 2. 启动 HTTP 服务

```bash
# 16 GB AMD ROCm 档位（默认端口 8300），可选启用 v2 前端注音与内置词表
successtts-server \
  --profile pc_16g \
  --port 8300 \
  --model-dir /path/to/checkpoints \
  --indextts-repo /path/to/index-tts \
  --frontend-v2 \
  --glossary-path glossary_a_pinyin.yaml

# 8 GB 低显存 FP16 档位
successtts-server \
  --profile handheld_8g \
  --port 8300 \
  --model-dir /path/to/checkpoints \
  --indextts-repo /path/to/index-tts
```

常用参数：

| 参数 | 说明 |
| :--- | :--- |
| `--profile` | 硬件档位，默认 `pc_16g`（见下表） |
| `--host` / `--port` | 监听地址与端口，默认 `127.0.0.1:8300` |
| `--model-dir` / `--cfg-path` | 模型权重目录 / `config.yaml` 路径（默认 `<model-dir>/config.yaml`） |
| `--indextts-repo` | 上游 index-tts 代码目录 |
| `--device` | 覆盖 torch 设备，如 `cuda:0`、`cpu` |
| `--micro-batch-size` | 覆盖档位的微批大小，如 `1`、`2`、`4` |
| `--frontend-v2` / `--glossary-path` / `--pinyin-vocab-path` | 启用前端注音、指定术语表与 `pinyin.vocab` |
| `--data-root` | 运行时数据目录（参考音频缓存） |
| `--allowed-root` | 路径白名单，限制直接读取的 `audio_path` 和写入的 `output_path` |
| `--api-token` | Bearer 鉴权令牌（也可用环境变量 `SUCCESSTTS_API_TOKEN`）；绑定非本机地址时必填 |
| `--max-n` / `--max-text-chars` / `--max-batch-items` / `--max-upload-bytes` / `--max-pending-jobs` | 候选数、文本长度、批量条数、上传大小、排队任务数上限（超出排队上限返回 `429`） |
| `--max-consecutive-gpu-failures` | GPU 连续失败多少次后 `/health` 返回 `503`（默认 3） |

### 3. HTTP API

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /health` | 服务健康状态（GPU 推理线程异常时返回 HTTP `503` 与 `status: "unhealthy"`）、当前档位、`save_policy_id`（`pre_pcm_peak_limit_v2`）、`infer_v2_sha256` |
| `POST /v1/upload_audio` | 上传并缓存参考音频 |
| `POST /v2/synthesize` | 单条合成，直接返回 `audio/wav` 二进制 |
| `POST /v3/synthesize` | 多候选合成（`n` 个候选，`seed` 递增；未传 `emo_alpha` 时用档位默认值），返回 `candidates`（含 `wav_b64`、`duration`、`seed`、`save_policy` / `save_evidence`） |
| `POST /v4/batch` | 批量提交到 `AsyncDubbingPipeline`，逐条返回 `results: [{ok: true, ...} \| {ok: false, error: "..."}]`，单条失败不影响其余结果 |

服务默认只绑定 `127.0.0.1`。

### 4. Python API

```python
from successtts import AsyncDubbingPipeline, DubbingJob, SuccessTTSEngine, get_profile

profile = get_profile("pc_16g")
engine = SuccessTTSEngine(
    profile=profile,
    model_dir="/path/to/checkpoints",
    indextts_repo_dir="/path/to/index-tts",
)

with AsyncDubbingPipeline(engine=engine, profile=profile) as pipe:
    outputs = pipe.run_batch([
        DubbingJob(job_id="line_001", text="准备迎敌，别让他们靠近城门！", spk_audio_prompt="ref_hero.wav", emo_alpha=0.85),
        DubbingJob(job_id="line_002", text="放心，交给我来断后。", spk_audio_prompt="ref_ally.wav", emo_alpha=0.75),
    ])
    for out in outputs:
        print(out.job_id, out.duration, out.save_evidence["saved_pcm_peak_float"])
```

> **线程安全**：一个 `SuccessTTSEngine` 实例内部有可变缓存和单卡上下文，**不能被多个线程同时调用**。多线程或 HTTP 并发场景请通过 `AsyncDubbingPipeline`（内部由单个线程独占 GPU）调度。

---

## 硬件档位（`HardwareProfile`）

用 `--profile` 或 `successtts.get_profile()` 切换四套实测调好的预设。档位名是 API 参数，「适用硬件」列为实测显卡：

| 档位名 | 适用硬件 | 后端 | `use_fp16` | `s2mel_fp16` | `use_qwen_emo` | `num_beams` | `cache_size` | `recommended_workers` | `prefetch_size` | `micro_batch_size` | `max_chars` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pc_16g`** | AMD Radeon RX 6800 XT（16 GB, ROCm 6.4） | `pytorch` | `False`（FP32） | `False` | `False` | `1` | `64` | `1` | `8` | `4` | 不限（`None`） |
| **`handheld_8g`** | AMD Radeon RX 7600M XT（8 GB, ROCm） | `pytorch` | `True`（峰值约 6.5–6.7 GB） | `True` | `False` | `1` | `16` | `1` | `2` | `2`（显存不足自动降批） | 不限（`None`） |
| **`colab_l4_fp32`** | NVIDIA L4（24 GB, CUDA 12.8）/ NVIDIA RTX PRO 6000 Blackwell（96 GB, CUDA 12.8） | `pytorch` | `False`（FP32） | `False` | `False` | `1` | `64` | `1`（96 GB 卡可多进程） | `8` | `4` | 不限（`None`） |
| **`colab_l4_pytorch`** | NVIDIA L4（24 GB, CUDA 12.8），FP16 | `pytorch` | `True` | `True` | `False` | `1` | `64` | `1` | `8` | `4` | 不限（`None`） |

<details>
<summary><b>各档位选型说明</b></summary>

- **`pc_16g`**：AMD RDNA2 架构开 FP16 反而会让部分算子变慢，所以保持全 FP32，配合 `num_beams=1`、64 槽 LRU 缓存和单进程微批 `B=4`（长度分桶窗口 `W=24`）。已在 48 句全集上通过四项确定性等价检查（48/48 贪心语音码 100.0% 一致、GPT latent 余弦 `1.000000` / `max_abs_diff=4.63e-5`、CFM Mel 余弦 `0.999959`、时长差 `0.0000 s`、Whisper 逐字一致 0 串音）以及 5 轮 240 句长时间稳定性验证。
- **`handheld_8g`**：面向 8 GB 显存，全链路开 FP16（`use_fp16=True` + `s2mel_fp16=True`，峰值约 6.5–6.7 GB），配合 `SyncBatchExecutor` 显存不足自动降批（`B=2 → 1 → 2`，0 崩溃、0 丢句）。极长句仍超出显存时抛出 `SuccessTTSOOMError`，由调度方改派到大显存卡重跑。
- **`colab_l4_fp32`**：面向 NVIDIA CUDA 的纯 FP32 微批档位，与 ROCm 结果保持全精度对齐。L4 24 GB 单进程峰值 `16.3 GB`；RTX PRO 6000 Blackwell 96 GB 可开多进程并发（实测 4 进程）。
- **`colab_l4_pytorch`**：L4 上的 FP16 档位，单进程 `1.26×`，双进程 `2.01×`（见性能基准）。

</details>

### 两种运行模式

| 模式 | 怎么开 | 适合 | `save_evidence["reproducibility_level"]` |
| :--- | :--- | :--- | :--- |
| **高吞吐批量**（`B>1`） | `--micro-batch-size 2/4`、`SyncBatchExecutor`（长度分桶、显存不足降批、批间 `should_stop`）或 `AsyncDubbingPipeline(micro_batch_size=4)` | 大批量生成 | `"batch_best_effort"` |
| **精确复现**（`B=1`） | `strict_deterministic=True`，或 `B=1` 固定 `seed` | 返修、单句复现、等价排查；支持 `export_codes=True` / `injected_codes` 逐阶段核对 | `"strict_single"` |

> 贪心解码下 `B>1` 与 `B=1` 结果逐位一致；但 `do_sample=True` 随机采样时两者随机路径不同，需要按种子严格复现单句请用精确复现模式。

---

## 三级异步流水线

```text
  [调用方 submit() / run_batch()]
                 │
                 ▼
  ┌───────────────────────────────────────────────┐
  │ Stage 1: CPU 预取（ThreadPoolExecutor）        │
  │  • 字数校验 / 文本规范化 / 注音与术语替换       │
  │  • 读取参考音频并重采样到 16 kHz / 22.05 kHz    │
  └───────────────────────┬───────────────────────┘
                          │  有界队列（maxsize = prefetch_size）
                          ▼
  ┌───────────────────────────────────────────────┐
  │ Stage 2: GPU 推理（单个专用线程）              │
  │  • 独占 GPU 上下文，无锁竞争、无多线程显存抖动  │
  │  • LRU 特征复用 + emo==spk 去重 + 微批 + CFM    │
  └───────────────────────┬───────────────────────┘
                          │  有界队列（maxsize = output_queue_size）
                          ▼
  ┌───────────────────────────────────────────────┐
  │ Stage 3: CPU 编码（ThreadPoolExecutor）        │
  │  • pre_pcm_peak_limit_v2 浮点峰值限幅与审计     │
  │  • 内存直出 PCM16 WAV（BytesIO）+ 可选落盘      │
  └───────────────────────┬───────────────────────┘
                          │
                          ▼
               [Future / DubbingOutput]
```

---

## 游戏本地化能力

1. **前端注音与术语表（`successtts.frontend`）**：内置 `V2FrontendAdapter` 与两套经 `pinyin.vocab` / `bpe.model` 校验、0 个 `<unk>` 的词表——`glossary_a_pinyin.yaml`（拼音映射）和 `glossary_b_homophone.yaml`（中文谐音映射）。开启 `frontend_v2=True`（或 CLI `--frontend-v2`）后，在 Stage 1 自动完成：按词边界、区分大小写的术语替换；`A1` / `E4` 这类编号消歧；`<word|reading>` 多音字注音（含 `j/q/x + u/ü → v` 纠正，以及 CMU 音标的安全降级）；不拆开缩写的分句 `split_segments_safe`。
2. **极端情绪调参**：可按句覆盖 `repetition_penalty`、`emo_alpha`、`cfg_rate`（`inference_cfg_rate`）、`num_beams`、`diffusion_steps`、`seed`，抑制吼叫、哭泣、耳语、战斗呐喊等场景下的重复循环与破音。
3. **质检闭环**：
   - 每次合成都返回 `pre_pcm_peak_limit_v2` 限幅证据（`preclamp_peak_float`、`applied_gain`、`post_gain_peak_float`、`saved_pcm_peak_float`），可自动审计削波；
   - 同句多候选（`/v3/synthesize` 的 `n` + 递增 `seed`）与批量回归（`/v4/batch`），方便接入字错率、音色相似度、情绪表现力等离线评测；`successtts.selector` 提供 Best-of-N 候选挑选。

---

## 项目结构

```text
successTTS/
├── successtts/
│   ├── engine.py           # SuccessTTSEngine：缓存、微批推理、限幅与审计证据
│   ├── batching.py         # 长度分桶、补齐与掩码工具
│   ├── batch_executor.py   # SyncBatchExecutor：显存不足降批、单句失败隔离、批间停止
│   ├── pipeline.py         # AsyncDubbingPipeline：三级异步流水线
│   ├── profiles.py         # HardwareProfile 硬件档位
│   ├── selector.py         # Best-of-N 候选挑选
│   ├── server.py           # HTTP 服务（successtts-server）
│   └── frontend/           # V2FrontendAdapter 与内置术语表
├── bench/                  # 微批基准、确定性等价门禁、消融实验脚本
├── tests/                  # 离线单元测试
└── docs/assets/            # README 图表
```

## 离线单元测试

不需要 GPU 和模型权重即可运行全部核心单测（合规文件校验、档位参数、30 条并发批处理压测、异常传播、优雅关闭、服务端路由注册等）：

```bash
python -m unittest discover -s tests -v
```

---

## 许可证与第三方声明

- **原创工程代码**：本仓库新增的微批调度、前端注音适配器、HTTP 服务、评测脚本与测试代码采用 [MIT License](./LICENSE-MIT)。
- **上游模型与协议**：本项目基于 bilibili IndexTTS 2.0 进行工程封装，**不包含任何模型权重或游戏音频资产**。使用 IndexTTS 2.0 权重及上游代码须遵守《bilibili 模型使用许可协议》，详见 [LICENSE](./LICENSE)（英文）、[LICENSE_ZH.txt](./LICENSE_ZH.txt)（中文）、[DISCLAIMER](./DISCLAIMER) 与 [NOTICE](./NOTICE)。
- **非官方背书声明（第 4.1(a) 条）**：`successTTS` 为独立第三方社区项目，与哔哩哔哩（Bilibili Inc.）及 Bilibili Index Team 无关联，未获其官方背书或赞助。
