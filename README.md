# successTTS

> **bilibili 模型使用许可协议（衍生品合规说明，第 4.1(a) 条及第 3.4 条）**
>
> **该衍生品对原模型所作的任何改动与原模型原始权利人无关，原始权利人对该衍生品不背书、不担保、不承担责任。**
>
> 本项目基于 [bilibili IndexTTS 2.0](https://github.com/index-tts/index-tts) 构建，完整保留原始协议与免责声明文件（[LICENSE](./LICENSE)、[LICENSE_ZH.txt](./LICENSE_ZH.txt)、[DISCLAIMER](./DISCLAIMER)）。
> **下游用户提示**：使用、修改或再分发本衍生品及其产出内容时，须同样遵守《bilibili 模型使用许可协议》（包括但不限于保留原始版权与许可协议、遵守月活/年收入超 1 亿商业许可门槛、不将模型或其衍生品用于改进第三方商业 AI 模型、不用于第 4.2 条禁止的高风险场景等）。本项目不包含任何模型权重，请自行从官方合法渠道获取原模型权重。

---

## 项目定位

**successTTS** 是基于 **bilibili IndexTTS 2.0** 面向**游戏本地化配音**场景打造的高性能衍生发行版引擎与服务框架，专注解决大批量角色台词配音中的显存受限、跨角色频繁切换重复算特征、RDNA2/ROCm 精度退化、极端情绪失真以及音频爆音削波等问题。

核心工程改进：

- **显存与推理图优化**：`no_grad()` + `.detach()` 64 槽（可配置）LRU 角色/情绪特征缓存，彻底消除多角色交替推理时的缓存抖动与计算图残留；修复 `emo_audio == spk_audio` 场景下重复执行 `get_emb` 的冗余开销。
- **CFM 扩散求解器加速**：将 `solve_euler` 迭代中的 CFG 常量张量（`stacked_prompt_x` / `stacked_style` / `stacked_mu`）外提至循环外，消除每步重复拼接与中间结果列表常驻显存。
- **三级异步预取流水线（`AsyncDubbingPipeline`）**：CPU 预取前端文本与参考音频重采样、单线程独占 GPU 推理、CPU 内存直出 WAV 与可选落盘三阶段并行重叠，避免 GPU 在 I/O 与编码阶段空转。
- **内存直出 WAV 与防削波限幅证据（`pre_pcm_peak_limit_v2`）**：在 PCM16 量化前将浮点峰值限制至 `0.8899`（目标上限 `0.89`，预留负峰舍入余量），并随响应返回完整 `save_evidence` 审计字段。
- **双协议服务兼容**：完整兼容现役 `/v3/synthesize`（含 `save_evidence` / `save_policy`）及 `/v1/upload_audio`、`/v2/synthesize`、`/health`，并新增 `/v4/batch` 异步批量提交接口。

---

## 四端硬件档位（`HardwareProfile`）

通过 `--profile` 或 `successtts.get_profile()` 一键切换四套实测调优的硬件预设：

| 档位名称 | 目标硬件 | 后端 | `use_fp16` | `s2mel_fp16` | `use_qwen_emo` | `num_beams` | `cache_size` | `recommended_workers` | `prefetch_size` | `micro_batch_size` | `max_chars` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pc_16g`** | RX 6800 XT 16GB (ROCm) | `pytorch` | `False` (FP32) | `False` | `False` | `1` | `64` | `1` | `8` | `4` | 无限制 (`None`) |
| **`handheld_8g`** | RX 7600M XT 8GB (掌机显卡坞) | `pytorch` | `True` (~6.5GB 峰值) | `True` | `False` | `1` | `16` | `1` | `2` | `2`（动态退避） | 无限制 (`None`) |
| **`colab_l4_fp32`** | Colab L4 24GB / G4 96GB (CUDA) | `pytorch` | `False` (FP32) | `False` | `False` | `1` | `64` | `1`（G4 可多进程） | `8` | `4` | 无限制 (`None`) |
| **`colab_l4_pytorch`** | Colab L4 24GB (CUDA FP16 实验档) | `pytorch` | `True` | `True` | `False` | `1` | `64` | `1` | `8` | `4` | 无限制 (`None`) |

> **选型说明**
> - `pc_16g`：RDNA2 开启 FP16 反而触发算子减速，故保持全 FP32 并配合 `num_beams=1`、64 槽 LRU 缓存与单进程微批 `micro_batch_size=4`（配长度分桶窗口 `W=24`）。已在 48 句全集上通过四重确定性等价门禁（48/48 贪心离散语音码 100.0% 一致、GPT latent 余弦 `1.000000` / `max_abs_diff=4.63e-5`、CFM Mel 余弦 `0.999959`、时长差 `0.0000s`、Whisper 逐字一致 0 串音）及 5 轮 240 句长稳验证。注意：在 `do_sample=True` 随机采样模式下，`B>1` 与 `B=1` 的随机路径不同（回执中标记为 `"batch_best_effort"`）；需要单句按种子严格复现时请传 `strict_deterministic=True`（强制走 `B=1`）。
> - `handheld_8g`：针对 8GB 显存显卡坞全链路启用 FP16（`use_fp16=True` + `s2mel_fp16=True`，峰值约 `6.5–6.7 GB`），配合 `SyncBatchExecutor` 显存不足自动降批退避（`B=2 -> 1 -> 2`，0 崩溃、0 丢句）；若极端长句仍触及显存上限，引擎抛出 `SuccessTTSOOMError` 供调度平台退回 PC 节点重跑。
> - `colab_l4_fp32`：面向云端 NVIDIA CUDA（L4 24GB / RTX PRO 6000 Blackwell G4 96GB）的生产纯 FP32 微批档位，保证跨 ROCm/CUDA 全精度对齐；L4 24GB 推荐单进程 `workers=1`（峰值 `16.3 GB`，留足 `6.56 GB` 余量），G4 96GB 支持多进程真并发（实测 `workers=4` 峰值仅 `37.8 / 95.6 GB`）。

### 运行模式与并发安全说明

- **高吞吐批量模式 vs 精确重做模式**：
  - **高吞吐批量模式（`B>1`）**：通过 `--micro-batch-size 2/4`、`SyncBatchExecutor`（支持长度分桶、OOM 自动降批与 `should_stop` 批间响应）或 `AsyncDubbingPipeline(micro_batch_size=4)` 启用，面向大批量配音生成。受异构长度 batching 影响，采样路径在 `save_evidence["reproducibility_level"]` 中标记为 `"batch_best_effort"`。
  - **精确重做模式（`strict_deterministic=True` / `B=1`）**：面向审校返修、单句复现与等价排查。设置 `strict_deterministic=True`（或使用 `B=1` 固定 `seed`）时，引擎强制走单句隔离路径，并在 `save_evidence["reproducibility_level"]` 中标记为 `"strict_single"`；同时支持 `export_codes=True` / `injected_codes` 逐阶段核对。
- **线程安全约定**：`SuccessTTSEngine` 实例为**单线程持有（非线程安全）**，内部包含可变 LRU 缓存与单卡上下文，严禁在多个线程间直接并发调用同一个 `SuccessTTSEngine`。多线程或 HTTP 服务并发场景请统一经由 `AsyncDubbingPipeline`（Stage 2 独占单 GPU 线程）调度。

### 多硬件实机基准数据（真实覆盖 4 档 AMD ROCm / NVIDIA CUDA 显卡）

#### 1. 四档硬件跨平台效率与质量总览（48 句黄金评测集 / 真实台词对照）

| 硬件平台 | 后端与精度 | 基线（现役 IndexTTS 2.0） | successTTS 生产配置 | successTTS 实测吞吐 | 相对提速 | 实测峰值显存 | 跨设备质量与稳定性实测 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **PC: AMD RX 6800 XT 16GB** | ROCm 6.4 / **FP32** | 48 句基线 `633.2 句/h`<br>100 句真实台词影子对照基线 | `pc_16g`<br>`1 worker`, `B=4, W=24` | 48 句单轮 **`1,033.3 句/h`**<br>240 句长稳 **`946.1 句/h`**<br>100 句真实台词 **`1.36×`** | **`+45.2%` ~ `+63.2%`**<br>（真实台词 **`1.36×`**） | **`9.34 / 16 GB`**<br>（5 轮零泄漏） | 48/48 贪心语音码 100% 一致；100 句真实台词回读通过率反超现役 2.0；0 串音 |
| **掌机显卡坞: AMD RX 7600M XT 8GB** | ROCm / **双路 FP16** | 8GB 显存原版 FP32 易 OOM | `handheld_8g`<br>`1 worker`, `B=2, W=12` | 正式工人 **`482.7 句/h`**<br>独立贪心 **`569.8 句/h`**（较 `B=1` `+13.7%`） | 8GB 满血可用<br>（`B=2` 较 `B=1` **`+13.7%`**） | **`6.54–6.71 / 8 GB`**<br>（实测 OOM 自动退避 `2→1→2`） | `C_control 11/12` 持平 PC；贪心 26/48 语音码逐位一致；采样对 PC 声纹均值 **`0.8969`**；0 崩溃 |
| **云端: NVIDIA L4 24GB (Colab)** | CUDA 12.8 / **FP32** | 双工人 2.0 约 `550–670 句/h` | `colab_l4_fp32`<br>`1 worker`, `B=4, W=24` | 稳态 **`908–919 句/h`** | **`1.36× – 1.65×`**<br>（单进程反超旧双进程） | **`16.3 / 22.5 GB`**<br>（余量 `6.56 GB`，0 OOM） | `C_control 12/12 (100%)`；`vs_ref 0.6702`；`vs_pc 0.8794`；`RMS -15.45 dBFS`；`max_peak 0.8899` |
| **云端: NVIDIA RTX PRO 6000 Blackwell 96GB (Colab G4)** | CUDA 12.8 / **FP32** | — | `colab_l4_fp32`<br>**`4 workers` 真并发**, `B=4, W=24` | 48 句小包 **`4,187.1 句/h`**<br>（4 PID 并发，GPU `92–99%`） | **4 路真并发**<br>（较 L4 单卡 **`~4.6×`**） | 48 句小包 **`37.8 / 95.6 GB`**<br>（满窗预计约 **`65 GB`**，余量 **`~30 GB`**，0 OOM） | `ALL 31/48`（`C_control 11/12`）；`vs_ref 0.6622`；对 L4 声纹中位 **`0.9999`**；4 进程停池释放 `4.17s` |

> **口径说明**：
> - 上述所有吞吐均为剔除首次模型加载后的稳态合成吞吐（`done / busy_s * 3600`，多进程并发按 `max(worker_busy_s)` 折算，并通过 `nvidia-smi --query-compute-apps` 独立 PID 与各路时间戳重叠实锤真并发）。
> - `max_peak` 全平台统一由 `pre_pcm_peak_limit_v2` 严格控制在 `0.889862 <= 0.89`，零削波失真。

#### 2. 单卡微批演进明细（RX 6800 XT 16GB / ROCm 6.4，48 句黄金评测集，纯 FP32）

| 配置方案 | 并发模式 | 精度与解码配置 | 实测吞吐 | 峰值显存 | 结论 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| 上游 2.0 基线 | `1 worker` | `FP32 + num_beams=3 + 单槽缓存 + Qwen` | `633.2 句/h` | `9.74 GB` | 历史对照组 |
| **`pc_16g` 单进程 B=1** | `1 worker` | `FP32 + num_beams=1 + 64槽缓存 + 关Qwen` | `711.5 句/h` | `7.54 GB` | 同配置单句基线 |
| **`pc_16g` 单进程 B=2** | `1 worker` | `FP32 + Micro-Batching B=2` | `888.7 句/h`（较同配置 B=1 `+24.9%`） | `8.13 GB` | 低显存裕量折中档 |
| **`pc_16g` 单进程 B=4（默认）** | `1 worker` | `FP32 + Micro-Batching B=4` | 单轮 `1,033.3 句/h`（`+45.2%`）；5 轮 240 句持续 `946.1 句/h`（`+33.0%`，各轮 `841–1,014`） | `9.34 GB`（5 轮零泄漏） | 48 句全集确定性等价 100% 通过 + 48 句不重复样本回读 0 串音、5 轮时长逐轮一致 |
| 双进程并发对比 | `2 workers` | 两份独立 `FP32` 权重并发 | `541 句/h` | `15.18 GB` | 16GB 卡权重叠加接近满载 + 显存带宽争抢，吞吐反降（已淘汰） |

> **多进程并发选型结论**：显存 `≤24 GB` 显卡（RX 6800 XT / RX 7600M XT / L4）固定单进程内做 `Micro-Batching` 共享同一份权重，避免双权重争抢显存与带宽；`96 GB` 大显存数据中心卡（Blackwell G4）在单进程 `B=4` 基础上叠加多进程真并发（`workers=4`，峰值仅占 39.5% 显存），即可实现 `4,000+ 句/h` 的单卡产能。

---

## 三级异步预取流水线架构

```text
  [调用方 submit() / run_batch()]
                 │
                 ▼
  ┌──────────────────────────────────────────────┐
  │ Stage 1: CPU Prefetch (ThreadPoolExecutor)   │
  │  • 档位字数校验 / 文本规范化 / 注音与术语替换 │
  │  • 参考音频磁盘读取与 16kHz / 22.05kHz 重采样 │
  └──────────────────────┬───────────────────────┘
                         │  Bounded Queue (maxsize = prefetch_size)
                         ▼
  ┌──────────────────────────────────────────────┐
  │ Stage 2: GPU Consumer (Single Dedicated Thread) │
  │  • 独占 GPU 上下文，零锁竞争、无多线程显存抖动 │
  │  • 64 槽 LRU 特征复用 + emo==spk 去重 + CFM 推理 │
  └──────────────────────┬───────────────────────┘
                         │  Bounded Queue (maxsize = output_queue_size)
                         ▼
  ┌──────────────────────────────────────────────┐
  │ Stage 3: CPU Post-Encode (ThreadPoolExecutor)│
  │  • pre_pcm_peak_limit_v2 浮点峰值限幅与审计   │
  │  • 内存直出 PCM16 WAV (BytesIO) + 可选落盘    │
  └──────────────────────┬───────────────────────┘
                         │
                         ▼
               [Future / DubbingOutput]
```

---

## 游戏本地化专项能力

1. **前端注音与游戏术语表（`successtts.frontend`）**：内置 `V2FrontendAdapter` 与两套经 `pinyin.vocab` / `bpe.model` 校验 0 `<unk>` 的内置词表（`glossary_a_pinyin.yaml` 原生拼音映射、`glossary_b_homophone.yaml` 中文稳定谐音映射）。开启 `frontend_v2=True`（或 CLI `--frontend-v2`）后，在 Stage 1 CPU 预取阶段自动执行词边界+大小写敏感术语替换、`A1`/`E4` 编号消歧、`<word|reading>` 多音字注音编译（含 `jqx+u/ü -> v` 纠偏与 2.5 CMU 音标安全降级）以及不劈开缩写的 `split_segments_safe`。
2. **极端情绪参数优化**：原生暴露并可按句覆盖 `repetition_penalty`、`emo_alpha`、`cfg_rate`（`inference_cfg_rate`）、`num_beams`、`diffusion_steps` 与 `seed`，针对吼叫、哭泣、耳语、战斗呐喊等极端情绪抑制重复循环与破音。
3. **评测与质检闭环**：
   - 每次合成均返回 `pre_pcm_peak_limit_v2` 限幅证据（`preclamp_peak_float`、`applied_gain`、`post_gain_peak_float`、`saved_pcm_peak_float`），支持自动化削波审计；
   - 支持同句多候选采样（`/v3/synthesize` 的 `n` + 递增 `seed`）与批量队列回归（`/v4/batch`），便于对接 ASR 字错率、音色相似度与情绪表现力离线评测脚本。

---

## 快速开始

### 1. 安装依赖

```bash
git clone <your-repo-url> successTTS
cd successTTS
pip install -e ".[audio]"
```

### 2. 启动 HTTP 服务

```bash
# PC 16GB ROCm 档位（默认端口 8300，可选启用 v2 前端注音与内置词表）
successtts-server \
  --profile pc_16g \
  --port 8300 \
  --model-dir /path/to/checkpoints \
  --indextts-repo /path/to/index-tts \
  --frontend-v2 \
  --glossary-path glossary_a_pinyin.yaml

# 8GB 掌机显卡坞档位
successtts-server \
  --profile handheld_8g \
  --port 8300 \
  --model-dir /path/to/checkpoints \
  --indextts-repo /path/to/index-tts
```

### 3. API 接口一览

- `GET /health`：返回服务健康状态（GPU 消费线程异常宕机时返回 HTTP `503` 与 `status: "unhealthy"`）、当前硬件档位、`save_policy_id`（`pre_pcm_peak_limit_v2`）与 `infer_v2_sha256`。
- `POST /v1/upload_audio`：上传并缓存参考音频（兼容现役客户端）。
- `POST /v2/synthesize`：单条直出 `audio/wav` 二进制流。
- `POST /v3/synthesize`：兼容现役多候选协议（`emo_alpha` 未传时继承当前档位默认值），返回 `candidates`（含 `wav_b64`、`duration`、`seed`、`save_policy` / `save_evidence`）。
- `POST /v4/batch`：提交批量台词任务至 `AsyncDubbingPipeline`，逐条容错返回 `results: [{ok: true, ...} | {ok: false, error: "..."}]`（单条失败不丢弃整批已合成结果）。
- 安全默认：服务默认绑定 `--host 127.0.0.1`，并支持 `--allowed-root` 路径白名单限制直接读取 `audio_path` 与写入 `output_path`。

### 4. Python SDK 示例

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

---

## 离线单元测试

无需 GPU 或模型权重即可运行全套核心单测（涵盖合规文件校验、三端档位参数、30 条并发批处理流水线压测、异常传播、优雅关闭及服务端路由注册）：

```bash
python -m unittest discover -s tests -v
```

---

## 许可证与第三方声明

- **原创工程封装代码**：本仓库内新增的微批调度、前端注音适配器、HTTP 服务、评测脚本与测试代码采用 [MIT License](./LICENSE-MIT) 开源。
- **上游模型与协议合规**：本项目基于 Bilibili IndexTTS 2.0 进行工程封装，**不包含任何模型权重或游戏音频资产**。使用 IndexTTS 2.0 权重及上游代码须遵守《bilibili 模型使用许可协议》，详见 [LICENSE](./LICENSE)（英文）、[LICENSE_ZH.txt](./LICENSE_ZH.txt)（中文）、[DISCLAIMER](./DISCLAIMER) 与 [NOTICE](./NOTICE)。
- **非官方背书声明（Clause 4.1(a)）**：`successTTS` 为独立第三方社区工程项目，与哔哩哔哩（Bilibili Inc.）或 Bilibili Index Team 无关联，未获其官方背书或赞助。
