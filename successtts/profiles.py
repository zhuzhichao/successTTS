"""Hardware profile definitions for successTTS."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional


@dataclass(frozen=True)
class HardwareProfile:
    """Target hardware configuration preset for successTTS."""

    name: str
    description: str
    backend: str = "pytorch"
    use_fp16: bool = False
    s2mel_fp16: bool = False
    use_qwen_emo: bool = False
    num_beams: int = 1
    cache_size: int = 64
    recommended_workers: int = 1
    prefetch_size: int = 4
    micro_batch_size: int = 1
    max_chars: Optional[int] = None
    repetition_penalty: float = 10.0
    emo_alpha: float = 0.8
    cfg_rate: float = 0.7
    diffusion_steps: int = 25

    def validate_text(self, text: str) -> None:
        """Validate input text against the profile's character threshold.

        Raises:
            ValueError: If text is empty or exceeds ``self.max_chars``.
        """
        if text is None or not text.strip():
            raise ValueError("Input text must not be empty.")
        if self.max_chars is not None:
            char_count = len(text.strip())
            if char_count > self.max_chars:
                raise ValueError(
                    f"Text length ({char_count}) exceeds profile '{self.name}' "
                    f"max_chars limit ({self.max_chars}). Please split the line before synthesis."
                )

    def with_overrides(self, **kwargs) -> "HardwareProfile":
        """Return a copy of this profile with selected fields overridden."""
        return replace(self, **kwargs)


# Phase 2 / P1-0 RX 6800 XT (16GB ROCm) 实测依据（48 句黄金评测集，纯 FP32）：
# - 同配置 B=1：711.5 句/h，RTF 1.165，峰值显存 7.54 GB；
# - 单进程 Micro-Batching B=4：单轮 1,033.3 句/h (+45.2%)，5 轮 240 句持续长稳 946.1 句/h (+33.0%)，
#   峰值显存稳定 9.34 GB（零泄漏）；48 句全集确定性等价门禁 100.0% 离散语音码一致（CP1~CP4 全绿退出码 0）。
# - 双进程并发因两份 FP32 权重叠加达 15.18 GB + 带宽争抢，吞吐反跌至 541 句/h（已淘汰）。
PC_16G_PROFILE = HardwareProfile(
    name="pc_16g",
    description=(
        "RX 6800 XT 16GB ROCm (single-process FP32 micro-batch B=4: 946.1 lines/h sustained / "
        "1,033.3 lines/h single-pass @ 9.34GB; 48/48 deterministic parity verified)"
    ),
    backend="pytorch",
    use_fp16=False,
    s2mel_fp16=False,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=64,
    recommended_workers=1,
    prefetch_size=8,
    micro_batch_size=4,
    max_chars=None,
)

# 按双顾问会审共识取消 25 字硬切（max_chars=None），改由平台调度优先派发短句；
# 若长句在 8GB 显存上发生 OOM，引擎抛出专门异常 SuccessTTSOOMError 供平台退回 PC 节点重跑。
HANDHELD_8G_PROFILE = HardwareProfile(
    name="handheld_8g",
    description=(
        "RX 7600M XT 8GB eGPU dock (~6.1GB resident FP16; no hard max_chars cap, "
        "prefer short-line scheduling and fall back to PC on SuccessTTSOOMError)"
    ),
    backend="pytorch",
    use_fp16=True,
    s2mel_fp16=True,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=16,
    recommended_workers=1,
    prefetch_size=2,
    micro_batch_size=1,
    max_chars=None,
)

# Colab L4 / G4 CUDA 纯 FP32 微批档位：零精度漂移基线，供 CUDA B=4 上线与 FP16 门禁对照。
COLAB_L4_FP32_PROFILE = HardwareProfile(
    name="colab_l4_fp32",
    description=(
        "Colab L4/G4 NVIDIA CUDA (PyTorch FP32 + num_beams=1 + micro-batch B=4; "
        "zero-precision-drift baseline before FP16 parity gate)"
    ),
    backend="pytorch",
    use_fp16=False,
    s2mel_fp16=False,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=64,
    recommended_workers=1,
    prefetch_size=8,
    micro_batch_size=4,
    max_chars=None,
)

# 注：SuccessTTSEngine 当前仅执行 PyTorch 后端（FP16 + num_beams=1）；
# Colab L4 FP16 B=4 尚未通过确定性等价门禁，默认保守采用 micro_batch_size=1；
# 若需 TensorRT 导出与推理，请通过独立脚本 `backends/trt/` 运行。
COLAB_L4_PYTORCH_PROFILE = HardwareProfile(
    name="colab_l4_pytorch",
    description=(
        "Colab L4 24GB CUDA (PyTorch FP16 + num_beams=1 + conservative micro-batch B=1 "
        "until L4 FP16 parity gate is verified; TensorRT runs separately via backends/trt/)"
    ),
    backend="pytorch",
    use_fp16=True,
    s2mel_fp16=True,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=64,
    recommended_workers=1,
    prefetch_size=8,
    micro_batch_size=1,
    max_chars=None,
)

PROFILES: Dict[str, HardwareProfile] = {
    PC_16G_PROFILE.name: PC_16G_PROFILE,
    HANDHELD_8G_PROFILE.name: HANDHELD_8G_PROFILE,
    COLAB_L4_FP32_PROFILE.name: COLAB_L4_FP32_PROFILE,
    COLAB_L4_PYTORCH_PROFILE.name: COLAB_L4_PYTORCH_PROFILE,
}


def get_profile(name: str | HardwareProfile) -> HardwareProfile:
    """Resolve a profile by name or pass through an existing ``HardwareProfile``."""
    if isinstance(name, HardwareProfile):
        return name
    key = name.strip().lower()
    if key not in PROFILES:
        valid = ", ".join(sorted(PROFILES.keys()))
        raise KeyError(f"Unknown hardware profile '{name}'. Available profiles: {valid}")
    return PROFILES[key]
