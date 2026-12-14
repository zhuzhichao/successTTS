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
    max_batch_size: int = 1
    micro_batch_size: int = 1
    lowvram_offload: bool = False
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


# Phase 2 RX 6800 XT (16GB ROCm) 实测依据（48 句黄金评测集，纯 FP32）：
# - 单进程 B=1（FP32 + num_beams=1 + 64 槽缓存 + 关 Qwen）：715.3 句/h，RTF 1.185，峰值显存 7.54 GB；
# - 单进程真 Micro-Batching B=2：930.9 句/h，RTF 0.903，峰值显存 8.13 GB；
# - 单进程真 Micro-Batching B=4：1,119.0 句/h，RTF 0.780，峰值显存 9.34 GB（比现役单句 9.74 GB 还省显存！）；
# - 双进程并发因两份 FP32 权重叠加达 15.18 GB + 带宽争抢，吞吐反跌至 541 句/h（已淘汰）。
PC_16G_PROFILE = HardwareProfile(
    name="pc_16g",
    description="RX 6800 XT 16GB ROCm (single-process FP32 micro-batch B=4: 1,119 lines/h @ 9.34GB VRAM)",
    backend="pytorch",
    use_fp16=False,
    s2mel_fp16=False,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=64,
    recommended_workers=1,
    prefetch_size=8,
    max_batch_size=4,
    micro_batch_size=4,
    lowvram_offload=False,
    max_chars=None,
)

HANDHELD_8G_PROFILE = HardwareProfile(
    name="handheld_8g",
    description="RX 7600M XT 8GB eGPU dock (~6.1GB resident FP16, 25-char line cap)",
    backend="pytorch",
    use_fp16=True,
    s2mel_fp16=True,
    use_qwen_emo=False,
    num_beams=1,
    cache_size=16,
    recommended_workers=1,
    prefetch_size=2,
    max_batch_size=1,
    micro_batch_size=1,
    lowvram_offload=False,
    max_chars=25,
)

COLAB_L4_TRT_PROFILE = HardwareProfile(
    name="colab_l4_trt",
    description="Colab L4 24GB CUDA with TensorRT backend and batched inference",
    backend="trt",
    use_fp16=True,
    s2mel_fp16=True,
    use_qwen_emo=False,
    num_beams=3,
    cache_size=64,
    recommended_workers=2,
    prefetch_size=6,
    max_batch_size=4,
    micro_batch_size=4,
    lowvram_offload=False,
    max_chars=None,
)

PROFILES: Dict[str, HardwareProfile] = {
    PC_16G_PROFILE.name: PC_16G_PROFILE,
    HANDHELD_8G_PROFILE.name: HANDHELD_8G_PROFILE,
    COLAB_L4_TRT_PROFILE.name: COLAB_L4_TRT_PROFILE,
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
