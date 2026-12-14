"""successTTS: High-performance IndexTTS 2.0 derivative dubbing engine for game localization."""

from .engine import (
    DEFAULT_SAMPLING_RATE,
    SAVE_POLICY_ID,
    SAVE_POLICY_MAX_FLOAT_PEAK,
    SAVE_POLICY_TARGET_PEAK,
    LRUTensorCache,
    SuccessTTSEngine,
    SynthesisParams,
    SynthesisResult,
    apply_pre_pcm_peak_limit_v2,
    encode_pcm16_wav_bytes,
    patch_cfm_solve_euler,
)
from .frontend import (
    GLOSSARY_A_PINYIN_PATH,
    GLOSSARY_B_HOMOPHONE_PATH,
    V2FrontendAdapter,
    apply_glossary_safe,
    compile_pron_annotations,
    disambiguate_code_vs_pinyin,
    resolve_glossary_path,
)
from .pipeline import AsyncDubbingPipeline, DubbingJob, DubbingOutput
from .profiles import (
    COLAB_L4_TRT_PROFILE,
    HANDHELD_8G_PROFILE,
    PC_16G_PROFILE,
    PROFILES,
    HardwareProfile,
    get_profile,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_SAMPLING_RATE",
    "SAVE_POLICY_ID",
    "SAVE_POLICY_MAX_FLOAT_PEAK",
    "SAVE_POLICY_TARGET_PEAK",
    "HardwareProfile",
    "PC_16G_PROFILE",
    "HANDHELD_8G_PROFILE",
    "COLAB_L4_TRT_PROFILE",
    "PROFILES",
    "get_profile",
    "LRUTensorCache",
    "SuccessTTSEngine",
    "SynthesisParams",
    "SynthesisResult",
    "apply_pre_pcm_peak_limit_v2",
    "encode_pcm16_wav_bytes",
    "patch_cfm_solve_euler",
    "AsyncDubbingPipeline",
    "DubbingJob",
    "DubbingOutput",
    "GLOSSARY_A_PINYIN_PATH",
    "GLOSSARY_B_HOMOPHONE_PATH",
    "V2FrontendAdapter",
    "apply_glossary_safe",
    "compile_pron_annotations",
    "disambiguate_code_vs_pinyin",
    "resolve_glossary_path",
]
