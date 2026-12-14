"""Frontend pronunciation & game glossary modules for successTTS (IndexTTS 2.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

from .v2_pron_adapter import (
    DEFAULT_BPE_MODEL_PATH,
    DEFAULT_PINYIN_VOCAB_PATH,
    PRON_ANNOTATION_PATTERN,
    V2FrontendAdapter,
    apply_glossary_safe,
    compile_pron_annotations,
    disambiguate_code_vs_pinyin,
    is_cmu_arpabet,
    load_glossary_yaml,
    load_pinyin_vocab,
    normalize_pinyin_token,
)

FRONTEND_DIR = Path(__file__).resolve().parent
GLOSSARY_A_PINYIN_PATH = FRONTEND_DIR / "glossary_a_pinyin.yaml"
GLOSSARY_B_HOMOPHONE_PATH = FRONTEND_DIR / "glossary_b_homophone.yaml"
GLOSSARY_HYBRID_PATH = FRONTEND_DIR / "glossary_game_hybrid.yaml"

BUILTIN_GLOSSARIES: Dict[str, Path] = {
    "a": GLOSSARY_A_PINYIN_PATH,
    "pinyin": GLOSSARY_A_PINYIN_PATH,
    "glossary_a_pinyin": GLOSSARY_A_PINYIN_PATH,
    "glossary_a_pinyin.yaml": GLOSSARY_A_PINYIN_PATH,
    "b": GLOSSARY_B_HOMOPHONE_PATH,
    "homophone": GLOSSARY_B_HOMOPHONE_PATH,
    "glossary_b_homophone": GLOSSARY_B_HOMOPHONE_PATH,
    "glossary_b_homophone.yaml": GLOSSARY_B_HOMOPHONE_PATH,
    "hybrid": GLOSSARY_HYBRID_PATH,
    "glossary_game_hybrid": GLOSSARY_HYBRID_PATH,
    "glossary_game_hybrid.yaml": GLOSSARY_HYBRID_PATH,
}


def resolve_glossary_path(glossary_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve a glossary YAML path or built-in preset name.

    Defaults to ``glossary_a_pinyin.yaml`` when ``glossary_path`` is omitted or empty.
    Accepts built-in preset aliases (``glossary_a_pinyin.yaml``, ``glossary_b_homophone.yaml``,
    ``a``, ``b``, ``pinyin``, ``homophone``) as well as custom file paths.
    """
    if glossary_path is None:
        return GLOSSARY_A_PINYIN_PATH
    raw = str(glossary_path).strip()
    if not raw:
        return GLOSSARY_A_PINYIN_PATH
    preset = BUILTIN_GLOSSARIES.get(raw.lower())
    if preset is not None:
        return preset
    return Path(raw)


__all__ = [
    "FRONTEND_DIR",
    "GLOSSARY_A_PINYIN_PATH",
    "GLOSSARY_B_HOMOPHONE_PATH",
    "GLOSSARY_HYBRID_PATH",
    "BUILTIN_GLOSSARIES",
    "DEFAULT_BPE_MODEL_PATH",
    "DEFAULT_PINYIN_VOCAB_PATH",
    "PRON_ANNOTATION_PATTERN",
    "V2FrontendAdapter",
    "apply_glossary_safe",
    "compile_pron_annotations",
    "disambiguate_code_vs_pinyin",
    "is_cmu_arpabet",
    "load_glossary_yaml",
    "load_pinyin_vocab",
    "normalize_pinyin_token",
    "resolve_glossary_path",
]
