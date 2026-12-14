"""Dynamic length-bucket micro-batching and exact variable-length tensor helpers.

Designed for single-process micro-batching (B=2~4) on IndexTTS 2.0 / successTTS
without modifying upstream ``indextts`` code and without quality degradation.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, List, Optional, Sequence, Tuple, TypeVar, Union

T = TypeVar("T")


class LengthBucketBatcher(Generic[T]):
    """Group variable-length utterances into tight micro-batches.

    Constraints enforced per batch:
      - ``1 <= len(batch) <= max_batch_size``
      - ``max_len / max(1, min_len) <= max_len_ratio``
      - Optional ``compat_key_fn`` equality (e.g., matching decoding hyperparameters)
    """

    def __init__(
        self,
        max_batch_size: int = 4,
        max_len_ratio: float = 1.5,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_len_ratio < 1.0:
            raise ValueError(f"max_len_ratio must be >= 1.0, got {max_len_ratio}")
        self.max_batch_size = int(max_batch_size)
        self.max_len_ratio = float(max_len_ratio)

    def _is_ratio_ok(self, min_len: int, max_len: int) -> bool:
        denom = max(1, int(min_len))
        return float(max_len) <= float(denom) * self.max_len_ratio + 1e-9

    def batch(
        self,
        items: Sequence[T],
        length_fn: Callable[[T], int],
        compat_key_fn: Optional[Callable[[T], Any]] = None,
    ) -> List[List[T]]:
        """Partition an offline sequence of items into length-sorted micro-batches."""
        if not items:
            return []
        if self.max_batch_size == 1:
            return [[item] for item in items]

        # Stable sort by (compat_key if provided, length)
        indexed = list(enumerate(items))
        if compat_key_fn is not None:
            # Group by compat_key in first-seen order to avoid requiring keys to be comparable
            groups: List[Tuple[Any, List[Tuple[int, T, int]]]] = []
            group_index: dict[Any, int] = {}
            for idx, item in indexed:
                key = compat_key_fn(item)
                length = max(0, int(length_fn(item)))
                if key not in group_index:
                    group_index[key] = len(groups)
                    groups.append((key, []))
                groups[group_index[key]][1].append((idx, item, length))

            batches: List[List[T]] = []
            for _, members in groups:
                members.sort(key=lambda x: (x[2], x[0]))
                batches.extend(self._pack_sorted(members))
            return batches

        measured = [(idx, item, max(0, int(length_fn(item)))) for idx, item in indexed]
        measured.sort(key=lambda x: (x[2], x[0]))
        return self._pack_sorted(measured)

    def _pack_sorted(self, sorted_items: Sequence[Tuple[int, T, int]]) -> List[List[T]]:
        batches: List[List[T]] = []
        current: List[T] = []
        current_min_len = 0

        for _, item, length in sorted_items:
            if not current:
                current = [item]
                current_min_len = length
                continue

            if len(current) < self.max_batch_size and self._is_ratio_ok(current_min_len, length):
                current.append(item)
            else:
                batches.append(current)
                current = [item]
                current_min_len = length

        if current:
            batches.append(current)
        return batches

    def pop_compatible_batch(
        self,
        pending: List[T],
        length_fn: Callable[[T], int],
        compat_key_fn: Optional[Callable[[T], Any]] = None,
    ) -> List[T]:
        """Pop one compatible micro-batch from an online pending buffer in-place.

        Always includes ``pending[0]`` as the anchor to guarantee zero starvation,
        then greedily selects up to ``max_batch_size - 1`` compatible items with
        the closest length that satisfy ``max_len_ratio``.
        """
        if not pending:
            return []
        if self.max_batch_size == 1 or len(pending) == 1:
            return [pending.pop(0)]

        anchor = pending.pop(0)
        anchor_len = max(0, int(length_fn(anchor)))
        anchor_key = compat_key_fn(anchor) if compat_key_fn is not None else None

        batch: List[T] = [anchor]
        cur_min = anchor_len
        cur_max = anchor_len

        while len(batch) < self.max_batch_size and pending:
            best_idx: Optional[int] = None
            best_dist: Optional[int] = None

            for idx, candidate in enumerate(pending):
                if compat_key_fn is not None and compat_key_fn(candidate) != anchor_key:
                    continue
                cand_len = max(0, int(length_fn(candidate)))
                new_min = min(cur_min, cand_len)
                new_max = max(cur_max, cand_len)
                if not self._is_ratio_ok(new_min, new_max):
                    continue
                dist = abs(cand_len - anchor_len)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is None:
                break

            chosen = pending.pop(best_idx)
            chosen_len = max(0, int(length_fn(chosen)))
            cur_min = min(cur_min, chosen_len)
            cur_max = max(cur_max, chosen_len)
            batch.append(chosen)

        return batch


def pad_text_tokens(
    token_tensors: Sequence[Any],
    pad_token_id: int = 1,
) -> Tuple[Any, Any]:
    """Pad variable-length 1D/2D token ID tensors to ``(B, L_max)``.

    Uses ``pad_token_id`` (default ``stop_text_token = 1``) because upstream
    ``UnifiedVoice.prepare_gpt_inputs`` strips ``start_text_token`` and
    ``stop_text_token`` per row and reconstructs exact left-padding +
    ``attention_mask``.

    Returns:
        ``(padded_tokens [B, L_max], text_lengths [B])``
    """
    import torch

    if not token_tensors:
        raise ValueError("token_tensors must not be empty.")

    rows = []
    lengths = []
    for t in token_tensors:
        if t.ndim == 2:
            if t.shape[0] != 1:
                raise ValueError(f"Expected (1, L) or (L,) tensor, got shape {tuple(t.shape)}")
            row = t[0]
        elif t.ndim == 1:
            row = t
        else:
            raise ValueError(f"Expected 1D or 2D tensor, got ndim={t.ndim}")
        rows.append(row)
        lengths.append(int(row.shape[0]))

    max_len = max(lengths)
    ref = rows[0]
    padded = torch.full(
        (len(rows), max_len),
        fill_value=int(pad_token_id),
        dtype=ref.dtype,
        device=ref.device,
    )
    for idx, row in enumerate(rows):
        if row.shape[0] > 0:
            padded[idx, : row.shape[0]] = row

    text_lengths = torch.tensor(lengths, dtype=torch.long, device=ref.device)
    return padded, text_lengths


def pad_cond_embeddings(embs: Sequence[Any]) -> Tuple[Any, Any]:
    """Right-pad variable-length conditioning embeddings ``(1, T_i, D)`` to ``(B, T_max, D)``.

    Returns:
        ``(padded_embs [B, T_max, D], cond_lengths [B])`` where ``cond_lengths``
        stores the true frame lengths ``T_i`` along ``dim=1`` (required by
        ``ConformerEncoder``'s ``make_pad_mask`` when ``B > 1``).
    """
    import torch

    if not embs:
        raise ValueError("embs must not be empty.")

    rows = []
    lengths = []
    for emb in embs:
        if emb.ndim == 3:
            if emb.shape[0] != 1:
                raise ValueError(f"Expected (1, T, D) or (T, D) tensor, got shape {tuple(emb.shape)}")
            row = emb[0]
        elif emb.ndim == 2:
            row = emb
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got ndim={emb.ndim}")
        rows.append(row)
        lengths.append(int(row.shape[0]))

    max_t = max(lengths)
    feat_dim = int(rows[0].shape[1])
    ref = rows[0]
    padded = torch.zeros(
        (len(rows), max_t, feat_dim),
        dtype=ref.dtype,
        device=ref.device,
    )
    for idx, row in enumerate(rows):
        if row.shape[0] > 0:
            padded[idx, : row.shape[0], :] = row

    cond_lengths = torch.tensor(lengths, dtype=torch.long, device=ref.device)
    return padded, cond_lengths


def extract_code_lengths(
    codes: Any,
    stop_mel_token: int,
    return_hit_max: bool = False,
) -> Union[Tuple[Any, Any], Tuple[Any, Any, List[bool]]]:
    """Extract per-sample valid mel code lengths before the first ``stop_mel_token``.

    Raises:
        RuntimeError: If any sample generates 0 valid mel codes (immediate stop token).

    Returns:
        ``(trimmed_codes [B, max_code_len], code_lens [B])`` when ``return_hit_max=False``,
        or ``(trimmed_codes, code_lens, hit_max_flags)`` when ``return_hit_max=True``,
        where ``hit_max_flags[b]`` is True if ``stop_mel_token`` did not appear in row ``b``.
    """
    import torch

    if codes.ndim != 2:
        raise ValueError(f"Expected 2D codes tensor (B, T), got shape {tuple(codes.shape)}")

    code_lens_list: List[int] = []
    hit_max_flags: List[bool] = []
    max_code_len = 0
    for b in range(codes.shape[0]):
        row = codes[b]
        stop_positions = (row == stop_mel_token).nonzero(as_tuple=False)
        hit_max = stop_positions.numel() == 0
        code_len = int(row.shape[0]) if hit_max else int(stop_positions[0, 0].item())
        if code_len == 0:
            raise RuntimeError("Empty mel codes generated (code_len=0)")
        code_lens_list.append(code_len)
        hit_max_flags.append(hit_max)
        if code_len > max_code_len:
            max_code_len = code_len

    trimmed = codes[:, :max_code_len].clone()
    for b, code_len in enumerate(code_lens_list):
        if code_len < max_code_len:
            # Zero out trailing stop_mel_token (e.g. 8193) past each sample's valid length;
            # semantic_codec.quantizer.vq2emb only has 8192 entries (0..8191), so leaving
            # stop_mel_token in shorter batch rows causes an out-of-bounds GPU lookup (HSA exception).
            trimmed[b, code_len:] = 0
    code_lens = torch.tensor(code_lens_list, dtype=torch.long, device=codes.device)
    if return_hit_max:
        return trimmed, code_lens, hit_max_flags
    return trimmed, code_lens


def build_gpt_latent_attention_mask(
    cond_len: int,
    text_lengths: Any,
    max_text_len: int,
    mel_seq_len: int,
) -> Any:
    """Build exact attention mask for batched GPT secondary latent forward.

    In ``UnifiedVoice.forward``:
      - ``conds`` occupies ``[0 : cond_len]``
      - ``text_emb`` occupies ``[cond_len : cond_len + max_text_len + 2]``, where
        sample ``b`` has valid tokens ``[start_text, t_0..t_{L_b-1}, stop_text]``
        of length ``text_lengths[b] + 2`` followed by extra right-padded
        ``stop_text_token`` entries.
      - ``mel_emb`` occupies ``[cond_len + max_text_len + 2 : total_len]``.

    Masking out the extra right-padded text positions ``[cond_len + L_b + 2 : cond_len + max_text_len + 2]``
    ensures every ``mel_emb`` token attends to the exact same keys/values as ``B == 1``.
    """
    import torch

    bsz = int(text_lengths.shape[0])
    text_block_len = int(max_text_len) + 2
    total_len = int(cond_len) + text_block_len + int(mel_seq_len)
    mask = torch.ones((bsz, total_len), dtype=torch.long, device=text_lengths.device)

    for b in range(bsz):
        valid_text_end = int(cond_len) + int(text_lengths[b].item()) + 2
        text_block_end = int(cond_len) + text_block_len
        if valid_text_end < text_block_end:
            mask[b, valid_text_end:text_block_end] = 0

    return mask


def pad_cat_conditions(
    prompt_conditions: Sequence[Any],
    gen_conditions: Sequence[Any],
) -> Tuple[Any, Any, Any]:
    """Concatenate per-sample ``[prompt_cond_i, gen_cond_i]`` and right-pad to ``(B, T_max, D)``.

    Returns:
        ``(cat_condition [B, T_max, D], x_lens [B], prompt_lens [B])``
    """
    import torch

    if not prompt_conditions or len(prompt_conditions) != len(gen_conditions):
        raise ValueError("prompt_conditions and gen_conditions must be non-empty and same length.")

    merged_rows = []
    x_lens_list: List[int] = []
    prompt_lens_list: List[int] = []

    for p_cond, g_cond in zip(prompt_conditions, gen_conditions):
        p = p_cond[0] if p_cond.ndim == 3 else p_cond
        g = g_cond[0] if g_cond.ndim == 3 else g_cond
        cat = torch.cat([p, g], dim=0)
        merged_rows.append(cat)
        prompt_lens_list.append(int(p.shape[0]))
        x_lens_list.append(int(cat.shape[0]))

    max_t = max(x_lens_list)
    dim = int(merged_rows[0].shape[1])
    ref = merged_rows[0]
    padded = torch.zeros((len(merged_rows), max_t, dim), dtype=ref.dtype, device=ref.device)
    for idx, row in enumerate(merged_rows):
        padded[idx, : row.shape[0], :] = row

    x_lens = torch.tensor(x_lens_list, dtype=torch.long, device=ref.device)
    prompt_lens = torch.tensor(prompt_lens_list, dtype=torch.long, device=ref.device)
    return padded, x_lens, prompt_lens


def pad_ref_mels(ref_mels: Sequence[Any]) -> Tuple[Any, Any]:
    """Right-pad variable-length reference mels ``(1, C, T_i)`` to ``(B, C, T_max)``.

    Returns:
        ``(padded_mels [B, C, T_max], prompt_lens [B])``
    """
    import torch

    if not ref_mels:
        raise ValueError("ref_mels must not be empty.")

    rows = []
    lengths: List[int] = []
    for mel in ref_mels:
        if mel.ndim == 3:
            if mel.shape[0] != 1:
                raise ValueError(f"Expected (1, C, T) or (C, T) mel tensor, got shape {tuple(mel.shape)}")
            row = mel[0]
        elif mel.ndim == 2:
            row = mel
        else:
            raise ValueError(f"Expected 2D or 3D mel tensor, got ndim={mel.ndim}")
        rows.append(row)
        lengths.append(int(row.shape[1]))

    max_t = max(lengths)
    channels = int(rows[0].shape[0])
    ref = rows[0]
    padded = torch.zeros((len(rows), channels, max_t), dtype=ref.dtype, device=ref.device)
    for idx, row in enumerate(rows):
        padded[idx, :, : row.shape[1]] = row

    prompt_lens = torch.tensor(lengths, dtype=torch.long, device=ref.device)
    return padded, prompt_lens


def build_stacked_cfg_x_lens(x_lens: Any) -> Any:
    """Duplicate ``x_lens`` along batch dim for CFG estimator forward: ``(B,) -> (2*B,)``."""
    import torch

    return torch.cat([x_lens, x_lens], dim=0)


def cfm_solve_euler_batched(
    estimator_fn: Callable[..., Any],
    x: Any,
    x_lens: Any,
    prompt: Any,
    mu: Any,
    style: Any,
    t_span: Any,
    inference_cfg_rate: float = 0.7,
    zero_prompt_speech_token: bool = False,
    prompt_lens: Optional[Any] = None,
) -> Any:
    """Variable-length batched Euler ODE solver for IndexTTS2 CFM (DiT).

    Fixes three upstream ``BASECFM.solve_euler`` limitations for ``B > 1``:
      1. Supports per-sample ``prompt_lens`` (heterogeneous reference audio lengths).
      2. Expands ``t`` to ``(B,)`` / ``(2*B,)`` instead of hardcoded ``(2,)``.
      3. Passes ``stacked_x_lens = torch.cat([x_lens, x_lens], dim=0)`` to the DiT
         estimator under CFG while hoisting all loop-invariant CFG tensors outside
         the Euler loop.
    """
    import torch

    bsz = int(mu.size(0))
    device = mu.device

    if prompt_lens is None:
        prompt_lens_t = torch.full((bsz,), int(prompt.size(-1)), dtype=torch.long, device=device)
    else:
        prompt_lens_t = prompt_lens.to(device=device, dtype=torch.long)

    prompt_lens_py = [int(prompt_lens_t[b].item()) for b in range(bsz)]

    prompt_x = torch.zeros_like(x)
    x = x.clone()
    if zero_prompt_speech_token:
        mu = mu.clone()

    for b, pl in enumerate(prompt_lens_py):
        prompt_x[b, :, :pl] = prompt[b, :, :pl]
        x[b, :, :pl] = 0
        if zero_prompt_speech_token:
            mu[b, :, :pl] = 0

    use_cfg = float(inference_cfg_rate) > 0.0
    if use_cfg:
        stacked_prompt_x = torch.cat([prompt_x, torch.zeros_like(prompt_x)], dim=0)
        stacked_style = torch.cat([style, torch.zeros_like(style)], dim=0)
        stacked_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        stacked_x_lens = build_stacked_cfg_x_lens(x_lens)

    t = t_span[0]
    num_steps = len(t_span)
    for step in range(1, num_steps):
        dt = t_span[step] - t_span[step - 1]
        t_batch = t.unsqueeze(0).expand(bsz)

        if use_cfg:
            stacked_x = torch.cat([x, x], dim=0)
            stacked_t = torch.cat([t_batch, t_batch], dim=0)
            stacked_dphi_dt = estimator_fn(
                stacked_x,
                stacked_prompt_x,
                stacked_x_lens,
                stacked_t,
                stacked_style,
                stacked_mu,
            )
            dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
            dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
        else:
            dphi_dt = estimator_fn(x, prompt_x, x_lens, t_batch, style, mu)

        x = x + dt * dphi_dt
        t = t + dt
        for b, pl in enumerate(prompt_lens_py):
            x[b, :, :pl] = 0

    return x
