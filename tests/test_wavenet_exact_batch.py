"""Regression tests for patch_cfm_wavenet_exact_batch (reflect-pad B>1 isolation)."""
from __future__ import annotations

import pathlib
import sys
import types
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from successtts.engine import patch_cfm_wavenet_exact_batch


class _ReflectConvWaveNet(nn.Module):
    """Minimal custom WaveNet mimic using reflect padding without pre-masking layer 0."""

    def __init__(self, channels: int = 8):
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv1d(channels, channels, kernel_size=5, padding=0, bias=True)
        self.call_batch_sizes = []

    def forward(self, x, x_mask, g=None):
        self.call_batch_sizes.append(int(x.shape[0]))
        x_pad = F.pad(x, (2, 2), mode="reflect")
        out = self.conv(x_pad)
        if g is not None:
            out = out + g
        return out * x_mask


class TestWaveNetExactBatchFix(unittest.TestCase):
    def test_custom_module_uses_slice_fallback_and_matches_b1_exactly(self):
        wn = _ReflectConvWaveNet(channels=8)
        cfm = types.SimpleNamespace(estimator=types.SimpleNamespace(wavenet=wn))

        torch.manual_seed(123)
        x = torch.randn(2, 8, 30)
        x[0, :, 12:] = 5.0
        x_mask = torch.zeros(2, 1, 30, dtype=torch.bool)
        x_mask[0, :, :12] = True
        x_mask[1, :, :30] = True
        g = torch.randn(2, 8, 1)

        with torch.no_grad():
            out_b1_ref = wn(x[0:1, :, :12], x_mask[0:1, :, :12], g=g[0:1])
            out_b2_unpatched = wn(x, x_mask, g=g)
            unpatched_diff = float((out_b1_ref - out_b2_unpatched[0:1, :, :12]).abs().max())
            self.assertGreater(unpatched_diff, 0.1)

            self.assertTrue(patch_cfm_wavenet_exact_batch(cfm))
            self.assertFalse(patch_cfm_wavenet_exact_batch(cfm))
            self.assertEqual(getattr(wn, "_successtts_exact_batch_mode", None), "per_item_slice")

            out_b2_patched = wn(x, x_mask, g=g)
            patched_diff = float((out_b1_ref - out_b2_patched[0:1, :, :12]).abs().max())
            self.assertLess(patched_diff, 1e-6)
            self.assertEqual(float(out_b2_patched[0, :, 12:].abs().max()), 0.0)

    def test_homogeneous_batch_takes_fast_batched_path(self):
        wn = _ReflectConvWaveNet(channels=8)
        cfm = types.SimpleNamespace(estimator=types.SimpleNamespace(wavenet=wn))
        patch_cfm_wavenet_exact_batch(cfm)

        x = torch.randn(2, 8, 20)
        x_mask = torch.ones(2, 1, 20, dtype=torch.bool)
        wn.call_batch_sizes.clear()
        with torch.no_grad():
            _ = wn(x, x_mask)
        self.assertEqual(wn.call_batch_sizes, [2])

    def _import_upstream_wn(self):
        indextts_root = pathlib.Path("/var/mnt/games2/play/_shared/dubbing/indextts/index-tts")
        if not indextts_root.exists():
            self.skipTest("upstream indextts repo not present")
        if str(indextts_root) not in sys.path:
            sys.path.insert(0, str(indextts_root))
        from indextts.s2mel.modules.wavenet import WN

        return WN

    def test_real_upstream_wn_all_lengths_including_ultrashort_l1_l2_match_b1_exactly(self):
        WN = self._import_upstream_wn()

        for gin_channels in (0, 16):
            torch.manual_seed(7 + gin_channels)
            wn = WN(
                hidden_channels=32,
                kernel_size=5,
                dilation_rate=1,
                n_layers=8,
                gin_channels=gin_channels,
                p_dropout=0.0,
            )
            wn.eval()

            # Includes ultra-short L=1, L=2 (L <= pad=2) alongside normal heterogeneous lengths
            lens = [1, 2, 3, 4, 5, 17, 50, 61]
            max_t = max(lens)
            x = torch.randn(len(lens), 32, max_t)
            x_mask = torch.zeros(len(lens), 1, max_t, dtype=torch.bool)
            for b, lb in enumerate(lens):
                x_mask[b, :, :lb] = True
                if lb < max_t:
                    x[b, :, lb:] = 17.0  # strong non-zero right padding to expose any leak
            g = torch.randn(len(lens), gin_channels, 1) if gin_channels > 0 else None

            with torch.no_grad():
                refs = [
                    wn(
                        x[b : b + 1, :, :lb],
                        x_mask[b : b + 1, :, :lb],
                        g=(None if g is None else g[b : b + 1]),
                    )
                    for b, lb in enumerate(lens)
                ]
                unpatched = wn(x, x_mask, g=g)
                self.assertGreater(float((refs[0] - unpatched[0:1, :, :1]).abs().max()), 0.1)

                cfm = types.SimpleNamespace(estimator=types.SimpleNamespace(wavenet=wn))
                self.assertTrue(patch_cfm_wavenet_exact_batch(cfm))
                self.assertEqual(getattr(wn, "_successtts_exact_batch_mode", None), "vectorized_gather")

                seen_bsz = []
                hook = wn.in_layers[0].conv.register_forward_hook(
                    lambda _m, inp, _out: seen_bsz.append(int(inp[0].shape[0]))
                )
                try:
                    patched = wn(x, x_mask, g=g)
                finally:
                    hook.remove()

                self.assertEqual(seen_bsz, [len(lens)])
                for b, lb in enumerate(lens):
                    diff_b = float((refs[b] - patched[b : b + 1, :, :lb]).abs().max())
                    self.assertLess(
                        diff_b,
                        1e-5,
                        f"gin={gin_channels} sample {b} (L={lb}) diff={diff_b}",
                    )
                    if lb < max_t:
                        self.assertEqual(float(patched[b, :, lb:].abs().max()), 0.0)

    def test_real_upstream_wn_entire_batch_max_t_le_pad(self):
        WN = self._import_upstream_wn()

        torch.manual_seed(19)
        wn = WN(hidden_channels=16, kernel_size=5, dilation_rate=1, n_layers=8, gin_channels=8, p_dropout=0.0)
        wn.eval()

        # Entire batch has max_t = 2 <= pad = 2
        lens = [1, 2]
        max_t = 2
        x = torch.randn(2, 16, max_t)
        x[0, :, 1:] = 9.0
        x_mask = torch.zeros(2, 1, max_t, dtype=torch.float32)
        x_mask[0, :, :1] = 1.0
        x_mask[1, :, :2] = 1.0
        g = torch.randn(2, 8, 1)

        with torch.no_grad():
            refs = [wn(x[b : b + 1, :, :lb], x_mask[b : b + 1, :, :lb], g=g[b : b + 1]) for b, lb in enumerate(lens)]
            cfm = types.SimpleNamespace(estimator=types.SimpleNamespace(wavenet=wn))
            self.assertTrue(patch_cfm_wavenet_exact_batch(cfm))
            self.assertEqual(getattr(wn, "_successtts_exact_batch_mode", None), "vectorized_gather")

            patched = wn(x, x_mask, g=g)
            for b, lb in enumerate(lens):
                diff_b = float((refs[b] - patched[b : b + 1, :, :lb]).abs().max())
                self.assertLess(diff_b, 1e-5, f"max_t<=pad sample {b} (L={lb}) diff={diff_b}")
            self.assertEqual(float(patched[0, :, 1:].abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
