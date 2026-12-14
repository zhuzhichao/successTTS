"""Offline unit tests for micro-batching (CPU-only, zero GPU/weights required)."""

from __future__ import annotations

import io
import threading
import time
import unittest
import wave
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from successtts import (
    DEFAULT_SAMPLING_RATE,
    SAVE_POLICY_ID,
    AsyncDubbingPipeline,
    DubbingJob,
    LengthBucketBatcher,
    SuccessTTSEngine,
    SynthesisParams,
    build_gpt_latent_attention_mask,
    build_stacked_cfg_x_lens,
    cfm_solve_euler_batched,
    extract_code_lengths,
    get_profile,
    pad_cat_conditions,
    pad_cond_embeddings,
    pad_ref_mels,
    pad_text_tokens,
)
from successtts import server as server_mod


class TestLengthBucketBatcher(unittest.TestCase):
    def test_bucket_respects_max_batch_size_and_ratio(self) -> None:
        # Lengths span 5 to 60; ratio 1.5 must prevent short (5) from batching with long (20, 60)
        items = [("a", 5), ("b", 60), ("c", 6), ("d", 7), ("e", 20), ("f", 24), ("g", 28), ("h", 7)]
        batcher: LengthBucketBatcher[Tuple[str, int]] = LengthBucketBatcher(
            max_batch_size=3, max_len_ratio=1.5
        )
        batches = batcher.batch(items, length_fn=lambda x: x[1])

        flattened = [item for b in batches for item in b]
        self.assertEqual(len(flattened), len(items))
        self.assertEqual(set(flattened), set(items))

        for b in batches:
            self.assertGreaterEqual(len(b), 1)
            self.assertLessEqual(len(b), 3)
            lens = [x[1] for x in b]
            self.assertLessEqual(max(lens), min(lens) * 1.5 + 1e-9)

        # Specifically, the 60-token item must be isolated in its own batch
        long_batches = [b for b in batches if ("b", 60) in b]
        self.assertEqual(len(long_batches), 1)
        self.assertEqual(long_batches[0], [("b", 60)])

    def test_bucket_respects_compat_key(self) -> None:
        items = [("a", 10, "k1"), ("b", 11, "k2"), ("c", 12, "k1"), ("d", 12, "k2")]
        batcher: LengthBucketBatcher[Tuple[str, int, str]] = LengthBucketBatcher(
            max_batch_size=4, max_len_ratio=1.5
        )
        batches = batcher.batch(items, length_fn=lambda x: x[1], compat_key_fn=lambda x: x[2])
        self.assertEqual(len(batches), 2)
        for b in batches:
            self.assertEqual(len({x[2] for x in b}), 1)

    def test_online_pop_compatible_batch_no_starvation(self) -> None:
        pending = [("anchor_short", 10), ("too_long", 50), ("match1", 12), ("match2", 14), ("too_long2", 55)]
        batcher: LengthBucketBatcher[Tuple[str, int]] = LengthBucketBatcher(
            max_batch_size=4, max_len_ratio=1.5
        )
        first = batcher.pop_compatible_batch(pending, length_fn=lambda x: x[1])
        self.assertEqual([x[0] for x in first], ["anchor_short", "match1", "match2"])
        # Remaining long items are still preserved and batch together next
        second = batcher.pop_compatible_batch(pending, length_fn=lambda x: x[1])
        self.assertEqual([x[0] for x in second], ["too_long", "too_long2"])
        self.assertEqual(pending, [])


class TestTensorPaddingAndCFMHelpers(unittest.TestCase):
    def test_pad_text_tokens_and_cond_embeddings(self) -> None:
        t1 = torch.tensor([10, 11, 12], dtype=torch.int32)
        t2 = torch.tensor([[20, 21, 22, 23, 24]], dtype=torch.int32)
        padded, lengths = pad_text_tokens([t1, t2], pad_token_id=1)
        self.assertEqual(tuple(padded.shape), (2, 5))
        self.assertEqual(lengths.tolist(), [3, 5])
        self.assertEqual(padded[0].tolist(), [10, 11, 12, 1, 1])
        self.assertEqual(padded[1].tolist(), [20, 21, 22, 23, 24])

        e1 = torch.ones((1, 4, 8))
        e2 = torch.full((1, 7, 8), 2.0)
        e_pad, e_lens = pad_cond_embeddings([e1, e2])
        self.assertEqual(tuple(e_pad.shape), (2, 7, 8))
        self.assertEqual(e_lens.tolist(), [4, 7])
        self.assertTrue(torch.all(e_pad[0, :4] == 1.0))
        self.assertTrue(torch.all(e_pad[0, 4:] == 0.0))

    def test_extract_code_lengths_and_gpt_latent_mask(self) -> None:
        stop_tok = 8193
        codes = torch.tensor(
            [
                [10, 20, stop_tok, stop_tok, stop_tok],
                [30, 40, 50, 60, stop_tok],
                [70, 80, 90, 100, 110],
            ],
            dtype=torch.long,
        )
        trimmed, code_lens = extract_code_lengths(codes, stop_mel_token=stop_tok)
        self.assertEqual(tuple(trimmed.shape), (3, 5))
        self.assertEqual(code_lens.tolist(), [2, 4, 5])

        # cond_len=34, text_lengths=[3, 5], max_text_len=5, mel_seq_len=6
        # text_block_len = 7 (positions 34..40). For sample 0 (len=3), valid text is 34..38,
        # extra right-padded stop tokens are 39..40 -> must be masked to 0!
        mask = build_gpt_latent_attention_mask(
            cond_len=34,
            text_lengths=torch.tensor([3, 5], dtype=torch.long),
            max_text_len=5,
            mel_seq_len=6,
        )
        self.assertEqual(tuple(mask.shape), (2, 34 + 7 + 6))
        self.assertTrue(torch.all(mask[0, :39] == 1))
        self.assertTrue(torch.all(mask[0, 39:41] == 0))
        self.assertTrue(torch.all(mask[0, 41:] == 1))
        self.assertTrue(torch.all(mask[1] == 1))

    def test_pad_cat_conditions_ref_mels_and_stacked_x_lens(self) -> None:
        p1, g1 = torch.ones((1, 3, 16)), torch.full((1, 5, 16), 2.0)
        p2, g2 = torch.ones((1, 6, 16)), torch.full((1, 4, 16), 3.0)
        cat, x_lens, prompt_lens = pad_cat_conditions([p1, p2], [g1, g2])
        self.assertEqual(tuple(cat.shape), (2, 10, 16))
        self.assertEqual(x_lens.tolist(), [8, 10])
        self.assertEqual(prompt_lens.tolist(), [3, 6])
        self.assertTrue(torch.all(cat[0, 8:] == 0.0))

        m1 = torch.ones((1, 80, 3))
        m2 = torch.full((1, 80, 6), 2.0)
        m_pad, m_lens = pad_ref_mels([m1, m2])
        self.assertEqual(tuple(m_pad.shape), (2, 80, 6))
        self.assertEqual(m_lens.tolist(), [3, 6])

        stacked = build_stacked_cfg_x_lens(x_lens)
        self.assertEqual(stacked.tolist(), [8, 10, 8, 10])

    def test_cfm_solve_euler_batched_heterogeneous_prompts_and_b1_equivalence(self) -> None:
        torch.manual_seed(123)
        bsz = 3
        channels = 8
        dim = 12
        prompt_lens_list = [3, 5, 2]
        gen_lens_list = [5, 7, 5]
        x_lens_list = [p + g for p, g in zip(prompt_lens_list, gen_lens_list)]
        t_max = max(x_lens_list)

        recorded_calls: List[Dict[str, Any]] = []

        def linear_estimator(x, prompt_x, x_lens, t, style, cond):
            # Pure per-sample linear velocity field (masked by x_lens) to test exact B=1 vs B=3 parity
            recorded_calls.append(
                {
                    "x_shape": tuple(x.shape),
                    "x_lens_shape": tuple(x_lens.shape),
                    "t_shape": tuple(t.shape),
                    "prompt_id": id(prompt_x),
                }
            )
            b_eff, _, t_len = x.shape
            pos = torch.arange(t_len, device=x.device).unsqueeze(0)
            valid = (pos < x_lens.unsqueeze(1)).unsqueeze(1).float()
            cond_proj = cond[:, :, :channels].transpose(1, 2)
            style_bias = style[:, :channels].unsqueeze(-1)
            t_scale = (1.0 + t).view(b_eff, 1, 1)
            return (0.15 * x + 0.25 * prompt_x + 0.1 * cond_proj + 0.05 * style_bias) * t_scale * valid

        z_full = torch.randn(bsz, channels, t_max)
        prompt_full = torch.randn(bsz, channels, max(prompt_lens_list))
        mu_full = torch.randn(bsz, t_max, dim)
        style_full = torch.randn(bsz, 16)
        x_lens = torch.tensor(x_lens_list, dtype=torch.long)
        prompt_lens = torch.tensor(prompt_lens_list, dtype=torch.long)
        t_span = torch.linspace(0, 1, 6)

        out_batched = cfm_solve_euler_batched(
            estimator_fn=linear_estimator,
            x=z_full,
            x_lens=x_lens,
            prompt=prompt_full,
            mu=mu_full,
            style=style_full,
            t_span=t_span,
            inference_cfg_rate=0.7,
            prompt_lens=prompt_lens,
        )

        # Verify stacked shapes & hoisted prompt_x allocation
        self.assertEqual(len(recorded_calls), 5)
        for call in recorded_calls:
            self.assertEqual(call["x_shape"], (2 * bsz, channels, t_max))
            self.assertEqual(call["x_lens_shape"], (2 * bsz,))
            self.assertEqual(call["t_shape"], (2 * bsz,))
        self.assertEqual(len({c["prompt_id"] for c in recorded_calls}), 1)

        # Verify exact numerical equivalence with B=1 per-sample runs
        for b in range(bsz):
            pl = prompt_lens_list[b]
            xl = x_lens_list[b]
            self.assertTrue(torch.all(out_batched[b, :, :pl] == 0.0))

            out_single = cfm_solve_euler_batched(
                estimator_fn=linear_estimator,
                x=z_full[b : b + 1, :, :xl],
                x_lens=torch.tensor([xl], dtype=torch.long),
                prompt=prompt_full[b : b + 1, :, :pl],
                mu=mu_full[b : b + 1, :xl, :],
                style=style_full[b : b + 1],
                t_span=t_span,
                inference_cfg_rate=0.7,
                prompt_lens=torch.tensor([pl], dtype=torch.long),
            )
            torch.testing.assert_close(
                out_batched[b, :, pl:xl],
                out_single[0, :, pl:xl],
                atol=1e-5,
                rtol=1e-5,
            )


class TestEngineSynthesizeBatchMock(unittest.TestCase):
    def _build_mock_engine(self) -> Tuple[SuccessTTSEngine, Dict[str, List[int]]]:
        call_log: Dict[str, List[int]] = {
            "merge_emovec": [],
            "inference_speech": [],
            "gpt_inner": [],
            "length_regulator": [],
            "cfm_estimator": [],
            "bigvgan": [],
        }

        class MockTokenizer:
            def tokenize(self, text: str) -> List[str]:
                return list(text.strip())

            def split_segments(self, tokens: List[str], max_len: int) -> List[List[str]]:
                return [tokens[i : i + max_len] for i in range(0, len(tokens), max_len)]

            def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
                return [10 + (ord(ch) % 50) for ch in tokens]

        class MockInnerGPT(nn.Module):
            def forward(self, inputs_embeds, attention_mask=None, return_dict=True):
                call_log["gpt_inner"].append(int(inputs_embeds.shape[0]))
                assert attention_mask is not None, "Batched variable-length GPT forward must pass attention_mask"
                assert tuple(attention_mask.shape) == tuple(inputs_embeds.shape[:2])

                @dataclass
                class Out:
                    last_hidden_state: torch.Tensor

                return Out(last_hidden_state=inputs_embeds * 0.5)

        class MockPosEmb(nn.Module):
            def forward(self, x):
                return torch.zeros((x.shape[0], x.shape[1], 16), device=x.device)

        class MockGPT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.start_text_token = 0
                self.stop_text_token = 1
                self.start_mel_token = 8192
                self.stop_mel_token = 8193
                self.spk_cond_mode = "conformer"
                self.gpt = MockInnerGPT()
                self.text_embedding = nn.Embedding(256, 16)
                self.text_pos_embedding = MockPosEmb()
                self.mel_embedding = nn.Embedding(8194, 16)
                self.mel_pos_embedding = MockPosEmb()
                self.speed_emb = nn.Embedding(2, 16)
                self.final_norm = nn.LayerNorm(16)

            def set_text_padding(self, x, lens):
                for b in range(len(lens)):
                    if int(lens[b]) < x.shape[-1]:
                        x[b, int(lens[b]) :] = self.stop_text_token
                return x

            def set_mel_padding(self, x, lens):
                for b in range(len(lens)):
                    if int(lens[b]) < x.shape[-1]:
                        x[b, int(lens[b]) :] = self.stop_mel_token
                return x

            def build_aligned_inputs_and_targets(self, x, start_t, stop_t):
                inp = torch.nn.functional.pad(x, (1, 0), value=start_t)
                tar = torch.nn.functional.pad(x, (0, 1), value=stop_t)
                return inp, tar

            def merge_emovec(self, spk_cond, emo_cond, cond_lengths, emo_cond_lengths, alpha=1.0):
                bsz = int(spk_cond.shape[0])
                call_log["merge_emovec"].append(bsz)
                base = torch.ones((bsz, 16), device=spk_cond.device)
                emo = torch.full((bsz, 16), 2.0, device=spk_cond.device)
                return base + alpha * (emo - base)

            def inference_speech(self, spk_cond, text_tokens, emo_cond, cond_lengths, emo_cond_lengths, emo_vec, **kw):
                bsz = int(text_tokens.shape[0])
                call_log["inference_speech"].append(bsz)
                # Generate deterministic variable-length mel codes per sample
                codes = torch.full((bsz, 10), self.stop_mel_token, dtype=torch.long, device=text_tokens.device)
                for b in range(bsz):
                    valid_len = max(3, min(8, int((text_tokens[b] != self.stop_text_token).sum().item())))
                    codes[b, :valid_len] = torch.arange(1, valid_len + 1, dtype=torch.long)
                spk_latent = torch.ones((bsz, 4, 16), device=text_tokens.device)
                return codes, spk_latent

            def forward(self, spk_latent, text_inputs, text_lengths, mel_codes, mel_lengths, emo_cond, **kw):
                return torch.ones((mel_codes.shape[0], mel_codes.shape[1], 16), device=mel_codes.device)

        class MockLengthRegulator:
            def __call__(self, x, ylens=None, n_quantizers=3, f0=None):
                call_log["length_regulator"].append(int(x.shape[0]))
                t_out = int(ylens.max().item())
                return (torch.ones((x.shape[0], t_out, 16), device=x.device),)

        class MockCFM:
            in_channels = 8
            zero_prompt_speech_token = False

            def estimator(self, x, prompt_x, x_lens, t, style, cond):
                call_log["cfm_estimator"].append(int(x.shape[0]))
                assert x_lens.shape[0] == x.shape[0]
                assert t.shape[0] == x.shape[0]
                return torch.zeros_like(x)

        class MockQuantizer:
            def vq2emb(self, codes_3d):
                # Mirror real ResidualVQ.vq2emb layout: [num_quantizers=1, B, T]
                # Values strictly depend on each row's input codes to catch Batch[0] broadcast crosstalk.
                num_q, bsz, t_len = codes_3d.shape
                assert num_q == 1, f"Expected [1, B, T], got {tuple(codes_3d.shape)}"
                return codes_3d[0].unsqueeze(1).float().expand(bsz, 16, t_len).clone()

        class MockSemanticCodec:
            quantizer = MockQuantizer()

        class MockS2Mel:
            models = {
                "gpt_layer": nn.Linear(16, 16),
                "length_regulator": MockLengthRegulator(),
                "cfm": MockCFM(),
            }

        class MockModel:
            device = "cpu"
            dtype = None
            stop_mel_token = 8193
            tokenizer = MockTokenizer()
            gpt = MockGPT()
            s2mel = MockS2Mel()
            semantic_codec = MockSemanticCodec()

            def bigvgan(self, mel):
                call_log["bigvgan"].append(int(mel.shape[0]))
                # Output 256 samples per mel frame
                return torch.full((mel.shape[0], 1, mel.shape[-1] * 256), 0.25, dtype=torch.float32)

        engine = SuccessTTSEngine(profile="pc_16g", lazy_load=True)
        engine.model = MockModel()
        # Pre-populate speaker cache with 3 speakers having DIFFERENT cond & prompt lengths
        for spk_idx, (t_cond, t_prompt) in enumerate([(10, 4), (14, 6), (8, 3)]):
            key = f"/tmp/mock_spk_{spk_idx}.wav"
            engine.spk_cache.put(
                key,
                (
                    torch.ones((1, t_cond, 16)),
                    torch.ones((1, 16)),
                    torch.ones((1, t_prompt, 16)),
                    torch.ones((1, 8, t_prompt)),
                ),
            )
        return engine, call_log

    def test_synthesize_batch_b3_variable_lengths_and_b1_fastpath(self) -> None:
        engine, call_log = self._build_mock_engine()

        # B=3 with variable text lengths, different speakers (different cond & prompt_lens), different emo_alpha
        batch_params = [
            SynthesisParams(text="你好呀", spk_audio_prompt="/tmp/mock_spk_0.wav", emo_alpha=0.8, seed=1, diffusion_steps=3),
            SynthesisParams(text="今天天气真不错啊", spk_audio_prompt="/tmp/mock_spk_1.wav", emo_alpha=0.5, seed=2, diffusion_steps=3),
            SynthesisParams(text="出发吧兄弟", spk_audio_prompt="/tmp/mock_spk_2.wav", emo_alpha=1.0, seed=3, diffusion_steps=3),
        ]
        results = engine.synthesize_batch(batch_params, max_batch_size=4)
        self.assertEqual(len(results), 3)

        # Verify true batching occurred in GPT + CFM, while length_regulator & BigVGAN ran strictly per-sample (B=1)
        self.assertEqual(call_log["merge_emovec"], [3])
        self.assertEqual(call_log["inference_speech"], [3])
        self.assertEqual(call_log["gpt_inner"], [3])
        self.assertEqual(call_log["length_regulator"], [1, 1, 1])
        # Under CFG, CFM estimator sees 2 * B = 6 for each of the 3 Euler steps
        self.assertEqual(call_log["cfm_estimator"], [6, 6, 6])
        self.assertEqual(call_log["bigvgan"], [1, 1, 1])

        for res, params in zip(results, batch_params):
            self.assertEqual(res.seed, params.seed)
            self.assertEqual(res.save_evidence["policy_id"], SAVE_POLICY_ID)
            self.assertLessEqual(res.save_evidence["saved_pcm_peak_float"], 0.89)
            self.assertGreater(res.duration, 0.0)
            with wave.open(io.BytesIO(res.wav_bytes), "rb") as wf:
                self.assertEqual(wf.getframerate(), DEFAULT_SAMPLING_RATE)
                self.assertGreater(wf.getnframes(), 0)

    def test_no_cross_sample_crosstalk_in_batched_vq2emb(self) -> None:
        """Regression test: B=3 distinct code sequences must never suffer Batch[0] broadcast pollution."""
        engine, _ = self._build_mock_engine()

        # Zero out gpt_layer so s_infer == vq2emb(safe_codes.unsqueeze(0)).transpose(1, 2)
        with torch.no_grad():
            engine.model.s2mel.models["gpt_layer"].weight.zero_()
            engine.model.s2mel.models["gpt_layer"].bias.zero_()

        captured_lr_inputs: List[torch.Tensor] = []
        captured_bigvgan_inputs: List[torch.Tensor] = []

        class PassThroughLengthRegulator:
            def __call__(self, x, ylens=None, n_quantizers=3, f0=None):
                captured_lr_inputs.append(x.detach().clone())
                t_out = int(ylens.max().item())
                # Preserve the mean code value per sample so CFM/BigVGAN remain strictly code-sensitive
                val = x.mean(dim=1, keepdim=True)  # (1, 1, 16)
                return (val.expand(x.shape[0], t_out, x.shape[2]).clone(),)

        class CodeSensitiveCFM:
            in_channels = 8
            zero_prompt_speech_token = False

            def estimator(self, x, prompt_x, x_lens, t, style, cond):
                # Velocity directly reflects cond[:, :, :8] (zero-CFG still carries cond in first half)
                return cond[:, :, :8].transpose(1, 2)

        def capture_bigvgan(mel: torch.Tensor) -> torch.Tensor:
            captured_bigvgan_inputs.append(mel.detach().clone())
            mean_val = float(mel.mean().item())
            return torch.full((mel.shape[0], 1, mel.shape[-1] * 16), mean_val * 1e-4, dtype=torch.float32)

        engine.model.s2mel.models["length_regulator"] = PassThroughLengthRegulator()
        engine.model.s2mel.models["cfm"] = CodeSensitiveCFM()
        engine.model.bigvgan = capture_bigvgan

        distinct_codes = [
            [11, 12, 13, 14],
            [101, 102, 103, 104, 105],
            [501, 502, 503],
        ]
        batch_params = [
            SynthesisParams(
                text="第一句",
                spk_audio_prompt="/tmp/mock_spk_0.wav",
                seed=10,
                diffusion_steps=2,
                injected_codes=[distinct_codes[0]],
                export_codes=True,
            ),
            SynthesisParams(
                text="第二句长一点",
                spk_audio_prompt="/tmp/mock_spk_1.wav",
                seed=20,
                diffusion_steps=2,
                injected_codes=[distinct_codes[1]],
                export_codes=True,
            ),
            SynthesisParams(
                text="第三句",
                spk_audio_prompt="/tmp/mock_spk_2.wav",
                seed=30,
                diffusion_steps=2,
                injected_codes=[distinct_codes[2]],
                export_codes=True,
            ),
        ]

        # Run B=3 batched
        batched_results = engine.synthesize_batch(batch_params, max_batch_size=4)
        self.assertEqual(len(batched_results), 3)
        self.assertEqual(len(captured_lr_inputs), 3)
        self.assertEqual(len(captured_bigvgan_inputs), 3)
        batched_lr = list(captured_lr_inputs)
        batched_mels = list(captured_bigvgan_inputs)

        # Verify each row's length_regulator input matches ONLY its own discrete codes (never row 0's)
        for b, expected_codes in enumerate(distinct_codes):
            expected_tensor = torch.tensor(expected_codes, dtype=torch.float32).view(1, -1, 1).expand(1, -1, 16)
            torch.testing.assert_close(batched_lr[b], expected_tensor, atol=0.0, rtol=0.0)
            if b > 0:
                self.assertNotAlmostEqual(
                    float(batched_lr[b].mean().item()),
                    float(batched_lr[0].mean().item()),
                    places=2,
                )

        # Verify B=3 BigVGAN inputs match B=1 single-utterance execution bit-for-bit
        for b, params in enumerate(batch_params):
            captured_lr_inputs.clear()
            captured_bigvgan_inputs.clear()
            engine.synthesize(params)
            torch.testing.assert_close(batched_lr[b], captured_lr_inputs[0], atol=0.0, rtol=0.0)
            torch.testing.assert_close(batched_mels[b], captured_bigvgan_inputs[0], atol=1e-5, rtol=1e-5)


class TestAsyncPipelineMicroBatching(unittest.TestCase):
    def test_20_jobs_microbatch_merging_order_and_fault_isolation(self) -> None:
        observed_batch_sizes: List[int] = []
        lock = threading.Lock()

        def mock_prefetch(job: DubbingJob) -> Dict[str, Any]:
            # Tiny jitter so Stage 1 fills _gpu_queue quickly for Stage 2 batching
            return {"text": job.text, "text_tokens": list(job.text)}

        def make_wav(job: DubbingJob) -> np.ndarray:
            n = 1102 + (job.seed % 5) * 100
            return np.full(n, 0.2, dtype=np.float32)

        def mock_single_backend(job: DubbingJob, _prep: Dict[str, Any]) -> np.ndarray:
            if job.job_id == "job_007":
                raise ValueError("poisoned single item")
            time.sleep(0.005)
            return make_wav(job)

        def mock_batch_backend(items: Sequence[Tuple[DubbingJob, Dict[str, Any]]]) -> List[np.ndarray]:
            with lock:
                observed_batch_sizes.append(len(items))
            # If poisoned item is in the batch, simulate batch failure -> pipeline must isolate it!
            if any(job.job_id == "job_007" for job, _ in items):
                raise RuntimeError("batch encountered poisoned item")
            time.sleep(0.012)
            return [make_wav(job) for job, _ in items]

        # All 20 jobs have similar lengths (10-13 chars) so max_len_ratio=1.5 allows full B=4 batching
        jobs = [
            DubbingJob(
                job_id=f"job_{i:03d}",
                text="测试台词内容长度" + ("啊" * (i % 4)),
                spk_audio_prompt="ref.wav",
                seed=i,
            )
            for i in range(20)
        ]

        with AsyncDubbingPipeline(
            profile="pc_16g",
            micro_batch_size=4,
            prefetch_size=16,
            prefetch_workers=4,
            encode_workers=2,
            prefetch_fn=mock_prefetch,
            backend_fn=mock_single_backend,
            backend_batch_fn=mock_batch_backend,
        ) as pipe:
            futures = [pipe.submit(job) for job in jobs]
            outputs_by_idx: Dict[int, Any] = {}
            failed_ids: List[str] = []

            for idx, (job, fut) in enumerate(zip(jobs, futures)):
                if job.job_id == "job_007":
                    with self.assertRaisesRegex(ValueError, "poisoned single item"):
                        fut.result(timeout=10)
                    failed_ids.append(job.job_id)
                else:
                    outputs_by_idx[idx] = fut.result(timeout=10)

        self.assertEqual(failed_ids, ["job_007"])
        self.assertEqual(len(outputs_by_idx), 19)
        # Verify order & per-job seed fidelity
        for idx, out in outputs_by_idx.items():
            self.assertEqual(out.job_id, f"job_{idx:03d}")
            self.assertEqual(out.seed, idx)
            self.assertEqual(out.save_evidence["policy_id"], SAVE_POLICY_ID)

        # Verify genuine micro-batching happened (batches with size > 1 and <= 4)
        self.assertTrue(any(sz > 1 for sz in observed_batch_sizes), f"Expected B>1 batches, got {observed_batch_sizes}")
        self.assertTrue(all(1 <= sz <= 4 for sz in observed_batch_sizes), f"Exceeded B=4: {observed_batch_sizes}")

    def test_profile_and_server_cli_micro_batch_size(self) -> None:
        self.assertEqual(get_profile("pc_16g").micro_batch_size, 4)
        self.assertEqual(get_profile("colab_l4_pytorch").micro_batch_size, 4)
        parser = server_mod.build_arg_parser()
        args = parser.parse_args(["--profile", "pc_16g", "--micro-batch-size", "4"])
        self.assertEqual(args.micro_batch_size, 4)


if __name__ == "__main__":
    unittest.main()
