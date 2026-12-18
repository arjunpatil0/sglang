"""Compiled batch-invariant RMSNorm must be bitwise equal to the eager batch-invariant kernel.

Inductor lowers a raw triton kernel with 1-ulp, data-dependent differences, so the
kernels are registered as opaque custom ops. Needs one CUDA GPU.
"""

import copy
import glob
import os
import types
import unittest
from unittest import mock

import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
from sglang.srt.compilation import torch_compile_decoration as tcd
from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-small")

HIDDEN = 1536  # Qwen2.5-1.5B hidden width


def _norm_weight() -> torch.Tensor:
    # The mismatch is data dependent: use a real Qwen weight if cached, else outlier-heavy random.
    pat = os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*/model.safetensors"
    )
    files = glob.glob(pat)
    if files:
        from safetensors import safe_open

        with safe_open(files[0], "pt") as f:
            return f.get_tensor("model.layers.4.input_layernorm.weight").cuda()
    g = torch.Generator(device="cuda").manual_seed(0)
    return (torch.randn(HIDDEN, device="cuda", generator=g) * 0.5 + 1).bfloat16()


def _rows(n: int, seed: int) -> torch.Tensor:
    # Heavy-tailed rows with a few massive-activation channels, like real residual streams.
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n, HIDDEN, device="cuda", generator=g) * 3
    x[:, torch.randint(0, HIDDEN, (4,), device="cuda", generator=g)] *= 100
    return x.bfloat16()


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestRMSNormCompiledMatchesEager(CustomTestCase):
    def _check(self, bs: int, fused_add: bool) -> None:
        with ops.set_batch_invariant_mode(True):
            norm = RMSNorm(HIDDEN, eps=1e-6).cuda().to(torch.bfloat16)
            with torch.no_grad():
                norm.weight.copy_(_norm_weight())
            eager = copy.deepcopy(norm)  # never enters torch.compile mode
            fake_exec = types.SimpleNamespace(
                deterministic=types.SimpleNamespace(rl_on_policy_target=None)
            )
            saved_cfg = torch._inductor.config.save_config()
            torch._dynamo.reset()
            try:
                tcd.set_torch_compile_config()
                norm.enter_torch_compile(num_tokens=bs)
                with mock.patch(
                    "sglang.srt.layers.layernorm.get_exec", new=lambda: fake_exec
                ):
                    compiled = torch.compile(
                        norm.forward,
                        dynamic=False,
                        fullgraph=True,
                        options=tcd.get_batch_invariant_compile_options(),
                    )
                    bad = 0
                    with torch.no_grad():
                        for seed in range(100):
                            args = (_rows(bs, seed),) + (
                                (_rows(bs, seed + 1000),) if fused_add else ()
                            )
                            got = compiled(*[a.clone() for a in args])
                            want = eager(*[a.clone() for a in args])
                            got, want = (got, want) if fused_add else ((got,), (want,))
                            bad += any(not torch.equal(g, w) for g, w in zip(got, want))
                self.assertEqual(
                    bad, 0, f"bs={bs}: {bad}/100 compiled outputs differ from eager"
                )
            finally:
                norm.leave_torch_compile()
                torch._inductor.config.load_config(saved_cfg)

    def test_rmsnorm_compiled_equals_eager(self):
        for bs in (1, 8):
            self._check(bs, fused_add=False)

    def test_fused_add_rmsnorm_compiled_equals_eager(self):
        for bs in (1, 8):
            self._check(bs, fused_add=True)


if __name__ == "__main__":
    unittest.main()
