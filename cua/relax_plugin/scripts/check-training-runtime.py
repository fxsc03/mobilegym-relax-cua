"""Fail before model loading if this host's sampling runtime is incompatible."""

import dataclasses
import importlib.metadata

import torch
from sglang.srt.server_args import ServerArgs


for name in ("torch", "sglang", "sglang-kernel", "transformers", "tokenizers"):
    print(f"Runtime {name}: {importlib.metadata.version(name)}", flush=True)

import megatron.bridge  # noqa: E402, F401
from sgl_kernel import rmsnorm  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402, F401
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: E402, F401

import relax.entrypoints.train  # noqa: E402, F401
from relax.backends.sglang import sglang_engine  # noqa: E402
from relax.utils.env import Envs  # noqa: E402


assert "model_path" in {field.name for field in sglang_engine.dataclasses.fields(ServerArgs)}
if not dataclasses.is_dataclass(ServerArgs):
    assert dataclasses.fields is not sglang_engine.dataclasses.fields
assert not Envs.RELAX_QWEN38_QSA_ROUTED_QKV
assert not Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY
values = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
weights = torch.ones(128, device="cuda", dtype=torch.bfloat16)
actual = rmsnorm(values, weights, 1e-6)
expected = (values.float() * torch.rsqrt(values.float().square().mean(-1, keepdim=True) + 1e-6)).to(values.dtype)
torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
torch.cuda.synchronize()
print("Training/sampling imports and native CUDA RMSNorm check passed", flush=True)

# Exercise the training GDN backend, including its TileLang compiler and backward.
# An import/RMSNorm-only check cannot detect a mixed CUDA compiler/header installation.
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
q = torch.nn.functional.normalize(torch.randn(1, 256, 8, 128, device='cuda', dtype=torch.bfloat16), dim=-1).requires_grad_()
k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1).requires_grad_()
v = torch.randn(1, 256, 16, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
g = (-torch.rand(1, 256, 16, device='cuda', dtype=torch.float32)).requires_grad_()
beta = torch.rand(1, 256, 16, device='cuda', dtype=torch.bfloat16, requires_grad=True)
cu_seqlens = torch.tensor([0, 128, 256], device='cuda', dtype=torch.int32)
output, _ = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta,
    cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=False)
assert output.shape == v.shape and torch.isfinite(output).all()
output.float().square().mean().backward()
for name, value in [('q', q), ('k', k), ('v', v), ('g', g), ('beta', beta)]:
    assert value.grad is not None and torch.isfinite(value.grad).all(), name
torch.cuda.synchronize()
print('Packed GDN forward/backward and CUDA compilation check passed', flush=True)
