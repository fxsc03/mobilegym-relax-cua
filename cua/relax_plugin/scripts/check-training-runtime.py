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
