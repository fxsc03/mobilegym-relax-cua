"""Compatibility bindings for the image runtime and shared Relax checkout.

Installed only in the dedicated MobileGym interpreter. No global dataclasses
patch and no changes to SGLang configuration values or training behavior.
"""

import dataclasses
import importlib.abc
import importlib.machinery
import sys
from pathlib import Path


_TARGET = "relax.backends.sglang.sglang_engine"
_ENV_TARGET = "relax.utils.env"
_MODELS_TARGET = "relax.models"
_PG_TARGET = "relax.utils.reloadable_process_group"


def _patch_process_group(module):
    # New PyTorch collectives call these C++ base methods directly. __getattr__
    # cannot forward an inherited method to the live inner NCCL group.
    cls = module.ReloadableProcessGroup
    for name in (
        "all_gather_single",
        "reduce_scatter_single",
        "all_gather_single_coalesced",
        "reduce_scatter_single_coalesced",
    ):
        if name not in cls.__dict__ and hasattr(cls, name):

            def forward(self, *args, _method=name, **kwargs):
                return self._fwd(_method, *args, **kwargs)

            setattr(cls, name, forward)

    # Membership survives offload. Checkpoint export destroys the inner PG
    # before the following vision-cache diagnostic asks for its rank/size.
    # Cache metadata only; collective calls still require a live inner PG.
    if not cls.__dict__.get("_mobilegym_static_queries") and all(hasattr(cls, name) for name in ("rank", "size")):
        original_init = cls.__init__

        def initialize(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            # new_group returns NON_GROUP_MEMBER (an integer) on ranks
            # outside a subgroup. Preserve that sentinel without querying it.
            if callable(getattr(self.group, "rank", None)) and callable(getattr(self.group, "size", None)):
                self._mobilegym_static_rank = self.group.rank()
                self._mobilegym_static_size = self.group.size()

        cls.__init__ = initialize
        for name in ("rank", "size"):
            original = getattr(cls, name)

            def query(self, _name=name, _original=original):
                if self.group is None and f"_mobilegym_static_{_name}" in self.__dict__:
                    return self.__dict__[f"_mobilegym_static_{_name}"]
                return _original(self)

            setattr(cls, name, query)
        cls._mobilegym_static_queries = True


class _DataclassesProxy:
    def __init__(self, server_args):
        self.server_args = server_args

    def fields(self, value):
        cls = value if isinstance(value, type) else type(value)
        if cls is self.server_args and not dataclasses.is_dataclass(cls):
            from sglang.srt.arg_groups.arg_utils import record_fields

            return record_fields(cls)
        return dataclasses.fields(value)

    def __getattr__(self, name):
        return getattr(dataclasses, name)


def _patch(module):
    if module.__name__ == _PG_TARGET:
        _patch_process_group(module)
    elif module.__name__ == _MODELS_TARGET:
        # Native packages win; supply only absent baseline control interfaces.
        fallback = str(Path(__file__).resolve().parent / "compat_models")
        if fallback not in module.__path__:
            module.__path__.append(fallback)
    elif module.__name__ == _ENV_TARGET:
        # Newer Megatron wraps the native QKV/checkpoint paths with optional
        # Qwen3.8 features. Older Relax registries lack these off-by-default
        # bindings; keeping them false selects the original native paths.
        for name in ("RELAX_QWEN38_QSA_ROUTED_QKV", "RELAX_QWEN38_QSA_RECOMPUTE_REPLAY"):
            if not hasattr(module.Envs, name):
                setattr(module.Envs, name, module.EnvProperty(name, bool, False))
    elif not dataclasses.is_dataclass(module.ServerArgs):
        module.dataclasses = _DataclassesProxy(module.ServerArgs)


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        _patch(module)

    def __getattr__(self, name):
        return getattr(self.original, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (_TARGET, _ENV_TARGET, _MODELS_TARGET, _PG_TARGET):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    for name in (_TARGET, _ENV_TARGET, _MODELS_TARGET, _PG_TARGET):
        if name in sys.modules:
            _patch(sys.modules[name])
