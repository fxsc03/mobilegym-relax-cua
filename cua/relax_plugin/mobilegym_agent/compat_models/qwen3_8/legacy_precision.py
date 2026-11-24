"""Preserve the existing compiler policy on the native Qwen3.5 GDN path."""


def prep_compile() -> bool:
    import torch._dynamo.config

    # Megatron passes ``disable=not prep_compile()`` to a temporary config
    # context. Return its current state so that context changes no policy.
    return not torch._dynamo.config.disable
