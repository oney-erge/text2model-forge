"""Loaded at the start of every Python process of a SkinTokens run (FORGE_SKINTOKENS_SHIM=1), and of no other process.

- Its language model is loaded with ``flash_attention_2``: loaded with PyTorch's attention instead (see flash_attn_interface).
- Its Blender helper serves pickled objects on 0.0.0.0, every network interface: kept to this machine (127.0.0.1)."""
import os

if os.environ.get("FORGE_SKINTOKENS_SHIM") == "1":
    try:
        import bottle

        _run = bottle.run

        def _local_run(*args, **kwargs):
            kwargs["host"] = "127.0.0.1"
            return _run(*args, **kwargs)

        bottle.run = _local_run
    except ImportError:
        pass
    try:
        import transformers

        _load = transformers.AutoModel.from_pretrained

        def _from_pretrained(*args, **kwargs):
            for key in ("_attn_implementation", "attn_implementation"):
                if kwargs.get(key) == "flash_attention_2":
                    kwargs[key] = "sdpa"
            return _load(*args, **kwargs)

        transformers.AutoModel.from_pretrained = _from_pretrained
    except ImportError:
        pass
