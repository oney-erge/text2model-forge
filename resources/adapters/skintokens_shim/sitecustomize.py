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
        # Every Auto class (AutoModel, AutoModelForCausalLM, ...) and both ways in: its token model is built with
        # AutoModelForCausalLM.from_config(..., attn_implementation="flash_attention_2"), which a patch of
        # AutoModel.from_pretrained alone missed (W6, 16 December).
        from transformers.models.auto import auto_factory

        def _sdpa(method):
            def call(cls, *args, **kwargs):
                for key in ("_attn_implementation", "attn_implementation"):
                    if kwargs.get(key) == "flash_attention_2":
                        kwargs[key] = "sdpa"
                return method(cls, *args, **kwargs)
            return classmethod(call)

        for _name in ("from_config", "from_pretrained"):
            setattr(auto_factory._BaseAutoModelClass, _name, _sdpa(getattr(auto_factory._BaseAutoModelClass, _name).__func__))
    except ImportError:
        pass
