"""Forge's trained models (plan §4 T): T2 motion, T3 critic and T1 anatomy.

Runs in the training environment (PyTorch with CUDA 12.8 for the RTX 5090), with the repository
installed editable so data is read through ``text2model_forge.learn`` exactly as the pipeline
reads it. Every checkpoint records its training sources and their combined licence.
"""

import os

# transformers 5 fetches replacement routines from the internet whenever a model changes between training and use (one server's
# request limit ended a run on 23 December). Nothing here needs them: a model runs with what is installed.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
