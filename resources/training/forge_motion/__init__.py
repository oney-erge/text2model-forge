"""Forge's trained models (plan §4 T): T2 motion, T3 critic and T1 anatomy.

Runs in the training environment (PyTorch with CUDA 12.8 for the RTX 5090), with the repository
installed editable so data is read through ``text2model_forge.learn`` exactly as the pipeline
reads it. Every checkpoint records its training sources and their combined licence.
"""
