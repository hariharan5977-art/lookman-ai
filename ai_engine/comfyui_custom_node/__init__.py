"""
ComfyUI-LookmanAI Custom Node Pack
Exposes Lookman Security Technologies' custom PyTorch LoRA model (Lookman-AI-v1)
directly inside ComfyUI for CCTV visual inspection, chat, and tactical frame annotation.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
