from .safe_sageattention import MiniMaxH3SafeSageAttentionPatch


NODE_CLASS_MAPPINGS = {
    "LiaowuMiniMaxH3SafeSageAttentionPatch": MiniMaxH3SafeSageAttentionPatch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LiaowuMiniMaxH3SafeSageAttentionPatch": "MiniMax H3 Safe SageAttention Patch",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
