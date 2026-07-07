"""Optional perception extensions.

These modules are intentionally outside the core SVLR perception path because
some backends require mutually incompatible Python/PyTorch/Transformers stacks.
They are imported lazily only when the matching backend/config is selected.
"""
