"""Custom RL runners and models for xTerra locomotion."""

# Lazy import runner to avoid dragging heavy mjlab dependencies when only models (e.g. PlanANet) are needed
def __getattr__(name: str):
    if name == "XTerraOnPolicyRunner":
        from .runner import XTerraOnPolicyRunner
        return XTerraOnPolicyRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["XTerraOnPolicyRunner"]

