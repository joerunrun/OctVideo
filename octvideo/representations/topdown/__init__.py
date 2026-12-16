"""Top-down sparse video octree builders."""

__all__ = ["build_topdown_rgb_grad12_octree", "populate_topdown_rgb_grad12"]


def __getattr__(name):
    if name in __all__:
        from . import builder
        return getattr(builder, name)
    raise AttributeError(name)
