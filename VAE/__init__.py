"""Public OctVideo VAE API with lazy imports."""

__all__ = [
    "OctVideoEncoder",
    "OctVideoSparseDecoder",
    "OctVideoVAE",
]


def __getattr__(name: str):
    if name == "OctVideoEncoder":
        from .encoder import OctVideoEncoder

        return OctVideoEncoder
    if name == "OctVideoSparseDecoder":
        from .decoder import OctVideoSparseDecoder

        return OctVideoSparseDecoder
    if name == "OctVideoVAE":
        from .model import OctVideoVAE

        return OctVideoVAE
    raise AttributeError(name)
