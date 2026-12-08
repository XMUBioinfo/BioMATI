"""BioMATI: query-wise multi-positive learning for compound-cold target fishing."""

__all__ = ["BioMATI", "SequenceOnlyDEXML"]


def __getattr__(name: str):
    if name == "BioMATI":
        from .model import BioMATI

        return BioMATI
    if name == "SequenceOnlyDEXML":
        from .anchor import SequenceOnlyDEXML

        return SequenceOnlyDEXML
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
