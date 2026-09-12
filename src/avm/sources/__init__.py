"""Portal-neutral source adapter interfaces and test fixtures."""

from avm.sources.base import SourceAdapter
from avm.sources.batdongsan import BatdongsanAdapter
from avm.sources.fixture import FixtureSourceAdapter
from avm.sources.mogi import MogiAdapter

__all__ = [
    "BatdongsanAdapter",
    "FixtureSourceAdapter",
    "MogiAdapter",
    "SourceAdapter",
]
