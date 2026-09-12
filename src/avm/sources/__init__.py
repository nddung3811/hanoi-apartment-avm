"""Portal-neutral source adapter interfaces and test fixtures."""

from avm.sources.base import SourceAdapter
from avm.sources.batdongsan import BatdongsanAdapter
from avm.sources.fixture import FixtureSourceAdapter

__all__ = ["BatdongsanAdapter", "FixtureSourceAdapter", "SourceAdapter"]
