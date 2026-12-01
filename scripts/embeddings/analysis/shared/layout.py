"""Deterministic, format-separated paths for one embedding-analysis run."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """Keep tables, binary arrays, metadata and figures in distinct trees.

    The same relative path is used below each format root.  For example, an
    AaHD1 clustering table and array live below ``tables/shards/AaHD1`` and
    ``arrays/shards/AaHD1`` respectively.  This makes paths predictable while
    preventing mixed file formats in analysis directories.
    """

    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def arrays(self) -> Path:
        return self.root / "arrays"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata"

    @property
    def plots(self) -> Path:
        return self.root / "plots"

    def create(self) -> None:
        for directory in (self.tables, self.arrays, self.metadata, self.plots):
            directory.mkdir(parents=True, exist_ok=True)

    def table(self, *parts: str) -> Path:
        return self.tables.joinpath(*parts)

    def array(self, *parts: str) -> Path:
        return self.arrays.joinpath(*parts)

    def meta(self, *parts: str) -> Path:
        return self.metadata.joinpath(*parts)

    def plot(self, *parts: str) -> Path:
        return self.plots.joinpath(*parts)
