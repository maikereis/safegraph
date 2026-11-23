"""Name-based lookup of pipeline strategies.

The registry stores zero-argument factories, so it knows nothing about
configuration or infrastructure, and pipelines are only built (indexes
loaded, graphs parsed) when actually selected.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from safegraph_qa.core.ports import QAPipeline


@dataclass(frozen=True)
class PipelineSpec:
    """A selectable pipeline.

    Attributes:
        name: Unique identifier used on the command line.
        description: One-line summary shown by ``safegraph-qa list``.
        factory: Builds the pipeline on demand.
        default: Whether ``compare`` runs it when no pipelines are named (variants
            that are not part of the comparison set this to ``False``).
    """

    name: str
    description: str
    factory: Callable[[], QAPipeline]
    default: bool = True


class UnknownPipelineError(KeyError):
    """Raised when a requested pipeline name is not registered."""


class PipelineRegistry:
    """Holds pipeline specs and builds pipelines by name.

    Args:
        specs: The pipelines to register, in display order.

    Raises:
        ValueError: If two specs share a name.
    """

    def __init__(self, specs: Iterable[PipelineSpec]) -> None:
        self._specs: dict[str, PipelineSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"Duplicate pipeline name: {spec.name!r}")
            self._specs[spec.name] = spec

    @property
    def names(self) -> list[str]:
        """Registered names in registration order."""
        return list(self._specs)

    @property
    def default_names(self) -> list[str]:
        """Names run by ``compare`` when none are given, in registration order."""
        return [s.name for s in self._specs.values() if s.default]

    def describe(self) -> list[tuple[str, str]]:
        """``(name, description)`` pairs in registration order."""
        return [(s.name, s.description) for s in self._specs.values()]

    def create(self, name: str) -> QAPipeline:
        """Builds the pipeline registered under ``name``.

        Raises:
            UnknownPipelineError: If ``name`` is not registered.
        """
        try:
            spec = self._specs[name]
        except KeyError:
            raise UnknownPipelineError(f"Unknown pipeline {name!r}; available: {', '.join(self.names)}") from None
        return spec.factory()

    def create_many(self, names: Sequence[str]) -> list[QAPipeline]:
        """Builds several pipelines, preserving the requested order."""
        return [self.create(name) for name in names]
