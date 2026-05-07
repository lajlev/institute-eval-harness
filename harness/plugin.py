# harness/plugin.py -- public contract, Apache-2.0
# Do not break across minor versions.
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Dataset:
    """Immutable, content-addressed dataset.

    samples must be JSON-serialisable and must not contain float values
    (use strings or ints). content_hash must be computed with harness._hash.hash_dataset.
    """
    name: str
    samples: tuple[dict, ...]
    content_hash: str


@dataclass
class SampleResult:
    """Result for a single dataset sample.

    Error-sample canonical form: passed=False, score=None, scores=None,
    raw_response="", error=<message string>.

    Transient model API failures raise HarnessError, not SampleResult with error set.
    A structured error (e.g. content-filter refusal) produces a SampleResult with
    error set and raw_response="".
    """
    sample_id: str | int
    passed: bool
    score: float | None
    scores: dict[str, float] | None
    raw_prompt: str
    raw_response: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregateResult:
    """Eval-level summary aggregated from all SampleResults."""
    pass_rate: float
    mean_score: float | None
    scores_by_name: dict[str, float] | None
    metadata: dict[str, Any] = field(default_factory=dict)


class EvalPlugin(ABC):
    """Minimal interface for a harness eval.

    One module = one eval. No harness internals may be imported in the plugin
    module — it must be importable with only stdlib and its own declared
    dependencies on PYTHONPATH.

    Forward-compatibility: this ABC is intentionally additive-compatible with
    a future AgentEvalPlugin / HybridEval interface where evaluate_sample may
    accept an opaque transcript object instead of a plain str response. Do not
    treat "response is a model string" as a load-bearing assumption. The harness
    will widen the signature in a minor version via a parallel ABC without
    breaking existing implementations.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable, lowercase, hyphen-separated identifier.
        Changing this value is a breaking change for run comparisons."""

    @property
    @abstractmethod
    def version(self) -> str:
        """Semantic version of this eval, e.g. '1.0.0'."""

    @abstractmethod
    def dataset(self) -> Dataset:
        """Return the fixed Dataset this eval operates on. Called once per run.

        If the dataset is empty, harness run exits with code 2 (harness error).
        aggregate([]) must return AggregateResult(pass_rate=0.0, mean_score=None,
        scores_by_name=None) regardless.
        """

    @abstractmethod
    def build_prompt(self, sample: dict) -> list[dict]:
        """Convert a dataset sample into a messages list.

        Format: [{"role": "user", "content": "..."}, ...]
        Must be pure: no network calls, no randomness, no side effects.
        """

    @abstractmethod
    def evaluate_sample(self, sample: dict, response: str) -> SampleResult:
        """Score a single model response against one dataset sample.

        response="" when the model returned a structured error (see error-sample
        canonical form in SampleResult docstring). evaluate_sample must handle
        empty response deterministically.
        """

    @abstractmethod
    def aggregate(self, results: list[SampleResult]) -> AggregateResult:
        """Reduce per-sample results to an eval-level summary.

        Must handle results=[] and return AggregateResult with pass_rate=0.0,
        mean_score=None, scores_by_name=None in that case.
        """
