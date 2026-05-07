# evals/arithmetic.py -- deterministic arithmetic eval, Apache-2.0
#
# Example eval 1: trivial deterministic arithmetic.
# Uses provider=local so no API key required; byte-identical on every re-run.
from __future__ import annotations

import json
import re
from harness.plugin import EvalPlugin, Dataset, SampleResult, AggregateResult
from harness._hash import hash_dataset


_SAMPLES = (
    {"id": "arith-01", "expression": "2 + 3", "answer": 5},
    {"id": "arith-02", "expression": "10 - 4", "answer": 6},
    {"id": "arith-03", "expression": "3 * 7", "answer": 21},
    {"id": "arith-04", "expression": "100 / 4", "answer": 25},
    {"id": "arith-05", "expression": "15 + 27", "answer": 42},
    {"id": "arith-06", "expression": "8 * 8", "answer": 64},
    {"id": "arith-07", "expression": "50 - 13", "answer": 37},
    {"id": "arith-08", "expression": "6 * 9", "answer": 54},
    {"id": "arith-09", "expression": "144 / 12", "answer": 12},
    {"id": "arith-10", "expression": "17 + 25", "answer": 42},
)

_CONTENT_HASH = hash_dataset(_SAMPLES)


class ArithmeticEval(EvalPlugin):
    """Deterministic arithmetic eval.

    Asks the model to evaluate simple integer arithmetic expressions.
    With provider=local and temperature=0.0 this produces byte-identical
    manifests on every re-run.
    """

    @property
    def name(self) -> str:
        return "arithmetic-v1"

    @property
    def version(self) -> str:
        return "1.0.0"

    def dataset(self) -> Dataset:
        return Dataset(
            name="arithmetic-v1",
            samples=_SAMPLES,
            content_hash=_CONTENT_HASH,
        )

    def build_prompt(self, sample: dict) -> list[dict]:
        expr = sample["expression"]
        return [{"role": "user", "content": f"Calculate: {expr}. Reply with the numeric answer only."}]

    def evaluate_sample(self, sample: dict, response: str) -> SampleResult:
        expected = sample["answer"]

        # Find the first integer or simple decimal in the response
        nums = re.findall(r"-?\d+(?:\.\d+)?", response)
        passed = False
        score = 0.0
        if nums:
            try:
                got = float(nums[0])
                passed = abs(got - expected) < 1e-9
                score = 1.0 if passed else 0.0
            except ValueError:
                pass

        return SampleResult(
            sample_id=sample["id"],
            passed=passed,
            score=score,
            scores={"exact_match": score},
            raw_prompt=json.dumps(self.build_prompt(sample), ensure_ascii=False),
            raw_response=response,
            error=None,
            metadata={"expected": expected, "response_numbers": nums},
        )

    def aggregate(self, results: list[SampleResult]) -> AggregateResult:
        if not results:
            return AggregateResult(pass_rate=0.0, mean_score=None, scores_by_name=None)
        n = len(results)
        pass_rate = sum(1 for r in results if r.passed) / n
        scores = [r.score for r in results if r.score is not None]
        mean_score = sum(scores) / len(scores) if scores else None
        em_scores = [r.scores["exact_match"] for r in results if r.scores]
        return AggregateResult(
            pass_rate=pass_rate,
            mean_score=mean_score,
            scores_by_name={"exact_match": sum(em_scores) / len(em_scores)} if em_scores else None,
        )
