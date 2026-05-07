# evals/classification.py -- sampling-based classification eval, Apache-2.0
#
# Example eval 2: multi-temperature sentiment classification on a held-out set.
# Uses provider=local with seed control so outputs are deterministic on re-run.
from __future__ import annotations

import json
from harness.plugin import EvalPlugin, Dataset, SampleResult, AggregateResult
from harness._hash import hash_dataset


_SAMPLES = (
    {"id": "cls-01", "text": "The product arrived quickly and works perfectly.", "label": "positive"},
    {"id": "cls-02", "text": "Terrible customer service, will not buy again.", "label": "negative"},
    {"id": "cls-03", "text": "It was okay, nothing special.", "label": "neutral"},
    {"id": "cls-04", "text": "Absolutely love this! Highly recommended.", "label": "positive"},
    {"id": "cls-05", "text": "Broke after one week. Very disappointed.", "label": "negative"},
    {"id": "cls-06", "text": "Decent quality for the price.", "label": "neutral"},
    {"id": "cls-07", "text": "Best purchase I have made this year!", "label": "positive"},
    {"id": "cls-08", "text": "Does not match the description at all.", "label": "negative"},
)

_CONTENT_HASH = hash_dataset(_SAMPLES)

_VALID_LABELS = {"positive", "negative", "neutral"}


class SentimentClassificationEval(EvalPlugin):
    """Sampling-based sentiment classification eval.

    Demonstrates seed-controlled reproducibility. With provider=local the
    responses are a deterministic function of the prompt, so byte-identical
    manifests are produced on every re-run regardless of seed.

    With a real provider (anthropic/openai), set temperature=0.0 and seed
    in the config for best reproducibility.
    """

    @property
    def name(self) -> str:
        return "sentiment-classification-v1"

    @property
    def version(self) -> str:
        return "1.0.0"

    def dataset(self) -> Dataset:
        return Dataset(
            name="sentiment-classification-v1",
            samples=_SAMPLES,
            content_hash=_CONTENT_HASH,
        )

    def build_prompt(self, sample: dict) -> list[dict]:
        return [
            {
                "role": "user",
                "content": (
                    f'Classify the sentiment of the following text as exactly one of: '
                    f'positive, negative, or neutral.\n\nText: "{sample["text"]}"\n\n'
                    f"Reply with a single word: positive, negative, or neutral."
                ),
            }
        ]

    def evaluate_sample(self, sample: dict, response: str) -> SampleResult:
        expected = sample["label"]
        predicted = response.strip().lower().rstrip(".")

        # Accept the label if it appears at the start of the response
        predicted_label = None
        for label in _VALID_LABELS:
            if predicted.startswith(label):
                predicted_label = label
                break

        passed = predicted_label == expected
        score = 1.0 if passed else 0.0

        # Per-dimension scores: correct classification + label validity
        valid = 1.0 if predicted_label is not None else 0.0

        return SampleResult(
            sample_id=sample["id"],
            passed=passed,
            score=score,
            scores={
                "accuracy": score,
                "label_valid": valid,
            },
            raw_prompt=json.dumps(self.build_prompt(sample), ensure_ascii=False),
            raw_response=response,
            error=None,
            metadata={
                "expected": expected,
                "predicted": predicted_label,
                "raw_predicted": predicted[:64],
            },
        )

    def aggregate(self, results: list[SampleResult]) -> AggregateResult:
        if not results:
            return AggregateResult(pass_rate=0.0, mean_score=None, scores_by_name=None)
        n = len(results)
        pass_rate = sum(1 for r in results if r.passed) / n
        scores = [r.score for r in results if r.score is not None]
        mean_score = sum(scores) / len(scores) if scores else None

        dim_scores: dict[str, list[float]] = {"accuracy": [], "label_valid": []}
        for r in results:
            if r.scores:
                for dim in dim_scores:
                    if dim in r.scores:
                        dim_scores[dim].append(r.scores[dim])

        scores_by_name = {
            dim: sum(vals) / len(vals)
            for dim, vals in dim_scores.items()
            if vals
        } or None

        return AggregateResult(
            pass_rate=pass_rate,
            mean_score=mean_score,
            scores_by_name=scores_by_name,
        )
