# harness/manifest.py -- manifest writer, Apache-2.0
from __future__ import annotations

import json
from typing import Any


def build_manifest(
    *,
    schema_version: int,
    run_id: str,
    harness_version: str,
    started_at: str,
    completed_at: str,
    model_id: str,
    model_provider: str,
    model_snapshot_id: str | None,
    prompts: list[dict],
    prompts_combined_hash: str,
    dataset_name: str,
    dataset_content_hash: str,
    dataset_sample_count: int,
    dataset_archived_path: str,
    seed: int | None,
    sampling_params: dict,
    eval_name: str,
    eval_version: str,
    eval_module: str,
    eval_class: str,
    eval_code_hash: str,
    environment: dict,
    pass_rate: float,
    mean_score: float | None,
    scores_by_name: dict[str, float] | None,
    sample_count: int,
    error_count: int,
    results_metadata: dict,
    artifact_path: str,
) -> dict:
    return {
        "$schema": "https://harness.institute/schemas/manifest/v1.json",
        "schemaVersion": schema_version,
        "runId": run_id,
        "harnessVersion": harness_version,
        "timestamps": {
            "startedAt": started_at,
            "completedAt": completed_at,
        },
        "model": {
            "id": model_id,
            "provider": model_provider,
            "snapshotId": model_snapshot_id,
        },
        "prompts": prompts,
        "promptsCombinedHash": prompts_combined_hash,
        "dataset": {
            "name": dataset_name,
            "contentHash": dataset_content_hash,
            "sampleCount": dataset_sample_count,
            "archivedPath": dataset_archived_path,
        },
        "seed": seed,
        "samplingParams": sampling_params,
        "eval": {
            "name": eval_name,
            "version": eval_version,
            "module": eval_module,
            "class": eval_class,
            "codeHash": eval_code_hash,
        },
        "environment": environment,
        "results": {
            "passRate": pass_rate,
            "meanScore": mean_score,
            "scoresByName": scores_by_name,
            "sampleCount": sample_count,
            "errorCount": error_count,
            "metadata": results_metadata,
        },
        "artifactPath": artifact_path,
    }


def canonical_manifest(manifest: dict) -> dict:
    """Strip non-reproducible fields for harness diff comparisons."""
    m = dict(manifest)
    m.pop("runId", None)
    m.pop("timestamps", None)
    m.pop("artifactPath", None)
    return m


def canonical_json(manifest: dict) -> str:
    """Deterministic JSON for comparison (sorted keys, no trailing newline)."""
    return json.dumps(canonical_manifest(manifest), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
