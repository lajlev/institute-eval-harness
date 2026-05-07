# harness/runner.py -- run loop, Apache-2.0
from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
import uuid
from datetime import datetime, timezone

import yaml

from harness._env import get_env_fingerprint
from harness._hash import hash_text, hash_combined_prompts, hash_dataset, hash_source_bytes
from harness._providers import call_model
from harness.exceptions import HarnessError, HarnessValidationError
from harness.manifest import build_manifest
from harness.plugin import EvalPlugin, Dataset, SampleResult
from harness.store import ArtifactStore

try:
    from harness import __version__ as _HARNESS_VERSION
except ImportError:
    _HARNESS_VERSION = "0.0.0"

try:
    import subprocess
    _git_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        stderr=subprocess.DEVNULL,
    ).decode().strip()
except Exception:
    _git_sha = _HARNESS_VERSION


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def _validate_config(cfg: dict) -> None:
    for key in ("model", "eval", "output"):
        if key not in cfg:
            raise HarnessValidationError(f"Config missing required key: {key!r}")
    if "id" not in cfg["model"]:
        raise HarnessValidationError("Config model.id is required")
    if "provider" not in cfg["model"]:
        raise HarnessValidationError("Config model.provider is required")
    if "module" not in cfg["eval"] or "class" not in cfg["eval"]:
        raise HarnessValidationError("Config eval.module and eval.class are required")


def _load_plugin(module_name: str, class_name: str) -> EvalPlugin:
    try:
        mod = importlib.import_module(module_name)
    except ImportError as e:
        raise HarnessError(f"Cannot import eval module {module_name!r}: {e}") from e
    cls = getattr(mod, class_name, None)
    if cls is None:
        raise HarnessError(f"Class {class_name!r} not found in module {module_name!r}")
    if not (isinstance(cls, type) and issubclass(cls, EvalPlugin)):
        raise HarnessError(f"{class_name!r} must be a subclass of EvalPlugin")
    return cls()


def _eval_code_hash(module_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
        src = inspect.getsourcefile(mod)
        if src:
            with open(src, "rb") as f:
                return hash_source_bytes(f.read())
    except Exception:
        pass
    return "sha256:unknown"


def _build_sampling_params(cfg: dict) -> dict:
    s = cfg.get("sampling", {})
    params: dict = {}
    if "temperature" in s:
        params["temperature"] = s["temperature"]
    if "max_tokens" in s:
        params["maxTokens"] = s["max_tokens"]
    if "top_p" in s:
        params["topP"] = s["top_p"]
    return params


def _load_dataset_from_config(cfg: dict, config_path: str) -> tuple[str, str]:
    """Returns (dataset_json_path, abs_path)."""
    ds_cfg = cfg.get("dataset", {})
    path = ds_cfg.get("path")
    if not path:
        raise HarnessValidationError("Config dataset.path is required")
    base = os.path.dirname(os.path.abspath(config_path))
    abs_path = os.path.join(base, path)
    if not os.path.exists(abs_path):
        raise HarnessValidationError(f"Dataset file not found: {abs_path}")
    return path, abs_path


def run(config_path: str, *, verbose: bool = False) -> tuple[dict, int]:
    """Execute an eval from a config file.

    Returns (manifest_dict, exit_code).
    exit_code: 0=all passed, 1=some failed, 2=harness error.
    """
    started_at = _now()

    cfg = _load_config(config_path)
    _validate_config(cfg)

    model_id = cfg["model"]["id"]
    model_provider = cfg["model"]["provider"]
    seed = cfg.get("seed")
    sampling_params = _build_sampling_params(cfg)

    eval_module = cfg["eval"]["module"]
    eval_class = cfg["eval"]["class"]

    plugin = _load_plugin(eval_module, eval_class)

    dataset = plugin.dataset()
    if len(dataset.samples) == 0:
        raise HarnessError("Dataset is empty. harness run requires at least one sample.")

    # Validate dataset (no floats, etc.)
    computed_hash = hash_dataset(dataset.samples)
    if dataset.content_hash != computed_hash:
        raise HarnessValidationError(
            f"Dataset content_hash mismatch.\n"
            f"  Plugin declared: {dataset.content_hash}\n"
            f"  Harness computed: {computed_hash}\n"
            "Update the plugin's content_hash using harness._hash.hash_dataset."
        )

    # Build prompt hashes
    prompts_config = cfg.get("prompts", [])
    prompt_dicts = []
    for p in prompts_config:
        text = p.get("text", "")
        prompt_dicts.append({
            "role": p.get("role", "user"),
            "text": text,
            "hash": hash_text(text),
        })
    prompts_combined = hash_combined_prompts(prompt_dicts) if prompt_dicts else hash_text("")

    run_id = str(uuid.uuid4())
    artifact_store_uri = cfg["output"].get("artifact_store", "local://./artifacts")
    store = ArtifactStore(artifact_store_uri, run_id)

    # Archive dataset
    _, dataset_abs = _load_dataset_from_config(cfg, config_path)
    store.copy_file(dataset_abs, "dataset.json")
    store.copy_file(config_path, "config.yaml")
    dataset_archived_path = "dataset.json"  # relative to run artifact directory

    eval_code_hash = _eval_code_hash(eval_module)
    env = get_env_fingerprint()

    model_snapshot_id = None
    sample_results: list[SampleResult] = []
    error_count = 0

    if verbose:
        print(f"[harness] run_id={run_id}")
        print(f"[harness] eval={eval_module}.{eval_class}  samples={len(dataset.samples)}")
        print(f"[harness] model={model_provider}/{model_id}")

    for i, sample in enumerate(dataset.samples):
        messages = plugin.build_prompt(sample)
        # Merge config prompts (system etc.) + eval-built messages
        full_messages = prompt_dicts_to_messages(prompt_dicts) + messages

        try:
            model_resp = call_model(model_provider, model_id, full_messages, seed, sampling_params)
            if model_snapshot_id is None:
                model_snapshot_id = model_resp.snapshot_id
            result = plugin.evaluate_sample(sample, model_resp.text)
        except HarnessError:
            raise
        except Exception as e:
            result = SampleResult(
                sample_id=sample.get("id", i),
                passed=False,
                score=None,
                scores=None,
                raw_prompt=json.dumps(full_messages, ensure_ascii=False),
                raw_response="",
                error=str(e),
            )
            error_count += 1
            model_resp = None

        sample_results.append(result)

        sample_dict = {
            "sampleId": result.sample_id,
            "passed": result.passed,
            "score": result.score,
            "scores": result.scores,
            "error": result.error,
            "metadata": result.metadata,
        }
        store.write_sample_result(sample_dict)
        store.write_raw(
            result.sample_id,
            {"messages": full_messages},
            model_resp.raw if model_resp else {"error": result.error},
        )

        if verbose:
            status = "pass" if result.passed else ("error" if result.error else "fail")
            print(f"  [{i+1}/{len(dataset.samples)}] {result.sample_id}: {status}")

    aggregate = plugin.aggregate(sample_results)
    completed_at = _now()

    manifest = build_manifest(
        schema_version=1,
        run_id=run_id,
        harness_version=_git_sha,
        started_at=started_at,
        completed_at=completed_at,
        model_id=model_id,
        model_provider=model_provider,
        model_snapshot_id=model_snapshot_id or model_id,
        prompts=prompt_dicts,
        prompts_combined_hash=prompts_combined,
        dataset_name=dataset.name,
        dataset_content_hash=dataset.content_hash,
        dataset_sample_count=len(dataset.samples),
        dataset_archived_path=dataset_archived_path,
        seed=seed,
        sampling_params=sampling_params,
        eval_name=plugin.name,
        eval_version=plugin.version,
        eval_module=eval_module,
        eval_class=eval_class,
        eval_code_hash=eval_code_hash,
        environment=env,
        pass_rate=aggregate.pass_rate,
        mean_score=aggregate.mean_score,
        scores_by_name=aggregate.scores_by_name,
        sample_count=len(sample_results),
        error_count=error_count,
        results_metadata=aggregate.metadata,
        artifact_path=os.path.join("runs", run_id),
    )

    store.write_json("manifest.json", manifest)

    if verbose:
        print(f"[harness] manifest -> {store.manifest_path}")
        print(f"[harness] pass_rate={aggregate.pass_rate:.2%}  errors={error_count}")

    exit_code = 0
    if error_count > 0 or aggregate.pass_rate < 1.0:
        exit_code = 1

    return manifest, exit_code


def prompt_dicts_to_messages(prompt_dicts: list[dict]) -> list[dict]:
    return [{"role": p["role"], "content": p["text"]} for p in prompt_dicts]
