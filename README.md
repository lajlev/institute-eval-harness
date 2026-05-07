# harness-eval

**Institute of Agentic Practice — Eval Harness v0**

Apache-2.0 licensed. Intended to be cited externally: science cannot publish
defensible claims without a reproducible evaluation harness.

---

## Quick start

```bash
pip install -e ".[anthropic]"   # or .[openai] for OpenAI models

# Run the deterministic arithmetic example (no API key required)
harness run examples/arithmetic/run.yaml

# Run the sentiment classification example
harness run examples/classification/run.yaml

# Compare two manifest files for byte-identity
harness diff artifacts/runs/<run-a>/manifest.json artifacts/runs/<run-b>/manifest.json

# Show a manifest summary
harness show artifacts/runs/<run-id>/manifest.json
```

For the `local` provider (used in examples), no API key is needed. For real
providers set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` as appropriate.

---

## CLI reference

### `harness run <config.yaml>`

Execute an eval from a YAML config file.

| Exit code | Meaning |
|-----------|---------|
| `0` | All samples passed |
| `1` | Eval failure — one or more samples failed or errored |
| `2` | Harness error — empty dataset, config validation failure, import error |

### `harness diff <manifest-a> <manifest-b>`

Compare two manifests for byte-identity (ignoring `runId`, `timestamps`, and
`artifactPath`). Emits a prominent warning if `model.snapshotId` differs between
runs:

```
WARNING: model.snapshotId mismatch — these runs compared across different model snapshots.
  run-a: claude-sonnet-4-6-20250514
  run-b: claude-sonnet-4-6-20250601
Results may differ due to model changes, not eval changes.
```

Exits `0` if identical, `1` if different.

### `harness show <manifest.json>`

Print a human-readable summary of a manifest.

---

## Config YAML format

```yaml
model:
  id: claude-sonnet-4-6
  provider: anthropic           # anthropic | openai | local

prompts:
  - role: system
    text: "You are a helpful assistant."

dataset:
  path: dataset.json            # relative to this config file

seed: 42

sampling:
  temperature: 0.0
  max_tokens: 1024
  top_p: 1.0

eval:
  module: evals.arithmetic      # Python module containing EvalPlugin subclass
  class: ArithmeticEval

output:
  artifact_store: "local://./artifacts"   # v0: local only
```

**Prompt hashing note:** prompt hashes are computed over NFC-normalized UTF-8
bytes with no trailing-newline stripping and no whitespace normalization. If
your editor auto-trims trailing whitespace or newlines, the stored hash will
shift. Keep prompt text identical across runs to guarantee manifest byte-identity.

---

## Plugin contract

Add a new eval by implementing `EvalPlugin` in a single Python module. No
changes to harness core are required.

```python
from harness.plugin import EvalPlugin, Dataset, SampleResult, AggregateResult
from harness._hash import hash_dataset

_SAMPLES = (
    {"id": "q1", "question": "2+2", "answer": 4},
)
_CONTENT_HASH = hash_dataset(_SAMPLES)

class MyEval(EvalPlugin):
    @property
    def name(self) -> str:
        return "my-eval-v1"          # stable, lowercase, hyphen-separated

    @property
    def version(self) -> str:
        return "1.0.0"

    def dataset(self) -> Dataset:
        return Dataset(name="my-eval-v1", samples=_SAMPLES, content_hash=_CONTENT_HASH)

    def build_prompt(self, sample: dict) -> list[dict]:
        return [{"role": "user", "content": sample["question"]}]

    def evaluate_sample(self, sample: dict, response: str) -> SampleResult:
        passed = str(sample["answer"]) in response
        return SampleResult(
            sample_id=sample["id"],
            passed=passed,
            score=1.0 if passed else 0.0,
            scores={"exact_match": 1.0 if passed else 0.0},
            raw_prompt=str(self.build_prompt(sample)),
            raw_response=response,
        )

    def aggregate(self, results):
        if not results:
            return AggregateResult(pass_rate=0.0, mean_score=None, scores_by_name=None)
        n = len(results)
        pass_rate = sum(1 for r in results if r.passed) / n
        return AggregateResult(pass_rate=pass_rate, mean_score=pass_rate, scores_by_name=None)
```

### Plugin constraints

| Rule | Why |
|------|-----|
| No harness internals on the import path | Eval can be archived and cited without full harness install |
| `Dataset.samples` must not contain floats | Floats have no unique canonical JSON representation; use ints or strings |
| `build_prompt` must be pure (no network, no randomness) | Prompt text is hashed and stored in the manifest |
| `evaluate_sample` must not call the model | Scorer and inference are cleanly separated |
| `eval.codeHash` is computed by the harness | Plugin author cannot override; the harness is authoritative |

---

## Manifest format (schema v1)

Each run writes `manifest.json` to `artifacts/runs/<runId>/`. Two manifests are
**byte-identical** when all fields match except `runId`, `timestamps`, and
`artifactPath`.

```json
{
  "$schema": "https://harness.institute/schemas/manifest/v1.json",
  "schemaVersion": 1,
  "runId": "uuid-v4",
  "harnessVersion": "a1b2c3d",
  "timestamps": {
    "startedAt": "2026-05-07T10:00:00.000Z",
    "completedAt": "2026-05-07T10:01:23.456Z"
  },
  "model": {
    "id": "claude-sonnet-4-6",
    "provider": "anthropic",
    "snapshotId": "claude-sonnet-4-6-20250514"
  },
  "prompts": [
    { "role": "system", "text": "...", "hash": "sha256:..." }
  ],
  "promptsCombinedHash": "sha256:...",
  "dataset": {
    "name": "arithmetic-v1",
    "contentHash": "sha256:...",
    "sampleCount": 10,
    "archivedPath": "runs/<runId>/dataset.json"
  },
  "seed": 42,
  "samplingParams": { "temperature": 0.0, "maxTokens": 1024 },
  "eval": {
    "name": "arithmetic-v1",
    "version": "1.0.0",
    "module": "evals.arithmetic",
    "class": "ArithmeticEval",
    "codeHash": "sha256:..."
  },
  "environment": {
    "pythonVersion": "3.11.5",
    "platform": "darwin-arm64",
    "packages": { "anthropic": "0.43.0", "harness": "0.1.0" }
  },
  "results": {
    "passRate": 1.0,
    "meanScore": 1.0,
    "scoresByName": { "exact_match": 1.0 },
    "sampleCount": 10,
    "errorCount": 0,
    "metadata": {}
  },
  "artifactPath": "runs/<runId>/"
}
```

### Reproducibility guarantee

`harness diff` strips `runId`, `timestamps`, and `artifactPath` before
comparing. All other fields are load-bearing for reproducibility. The minimum
required fields are:

- `model.id` + `model.provider` + `model.snapshotId`
- All `prompts[*].hash` + `prompts[*].text` + `promptsCombinedHash`
- `dataset.contentHash`
- `seed`
- `samplingParams` (full object)
- `eval.name` + `eval.version` + `eval.module` + `eval.class` + `eval.codeHash`
- `harnessVersion`
- `environment.pythonVersion` + `environment.packages`

### What the harness does NOT guarantee

`temperature=0.0` does not guarantee identical outputs across providers or
successive calls. `seed` achieves determinism only where the provider explicitly
supports it. **Published artifacts must reference `model.snapshotId`, not
`model.id`.** A reproducibility claim is about a specific snapshot.

---

## Artifact store layout

```
artifacts/
  runs/
    <runId>/
      manifest.json            # reproducibility manifest
      config.yaml              # verbatim copy of input config
      dataset.json             # verbatim copy of dataset
      samples/
        <sample_id>.json       # SampleResult per sample
      raw/
        <sample_id>_req.json   # messages list sent to model
        <sample_id>_res.json   # raw model API response
```

v0 supports `local://` only. S3/GCS support is planned for a follow-on release.

---

## License

Apache-2.0. See [LICENSE](LICENSE).
