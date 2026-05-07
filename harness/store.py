# harness/store.py -- artifact store (local:// for v0), Apache-2.0
from __future__ import annotations

import json
import os
import shutil


class ArtifactStore:
    """Write-only artifact store for a single run.

    v0 supports local:// URIs only. URI format: local://<abs-or-relative-path>
    or just a plain directory path (treated as local://).
    """

    def __init__(self, store_uri: str, run_id: str):
        base = self._resolve_base(store_uri)
        self.run_dir = os.path.join(base, "runs", run_id)
        os.makedirs(os.path.join(self.run_dir, "samples"), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "raw"), exist_ok=True)

    @staticmethod
    def _resolve_base(uri: str) -> str:
        if uri.startswith("local://"):
            path = uri[len("local://"):]
            return os.path.abspath(path) if path else os.getcwd()
        if uri.startswith("s3://") or uri.startswith("gs://"):
            raise NotImplementedError("Cloud storage is not implemented in v0")
        return os.path.abspath(uri)

    def write_json(self, filename: str, data: dict) -> None:
        path = os.path.join(self.run_dir, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")

    def write_text(self, filename: str, text: str) -> None:
        path = os.path.join(self.run_dir, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def copy_file(self, src: str, dest_filename: str) -> None:
        dest = os.path.join(self.run_dir, dest_filename)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(src, dest)

    def write_sample_result(self, sample_result: dict) -> None:
        sid = sample_result["sampleId"]
        self.write_json(f"samples/{sid}.json", sample_result)

    def write_raw(self, sample_id, request: dict, response: dict) -> None:
        self.write_json(f"raw/{sample_id}_req.json", request)
        self.write_json(f"raw/{sample_id}_res.json", response)

    @property
    def manifest_path(self) -> str:
        return os.path.join(self.run_dir, "manifest.json")

    @property
    def artifact_path(self) -> str:
        return self.run_dir
