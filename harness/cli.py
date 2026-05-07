#!/usr/bin/env python3
# harness/cli.py -- CLI entry point, Apache-2.0
from __future__ import annotations

import argparse
import json
import sys

from harness.exceptions import HarnessError


def cmd_run(args):
    from harness.runner import run
    try:
        manifest, exit_code = run(args.config, verbose=not args.quiet)
        if not args.quiet:
            print(f"\n[harness] artifact path: {manifest['artifactPath']}")
        sys.exit(exit_code)
    except HarnessError as e:
        print(f"[harness] ERROR: {e}", file=sys.stderr)
        sys.exit(2)


def cmd_diff(args):
    with open(args.manifest_a, encoding="utf-8") as f:
        a = json.load(f)
    with open(args.manifest_b, encoding="utf-8") as f:
        b = json.load(f)

    from harness.manifest import canonical_manifest

    ca = canonical_manifest(a)
    cb = canonical_manifest(b)

    snapshot_a = a.get("model", {}).get("snapshotId")
    snapshot_b = b.get("model", {}).get("snapshotId")
    if snapshot_a != snapshot_b:
        print("WARNING: model.snapshotId mismatch — these runs compared across different model snapshots.")
        print(f"  run-a: {snapshot_a}")
        print(f"  run-b: {snapshot_b}")
        print("Results may differ due to model changes, not eval changes.\n")

    diffs = _diff_dicts(ca, cb, "")
    if not diffs:
        print("Manifests are byte-identical (excluding runId, timestamps, artifactPath).")
        sys.exit(0)
    else:
        print(f"Manifests differ ({len(diffs)} field(s)):")
        for d in diffs:
            print(f"  {d}")
        sys.exit(1)


def _diff_dicts(a, b, prefix):
    diffs = []
    all_keys = set(list(_flatten(a, prefix).keys()) + list(_flatten(b, prefix).keys()))
    fa = _flatten(a, prefix)
    fb = _flatten(b, prefix)
    for k in sorted(all_keys):
        va = fa.get(k, "<missing>")
        vb = fb.get(k, "<missing>")
        if va != vb:
            diffs.append(f"{k}: {va!r} -> {vb!r}")
    return diffs


def _flatten(d, prefix=""):
    items = {}
    if isinstance(d, dict):
        for k, v in d.items():
            new_key = f"{prefix}.{k}" if prefix else k
            items.update(_flatten(v, new_key))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            items.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        items[prefix] = d
    return items


def cmd_show(args):
    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    m = manifest
    print(f"Run ID:       {m.get('runId')}")
    print(f"Harness:      {m.get('harnessVersion')}")
    print(f"Started:      {m.get('timestamps', {}).get('startedAt')}")
    print(f"Completed:    {m.get('timestamps', {}).get('completedAt')}")
    model = m.get("model", {})
    print(f"Model:        {model.get('provider')}/{model.get('id')}")
    print(f"  snapshot:   {model.get('snapshotId')}")
    ev = m.get("eval", {})
    print(f"Eval:         {ev.get('name')} v{ev.get('version')}")
    print(f"  codeHash:   {ev.get('codeHash', '')[:32]}...")
    ds = m.get("dataset", {})
    print(f"Dataset:      {ds.get('name')}  ({ds.get('sampleCount')} samples)")
    results = m.get("results", {})
    print(f"Results:      pass_rate={results.get('passRate'):.2%}  errors={results.get('errorCount')}")
    if results.get("scoresByName"):
        print(f"  scores:     {results['scoresByName']}")


def main():
    parser = argparse.ArgumentParser(prog="harness", description="Institute Eval Harness v0")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run an eval from a config file")
    p_run.add_argument("config", help="Path to run config YAML")
    p_run.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    p_run.set_defaults(func=cmd_run)

    p_diff = sub.add_parser("diff", help="Compare two manifest files")
    p_diff.add_argument("manifest_a", help="First manifest.json")
    p_diff.add_argument("manifest_b", help="Second manifest.json")
    p_diff.set_defaults(func=cmd_diff)

    p_show = sub.add_parser("show", help="Show a manifest summary")
    p_show.add_argument("manifest", help="Path to manifest.json")
    p_show.set_defaults(func=cmd_show)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
