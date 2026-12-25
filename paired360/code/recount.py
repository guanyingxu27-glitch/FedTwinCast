import argparse
import collections
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "code/protocol.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def validate(condition, field):
    if not condition:
        raise ValueError(field)


def read_reference():
    with (ROOT / "reference/record_digests.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(s["model"], s["task"], int(s["seed"]), int(s["panel"])): s for s in rows}
    validate(len(index) == len(rows), "duplicate reference")
    return index


def expected(spec):
    return set(itertools.product(spec["models"], spec["tasks"], spec["seeds"], range(spec["links"])))


def check_inputs():
    from install import validate_actions
    pins = json.loads((ROOT / "reference/manifest.json").read_bytes())
    validate(sha(PROTOCOL.read_bytes()) == pins["protocol"], "protocol")
    cfg = json.loads(PROTOCOL.read_bytes())
    ref = read_reference()
    validate(expected(cfg) == set(ref), "reference coverage")
    state = ROOT / "binding.json"
    binding = json.loads(state.read_bytes()) if state.exists() else pins["historical"]
    mode = binding.get("mode", "archived")
    validate(mode in ("archived", "fresh"), "selection mode")
    if mode == "archived":
        validate(binding["actions"] == pins["historical"]["actions"], "historical actions")
    for size in cfg["models"]:
        path = ROOT / "sealed" / (size + "_actions.npz")
        validate_actions(path, cfg, binding, size)
        with np.load(path, allow_pickle=False) as data:
            for key, row in ref.items():
                model, task, seed, panel = key
                if size == model:
                    h = data[f"{task}_{seed}_{panel:02d}_hash"]
                    validate(h[7].tobytes().hex() == row["labels"], "label digest")
                    if mode == "archived":
                        validate(h[0].tobytes().hex() == row["source"], "source mismatch")
    validate(sha((ROOT / "sealed/table4_sealed.npz").read_bytes()) == pins["short"], "short replay")
    return len(ref), mode


def measure(path, key, config):
    size, task, seed, panel = key
    rec = json.loads(path.with_suffix(".json").read_bytes())
    validate((rec["size"], rec["task"], rec["seed"], rec["panel"]) == key, "receipt identity")
    validate(rec["sha"] == sha(path.read_bytes()), "receipt digest")
    validate(rec["plan"] == sha(PROTOCOL.read_bytes()), "protocol digest")
    with np.load(path, allow_pickle=False) as d:
        loss, pred, y, ce, same, who = (d[n] for n in ("loss", "pred", "y", "ce", "eq", "who"))
    T, N = config["rounds"], config["clients"]
    validate(loss.shape == ce.shape == (T, 4, N), "client metrics")
    validate(np.isfinite(loss).all() and np.isfinite(ce).all(), "nonfinite values")
    validate(pred.shape == (T, 4, y.size) and y.ndim == 1 and who.shape == y.shape, "predictions")
    validate(same.shape == (T, 2, N) and np.array_equal(np.unique(who), np.arange(N)), "clients")
    validate((loss[:13, :3] == loss[:13, :1]).all() and (pred[:13, :3] == pred[:13, :1]).all(), "inactive period")
    validate(y.dtype == pred.dtype == who.dtype == np.uint8, "class and client indices")
    validate(pred.max() <= y.max() and np.ptp(np.bincount(who)) <= 1, "class or assignment range")
    validate(same.dtype == np.bool_ and min(loss.min(), ce.min()) >= 0, "metric range")
    mode = rec.get("selection_mode", "archived")
    validate(mode in ("archived", "fresh"), "selection mode")
    validate(rec["mode"] == "archive_checked", "packet checks")
    single, joint = (loss[13:, ix] - loss[13:, 0] for ix in (1, 2))
    s, j = pred[:, 1] == y, pred[:, 2] == y
    counts = dict(runs=1, active=single.size, single_harm=int((single > 0).sum()),
                  joint_harm=int((joint > 0).sum()), single_gain=int((single < 0).sum()),
                  joint_gain=int((joint < 0).sum()), shared_gain=int(((joint < 0) & (single < 0)).sum()),
                  queries=j.size, corrected=int((j & ~s).sum()), introduced=int((~j & s).sum()))
    digests = {n: sha(np.ascontiguousarray(v).tobytes()) for n, v in
               [("metric", loss), ("predict", pred), ("ce", ce), ("same", same), ("labels", y), ("assignment", who)]}
    digests.update(local_wire=rec["wirelp"], source=rec["source"])
    return counts, digests, mode


def audit(roots, compare):
    cfg = json.loads(PROTOCOL.read_bytes())
    keys = expected(cfg)
    references = read_reference() if compare else {}
    if compare:
        validate(keys == set(references), "reference coverage")
    seals = {}
    for origin in roots:
        directory = origin.parent
        if not (directory / "binding.json").is_file():
            directory = ROOT
        state = directory / "binding.json"
        pins = json.loads((ROOT / "reference/manifest.json").read_bytes())
        binding = json.loads(state.read_bytes()) if state.exists() else pins["historical"]
        mode = binding.get("mode", "archived")
        for size in cfg["models"]:
            path = directory / "sealed" / (size + "_actions.npz")
            if not path.exists() and not (origin / size).is_dir():
                continue
            expected_hash = (pins["historical"] if mode == "archived" else binding)["actions"][size]
            validate(sha(path.read_bytes()) == expected_hash, "action file changed")
            with np.load(path, allow_pickle=False) as actions:
                for key in keys:
                    model, task, seed, panel = key
                    if model == size:
                        h = actions[f"{task}_{seed}_{panel:02d}_hash"]
                        seals[origin, key] = (expected_hash, mode, h[0].tobytes().hex(), h[7].tobytes().hex())
    problems, changes, totals = [], [], collections.Counter()
    modes = set()
    for key in sorted(keys):
        size, task, seed, panel = key
        item = Path(size) / task / f"s{seed}_p{panel:02d}.npz"
        paths = [p / item for p in roots if (p/item).is_file()]
        try:
            validate(len(paths) == 1, "missing or duplicate result")
            counts, digests, mode = measure(paths[0], key, cfg)
            origin = paths[0].parents[2]
            rec = json.loads(paths[0].with_suffix(".json").read_bytes())
            validate((rec["sealed"], mode, digests["source"], digests["labels"]) == seals[origin, key],
                     "selection, source or labels differ from the action file")
            modes.add(mode)
            totals.update(counts)
            if compare:
                for field, value in digests.items():
                    if mode == "fresh" and field == "source":
                        continue
                    if value != references[key][field]:
                        changes.append([str(item), field])
        except Exception as e:
            problems.append([str(item), type(e).__name__, str(e)])
    complete = totals["runs"] == len(keys) and len(modes) == 1 and not problems
    result = dict(expected=len(keys), complete=complete, observed=totals["runs"], modes=sorted(modes),
                  errors=problems, reference_checked=compare, digest_differences=changes)
    if complete:
        result["metrics"] = dict(totals)
    return result


def main():
    ap = argparse.ArgumentParser(description="Check inputs or independently recount paired outcomes")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--inputs", action="store_true")
    group.add_argument("--results", type=Path, nargs="+")
    ap.add_argument("--compare-archive", action="store_true")
    args = ap.parse_args()
    if args.inputs:
        if args.compare_archive:
            ap.error("Use --compare-archive with --results")
        checked, mode = check_inputs()
        print(json.dumps(dict(inputs_checked=checked, selection_mode=mode, predictions_checked=False)))
        return 0
    report = audit(args.results, args.compare_archive)
    print(json.dumps(report, indent=2))
    if not report["complete"]:
        return 2
    return int(bool(report["digest_differences"]))


if __name__ == "__main__":
    sys.exit(main())
