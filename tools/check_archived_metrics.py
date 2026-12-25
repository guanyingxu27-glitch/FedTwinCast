import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compare(name, d, ref):
    def check(value, target, field, tolerance=0):
        a, b = np.asarray(value), np.asarray(target)
        if not a.size or a.shape != b.shape or not np.allclose(a, b, atol=tolerance, rtol=0):
            raise ValueError(f"{field}: observed {a.tolist()}, archived {b.tolist()}")

    if name == "exact_sources":
        check(len(d), 36, "source count")
        check(d.candidates.sum(skipna=False), ref["candidates"], "candidate count")
    elif name == "life_total":
        check(d.set_index("arm").loc["original", "all_better"], ref["original"], "improvements")
    elif name == "window_mix":
        both = d.loc[d.scope.eq("both")]
        check(both.cases.sum(skipna=False), ref["both"], "shared cases")
        check(both.loc[both.deadline.eq(30), "cases"].sum(skipna=False), ref["both_at_30"], "30 ms")
    elif name == "opportunity_total":
        tab = d.set_index("method")
        if not tab.index.is_unique:
            raise ValueError("duplicate methods")
        check(len(tab), len(ref), "methods")
        for m, value in ref.items():
            check(tab.loc[m, ["helped", "hurt"]].to_numpy(dtype=float), value, m)
    elif name == "tail_summary":
        early = d.query("panel=='cell' and model=='q15' and deadline==30 and version==24")
        matrix = early.pivot(index="method", columns="task", values="accuracy")
        for m, value in ref["accuracy_percent"].items():
            check(matrix.loc[m, ref["tasks"]], value, m, 0.0005)
        late = d.query("panel=='original' and model=='all' and task=='all' and method=='fedtwincast' and version==360 and deadline==-1")
        for field, value in ref["original_360"].items():
            check(late[field], [value], field)
    elif name == "noack_audit":
        check(len(d), 108, "runs")
        for field in ("ack", "state_equal", "matched_checks", "protected"):
            check(d[field], np.repeat(ref[field], len(d)), field)
        for method, number in ref["more"].items():
            check(d.loc[d.method.eq(method), "more"], np.repeat(number, 36), method)
    else:
        raise ValueError(name)


def main():
    refs = json.loads(Path(__file__).with_name("archived_metrics.json").read_bytes())
    refs.pop("scope")
    parser = argparse.ArgumentParser(description="Compare already generated review tables to historical values")
    parser.add_argument("tables", type=Path)
    parser.add_argument("--only", nargs="+", choices=sorted(refs))
    args = parser.parse_args()
    failed = []
    for name in args.only or sorted(refs):
        try:
            data = pd.read_csv(args.tables / (name + ".csv"))
            compare(name, data, refs[name])
        except Exception as exc:
            failed.append(name)
            print(name, "DIFFERENCE OR MISSING DATA", str(exc), file=sys.stderr)
        else:
            print(name, "MATCH")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
