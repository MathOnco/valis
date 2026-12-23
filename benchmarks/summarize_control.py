"""Tabulate control-tissue results: python benchmarks/summarize_control.py tag1 tag2 ...

Reads ~/valis-perf/results/control-<tag>-<variant>/{bench_result.json,control_eval.json}.
"""
import glob
import json
import os
import sys

RES = os.path.expanduser("~/valis-perf/results")


def main():
    tags = sys.argv[1:]
    rows = {}
    for t in tags:
        for d in sorted(glob.glob(os.path.join(RES, f"control-{t}-*"))):
            if not os.path.isdir(d):
                continue
            v = os.path.basename(d)[len(f"control-{t}-"):]
            r = {}
            try:
                b = json.load(open(os.path.join(d, "bench_result.json")))
                r.update(total_s=b["total_s"], rigid_D=b["metrics"].get("rigid_D"), nr_D=b["metrics"].get("non_rigid_D"),
                         process_s=b["stages_s"].get("Valis.process_imgs"))
            except Exception:
                r["failed"] = True
            try:
                e = json.load(open(os.path.join(d, "control_eval.json")))["summary"]
                r.update(rig_med=e["rigid"]["median_px_modified_pairs"], rig_max=e["rigid"]["max_px_modified_pairs"],
                         nr_med=e["non_rigid"]["median_px_modified_pairs"], nr_max=e["non_rigid"]["max_px_modified_pairs"])
            except Exception:
                pass
            rows.setdefault(v, {})[t] = r
    cols = ["rig_med", "rig_max", "nr_med", "nr_max", "rigid_D", "nr_D", "total_s", "process_s"]
    print("variant".ljust(18) + "".join(f"{t}:{c}".rjust(16) for t in tags for c in cols))
    for v, d in rows.items():
        line = v.ljust(18)
        for t in tags:
            r = d.get(t, {})
            for c in cols:
                x = r.get(c)
                line += (f"{x:.1f}" if isinstance(x, (int, float)) else ("FAIL" if r.get("failed") else "-")).rjust(16)
        print(line)


if __name__ == "__main__":
    main()
