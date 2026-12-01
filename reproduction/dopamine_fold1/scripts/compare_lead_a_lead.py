"""Compare two eval CSVs lead-a-lead for given agents. Output JSON under --output."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

def load(path, agent):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("agent") == agent:
                rows.append(r)
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--canonical_csv", required=True)
    p.add_argument("--candidate_csv", required=True)
    p.add_argument("--canonical_agent", required=True)
    p.add_argument("--candidate_agent", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    a = load(args.canonical_csv, args.canonical_agent)
    b = load(args.candidate_csv, args.candidate_agent)
    n = min(len(a), len(b))
    diffs = []
    success_a = success_b = 0
    keys = ["smiles", "final_smiles", "success", "n_steps", "final_logp", "final_qed", "final_tanimoto", "final_sa"]
    for i in range(n):
        ra, rb = a[i], b[i]
        if str(ra.get("success","")).lower() in ("true","1"):
            success_a += 1
        if str(rb.get("success","")).lower() in ("true","1"):
            success_b += 1
        row_diff = {}
        for k in keys:
            va, vb = ra.get(k, ""), rb.get(k, "")
            if k in ("final_logp","final_qed","final_tanimoto","final_sa"):
                try:
                    if abs(float(va) - float(vb)) > 1e-6:
                        row_diff[k] = {"a": va, "b": vb}
                except Exception:
                    if va != vb:
                        row_diff[k] = {"a": va, "b": vb}
            else:
                if str(va) != str(vb):
                    row_diff[k] = {"a": va, "b": vb}
        if row_diff:
            diffs.append({"i": i, "smiles": ra.get("smiles"), "diff": row_diff})

    if len(a) != len(b):
        status = "DIVERGENT"
    elif not diffs:
        status = "EXACT"
    else:
        # numeric float-only diffs within tolerance already filtered; remaining = divergent
        # if only float-ish tiny leftovers already handled — any remaining is DIVERGENT
        # allow NUMERICALLY CONSISTENT if only property floats differ slightly but success/smiles match
        only_float = all(
            set(d["diff"].keys()).issubset({"final_logp","final_qed","final_tanimoto","final_sa","elapsed_seconds"})
            and str(a[d["i"]].get("success")) == str(b[d["i"]].get("success"))
            and a[d["i"]].get("final_smiles") == b[d["i"]].get("final_smiles")
            and a[d["i"]].get("n_steps") == b[d["i"]].get("n_steps")
            for d in diffs
        )
        status = "NUMERICALLY CONSISTENT" if only_float else "DIVERGENT"

    out = {
        "label": args.label,
        "n": n,
        "n_canonical": len(a),
        "n_candidate": len(b),
        "success_a": success_a,
        "success_b": success_b,
        "n_diff_rows": len(diffs),
        "diffs_sample": diffs[:10],
        "status": status,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
