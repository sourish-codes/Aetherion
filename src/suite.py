"""Repeat independent per-lab measurements and record the distribution of medians."""
import argparse
import json
import statistics
from pathlib import Path
from datetime import datetime, timezone
from benchmark import LABS, SIZES, run, device_info
from native import Native

def suite(sizes, repeats, trials):
    if type(trials) is not int or not 2 <= trials <= 5:
        raise ValueError("Independent trials must be between 2 and 5.")
    native = Native()
    rows = []
    try:
        for size in sizes:
            for lab in LABS:
                runs = [run(native, lab, size, repeats) for _ in range(trials)]
                variants = []
                for i, variant in enumerate(runs[0]["results"]):
                    medians = [r["results"][i]["median_ms"] for r in runs]
                    variants.append({"variant":variant["variant"], "trial_medians_ms":medians,
                                     "median_of_medians_ms":statistics.median(medians),
                                     "range_ms":[min(medians),max(medians)]})
                rows.append({"lab":lab,"size":size,"variants":variants,
                             "verified":all(r["verified"] for r in runs),"runs":runs})
    finally:
        native.close()
    return {"device":device_info(),"trials":trials,"repeats":repeats,
            "created":datetime.now(timezone.utc).isoformat(),"experiments":rows,
            "verified":all(r["verified"] for r in rows)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=[*SIZES,"all"], default="all")
    p.add_argument("--trials",type=int,default=3,choices=range(2,6))
    p.add_argument("--repeats",type=int,default=10,choices=range(5,41))
    p.add_argument("--output",type=Path,default=Path("reports/repeatability.json"))
    a=p.parse_args()
    data=suite(list(SIZES) if a.size=="all" else [a.size],a.repeats,a.trials)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print(f"{len(data['experiments'])} lab/size groups, {a.trials} trials each; all verified: {data['verified']}")
    raise SystemExit(0 if data["verified"] else 1)
