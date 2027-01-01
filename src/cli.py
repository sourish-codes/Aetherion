import argparse,json
from pathlib import Path
from native import Native
from benchmark import LABS,run,device_info

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--lab",choices=list(LABS)+["all"],default="all")
    p.add_argument("--size",choices=["small","medium","large"],default="medium")
    p.add_argument("--repeats",type=int,default=15)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    n=Native()
    try: results=[run(n,lab,args.size,args.repeats) for lab in LABS if args.lab in ("all",lab)]
    finally:n.close()
    data={"device":device_info(),"experiments":results}
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(data,indent=2))
    print(json.dumps({"device":data["device"],"summary":[{"lab":r["lab"],"verified":r["verified"],"results":[{k:v for k,v in a.items() if k!="samples_ms"} for a in r["results"]]} for r in results]},indent=2))
    return 0 if all(r["verified"] for r in results) else 1
if __name__=="__main__":raise SystemExit(main())
