# AI-generated benchmark-data preparation. Selection is independent of model errors.
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
from sketch_depth.manifests import load_version, save_version
from sketch_depth.source import catalog, fetch_object, prepare_object, RECIPE

ROOT=Path("data")
NAME="pilot250-eval-v1"
VIEWS="00000;00003;00001;00002"


def prepare(row):
    row={**row,"views":VIEWS,"split":"test","notes":""}
    for attempt in range(3):
        try:
            fetch_object(ROOT,row)
            index=prepare_object(ROOT,row)
            failed={k:v for k,v in index["pair_checks"].items() if not v["passes"]}
            if failed:
                row["split"]="excluded"
                row["notes"]="Geometry/overlap QC failed: " + ",".join(failed)
            return row,{"object_id":row["object_id"],"status":row["split"],"pair_checks":index["pair_checks"]}
        except Exception as e:
            if attempt==2:
                row["split"]="excluded"
                row["notes"]=f"Preparation failed: {type(e).__name__}: {str(e)[:300]}"
                return row,{"object_id":row["object_id"],"status":"excluded","error":row["notes"]}
            time.sleep(2*(attempt+1))


def main():
    cv2.setNumThreads(1)
    dest=ROOT/"datasets"/NAME
    if dest.exists():
        rows,_=load_version(dest)
        print("Already frozen",len([r for r in rows if r['split']=='test']),flush=True)
        return
    previous,_=load_version(ROOT/"datasets/pilot20-overfit-v1")
    existing={r["object_id"] for r in previous}
    eligible=sorted((r for r in catalog(ROOT) if "Poor-quality" not in r['category'].split(';') and r['object_id'] not in existing),key=lambda r:r['object_id'])
    random.Random(42).shuffle(eligible)
    candidates=previous+eligible
    work=ROOT/"pilot250-preparation"
    work.mkdir(parents=True,exist_ok=True)
    (work/"plan.json").write_text(json.dumps({"target":250,"seed":42,"views":VIEWS,"order":"previous 20 first, then seeded shuffle; accept in candidate order", "candidate_ids":[r['object_id'] for r in candidates[:1000]]},indent=2))
    results=[]; audit=[]; selected=0
    # Fixed candidate order: completion timing cannot change sample membership.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,len(candidates),4):
            chunk=candidates[offset:offset+4]
            for row,record in pool.map(prepare,chunk):
                if row['split']=='test' and selected>=250:
                    row['split']='excluded'; row['notes']='Prepared reserve outside first 250 QC-passing objects'
                    record['status']='reserve'
                elif row['split']=='test':
                    selected+=1
                results.append(row);audit.append(record)
                (work/"progress.json").write_text(json.dumps({"selected":selected,"attempted":len(results),"audit":audit},indent=2))
                print(f"Selected {selected}/250; attempted {len(results)}; {row['object_id']} {record['status']}",flush=True)
            if selected>=250: break
    metadata={"category":"Daily-Used","quality_filter":"exclude Poor-quality and failed download/depth/pair-overlap QC","sketch_recipe":RECIPE,
              "view_prefix_order":[0,3,1,2],"previous_pilot_objects_retained":sum(r['object_id'] in existing and r['split']=='test' for r in results),
              "selection":"previous pilot first, then seed-42 shuffled canonical object IDs; first 250 passing preparation; no model-based exclusions",
              "purpose_note":"Evaluation-only pilot, not a final independent test set"}
    save_version(ROOT/"datasets",NAME,results,seed=42,purpose="pilot",metadata=metadata)
    print("FROZEN",dest,"test",selected,"excluded",len(results)-selected,flush=True)


if __name__=='__main__':main()
