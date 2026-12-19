"""Protocol v1.0. No model or training-set access needed."""
import hashlib
import json
from collections import defaultdict, Counter, deque
from pathlib import Path
from math import ceil, isfinite

CFG = json.loads((Path(__file__).resolve().parents[1]/"protocol.json").read_text(encoding="utf-8-sig"))
def order(*values):
    return hashlib.sha256("|".join(map(str, (CFG["split_seed"], *values))).encode()).digest()

def validation_days(days):
    days = sorted(set(days), key=order)
    if len(days) < 2:
        raise ValueError("Need at least two UFPR dates")
    return set(days[:ceil(len(days)/5)])

def sample_frames(frames, target):
    """Frame dicts contain n valid places and the five group/order fields."""
    groups = defaultdict(list)
    for f in frames:
        if f["n"] > 0:
            groups[f["camera_id"],f["weather"],f["day"]].append(f)
    queues = defaultdict(deque)
    for g in sorted(groups, key=lambda group: order(*group)):
        frames_in_group = sorted(groups[g], key=lambda f: order(
            f["source"], f["camera_id"], f["day"], f["frame_id"]))
        queues[g[0]].append(deque(frames_in_group))
    chosen, count = [], 0
    while any(queues.values()):
        for camera in sorted(queues):
            if not queues[camera]:
                continue
            q = queues[camera].popleft()
            f = q.popleft()
            chosen.append(f)
            count += f["n"]
            if q:
                queues[camera].append(q)
        if count >= target:
            break
    return chosen

def audit_manifest(rows):
    counts, ids, frames, days, cameras = defaultdict(Counter), set(), {}, {}, defaultdict(set)
    for row in rows:
        s, cam, day, split = (row[k] for k in ("source","camera_id","day","split"))
        y = str(row["label"])
        if y not in ("0","1"):
            raise ValueError("Invalid label")
        frame = (s,cam,day,row["frame_id"])
        if frames.setdefault(frame,split) != split:
            raise ValueError("Frame leakage")
        uid = (*frame,row["space_id"])
        if uid in ids:
            raise ValueError("Duplicate observation")
        ids.add(uid)
        if split in ("train","val"):
            if s!="PKLot" or cam not in ("UFPR04","UFPR05") or days.setdefault(day,split)!=split:
                raise ValueError("UFPR split violation")
        elif split=="test":
            if s!="PKLot" or cam!="PUC":
                raise ValueError("Expected PUC")
        elif split=="external":
            if s!="CNR-EXT" or cam not in {f"{i:02}" for i in range(1,10)}:
                raise ValueError("Expected CNR-EXT")
        elif (split,s)!=("external_author","author"):
            raise ValueError("Unexpected split")
        cameras[split].add(cam)
        counts[split][y]+=1
    for split in ("train","val","test","external"):
        if len(counts[split])!=2:
            raise ValueError(f"{split} missing or single-class")
    if len(cameras["external"])!=9 or any(len(cameras[k])!=2 for k in ("train","val")):
        raise ValueError("Camera missing")
    return dict(counts)

def macro_f1(labels, probs, threshold):
    if not labels or len(labels)!=len(probs):
        raise ValueError("Invalid lengths")
    cm = [[0,0],[0,0]]
    for y,p in zip(labels,probs):
        if y not in (0,1) or not isfinite(p) or not 0<=p<=1:
            raise ValueError("Invalid label or probability")
        cm[y][int(p>=threshold)] += 1
    return sum(a/max(1,2*a+cm[1][0]+cm[0][1]) for a in (cm[0][0],cm[1][1]))

def validation_threshold(labels, probs):
    if set(labels)!={0,1}:
        raise ValueError("Validation needs both classes")
    lo,hi,step=CFG["threshold_percent"]
    return max(range(lo,hi+1,step),key=lambda t:(
        macro_f1(labels,probs,t/100),-abs(t-50),-t))/100
