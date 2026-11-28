"""Profile FER2013 splits and draw a reproducible class-stratified gallery."""
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np

def profile(cache,out):
    makeup=[5,4,5,5,4,4,5]
    sets={}
    result={"splits":{},"pairs":{}}
    with np.load(cache) as z:
        for j,key in enumerate(["train","valid","test"]):
            x,y=z["x_"+key],z["y_"+key]
            avg=x.mean((1,2));sd=x.std((1,2))
            freq=Counter()
            labels=defaultdict(set)
            for img,k in zip(x,y):
                h=hashlib.sha256(img.tobytes()).digest()
                freq[h]+=1
                labels[h].add(int(k))
            sets[key]=(freq,labels)
            rng=np.random.default_rng(1201+j)
            ids=np.concatenate([rng.choice(np.flatnonzero(y==k),n,replace=False) for k,n in enumerate(makeup)])
            rng.shuffle(ids)
            result["splits"][key]=dict(counts=np.bincount(y,minlength=7).tolist(),n=len(x),
                gallery=ids.tolist(), intensity_percentiles=np.percentile(avg,[10,50,90]).tolist(),
                contrast_percentiles=np.percentile(sd,[10,50,90]).tolist(),
                constant=int((sd==0).sum()),unique=len(freq),duplicate_extra=len(x)-len(freq),
                conflicting_groups=sum(len(v)>1 for v in labels.values()))
        for left,right in [("train","valid"),("train","test"),("valid","test")]:
            f,l=sets[left];h,m=sets[right]
            common=l.keys() & m.keys()
            result["pairs"][left+"_"+right]=dict(common_patterns=len(common),
                right_rows=sum(h[k] for k in common),different_labels=sum(len(l[k]|m[k])>1 for k in common))
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();profile(a.cache,a.out)

