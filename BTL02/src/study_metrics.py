"""Replay all validation checkpoints and measure diagnostics of the frozen final model."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from extended import load_model,read
from train import evaluate,metrics,batch_inputs,write_json
from overlap import audit

@torch.inference_mode()
def analyze(cache,root,scratch):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    ext=root/"extended"
    base=read(root/"results/runs.json")
    newer=read(ext/"results/runs.json")
    chosen=read(ext/"results/selection.json")
    output=ext/"results"
    result={"validation":{}}
    with np.load(cache) as z:
        x,y=torch.from_numpy(z["x_valid"]),torch.from_numpy(z["y_valid"])
        for folder,runs in [(root,base),(ext,newer)]:
            for r in runs:
                net=load_model(folder/"checkpoints"/(r["run"]+".pt"))
                val,_,_=evaluate(net,x,y)
                np.testing.assert_allclose(val["macro_f1"],r["val_f1"],atol=1e-8)
                result["validation"][r["run"]]=val
        run=chosen["run"]
        source=root if chosen["config"]=="C" else ext
        net=load_model(source/"checkpoints"/(run+".pt"))
        sample_id=read(output/"data_profile.json")["splits"]["valid"]["gallery"][0]
        sample=batch_inputs(x[sample_id:sample_id+1])
        feature=sample
        arrays={"sample":x[sample_id].numpy()}
        for i,block in enumerate(net.blocks,1):
            feature=block(feature)
            arrays["block"+str(i)]=feature[0].numpy()
        layer_name,last_conv=[(k,m) for k,m in net.named_modules() if isinstance(m,nn.Conv2d)][-1]
        arrays["filters"]=last_conv.weight.detach().numpy()
        result["layers"]={"last_conv":layer_name,"weight_shape":list(last_conv.weight.shape),
                          "feature_shapes":[list(arrays["block"+str(i)].shape) for i in range(1,len(net.blocks)+1)],
                          "valid_id":int(sample_id),"valid_label":int(y[sample_id])}
        xt,yt=torch.from_numpy(z["x_test"]),z["y_test"]
        logits=torch.cat([net(batch_inputs(batch)) for batch in xt.split(256)])
        prob=logits.softmax(1).numpy()
        pred=prob.argmax(1);conf=prob.max(1);hit=pred==yt
        actual=read(output/"test.json")
        assert int(hit.sum())==actual["correct"]
        result["calibration"]=[]
        for k in range(10):
            mask=(conf>=k/10)&((conf<(k+1)/10) if k<9 else conf<=1)
            n=int(mask.sum())
            result["calibration"].append(dict(low=k/10,high=(k+1)/10,n=n,
                confidence=float(conf[mask].mean()) if n else None,accuracy=float(hit[mask].mean()) if n else None))
        result["ece"]=sum(r["n"]*abs(r["confidence"]-r["accuracy"]) for r in result["calibration"] if r["n"])/len(yt)
        result["brier"]=float(((prob-np.eye(7)[yt])**2).sum(1).mean())
        result["examples"]={}
        for mode,success in [("correct",True),("wrong",False)]:
            result["examples"][mode]=[]
            for k in range(7):
                ids=np.flatnonzero((yt==k)&(hit==success))[:3]
                result["examples"][mode].append([dict(idx=int(i),label=k,pred=int(pred[i]),conf=float(conf[i])) for i in ids])
        with (root/"results/test_predictions.csv").open() as f:
            old=np.array([int(row["prediction"]) for row in csv.DictReader(f)])
        result["paired"]={"both_correct":int((hit&(old==yt)).sum()),"only_final":int((hit&(old!=yt)).sum()),
                          "only_control":int((~hit&(old==yt)).sum()),"both_wrong":int((~hit&(old!=yt)).sum())}
        rng=np.random.default_rng(2026)
        boot=[]
        for _ in range(1000):
            ids=rng.integers(0,len(yt),len(yt))
            a,b=metrics(yt[ids],pred[ids]),metrics(yt[ids],old[ids])
            boot.append([a["accuracy"],a["macro_f1"],a["accuracy"]-b["accuracy"],a["macro_f1"]-b["macro_f1"]])
        result["intervals"]=np.percentile(boot,[2.5,97.5],axis=0).T.tolist()
        result["overlap"]=audit(cache,output/"test_predictions.csv")
        scratch.parent.mkdir(parents=True,exist_ok=True)
        np.savez(scratch,**arrays)
    write_json(output/"diagnostics.json",result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("cache",type=Path);p.add_argument("root",type=Path)
    p.add_argument("scratch",type=Path);a=p.parse_args();analyze(a.cache,a.root,a.scratch)

