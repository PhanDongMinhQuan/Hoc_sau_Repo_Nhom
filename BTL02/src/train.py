"""Train A–D, confirm two finalists, freeze selection before evaluating PrivateTest.

Phân công nhiệm vụ:
Phan Đồng Minh Quân (60%) — thiết kế, huấn luyện và đánh giá mô hình, phụ trách báo cáo.
Võ Minh Tiến (40%) — khảo sát và tiền xử lý dữ liệu, kiểm định độ ổn định, trực quan hóa và xây dựng notebook demo.
"""
import argparse
import csv
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from data import LABELS
from model import EmotionCNN, build_model

CONFIGS = {"A": (2, False), "B": (2, True), "C": (3, False), "D": (3, True)}
BATCH = 256
SEEDS = (38, 53)

def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def metrics(targets, predictions):
    cm = np.bincount(7 * targets + predictions, minlength=49).reshape(7, 7)
    hits = cm.diagonal()
    recall = hits / np.maximum(cm.sum(1), 1)
    precision = hits / np.maximum(cm.sum(0), 1)
    f1 = 2 * hits / np.maximum(cm.sum(1) + cm.sum(0), 1)
    return dict(accuracy=float(hits.sum()/cm.sum()), macro_f1=float(f1.mean()),
                recall=recall.tolist(), precision=precision.tolist(), f1=f1.tolist(),
                correct=int(hits.sum()), n=int(cm.sum()), confusion=cm.tolist())

def batch_inputs(images):
    return images.unsqueeze(1).float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    logits = torch.cat([model(batch_inputs(batch)) for batch in x.split(BATCH)])
    scores = logits.softmax(1)
    confidence, pred = scores.max(1)
    result = metrics(y.numpy(), pred.numpy())
    result["loss"] = float(nn.functional.cross_entropy(logits, y))
    return result, pred.numpy(), confidence.numpy()

def train_one(name, seed, train, valid, epochs, out, settings=None):
    options = settings or {}
    depth, flip = CONFIGS.get(name, (3, False))
    run_id = f"{name}_{seed}"
    torch.manual_seed(seed)
    net = build_model(depth, options).to(memory_format=torch.channels_last)
    if options.get("optimizer") == "sgd":
        optimizer = torch.optim.SGD(net.parameters(),lr=0.04,momentum=0.9,weight_decay=0.0001)
    else:
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    shuffle = torch.Generator().manual_seed(seed + 1000)
    augment = torch.Generator().manual_seed(seed + 2000)
    x, y = train
    weights = None
    if options.get("weighted"):
        weights = torch.bincount(y,minlength=7).float().rsqrt()
        weights /= weights.mean()
    start = time.perf_counter()
    best = -1
    with (out/"logs"/f"{run_id}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch","lr","train_loss","train_accuracy","valid_loss","valid_accuracy","valid_macro_f1","seconds","utc_end"])
        for epoch in range(1, epochs + 1):
            net.train()
            loss_sum, hits = 0., 0
            tick = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            for idx in torch.randperm(len(x), generator=shuffle).split(BATCH):
                batch, targets = batch_inputs(x[idx]), y[idx]
                if flip:
                    mask = torch.rand(len(idx), generator=augment) < 0.5
                    batch[mask] = batch[mask].flip(-1)
                if options.get("translate"):
                    # One independently sampled (dy,dx) per image; reflected padding.
                    offsets = torch.randint(0,7,(len(idx),2),generator=augment)
                    padded = nn.functional.pad(batch,(3,3,3,3),mode="reflect")[:,0]
                    axis = torch.arange(48)
                    batch = padded[torch.arange(len(idx))[:,None,None],
                                   offsets[:,0,None,None]+axis[None,:,None],
                                   offsets[:,1,None,None]+axis[None,None,:]].unsqueeze(1)
                    batch = batch.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                logits = net(batch)
                loss = nn.functional.cross_entropy(logits, targets, weight=weights)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(idx)
                hits += (logits.argmax(1) == targets).sum().item()
            val, _, _ = evaluate(net, *valid)
            dt = time.perf_counter() - tick
            writer.writerow([epoch,lr,loss_sum/len(x),hits/len(x),val["loss"],val["accuracy"],val["macro_f1"],dt,datetime.now(timezone.utc).isoformat()])
            handle.flush()
            if val["macro_f1"] > best:
                best = val["macro_f1"]
                row = dict(run=run_id, config=name, seed=seed, depth=depth, flip=flip,
                           epoch=epoch, val_acc=val["accuracy"], val_f1=best,
                           parameters=sum(p.numel() for p in net.parameters()))
                torch.save(dict(depth=depth, labels=LABELS, state=net.state_dict(), options=options), out/"checkpoints"/f"{run_id}.pt")
            schedule.step()
            print(f"{run_id} {epoch}/{epochs} valid F1 {val['macro_f1']:.4f} time {dt:.1f}s", flush=True)
    row["seconds"] = time.perf_counter()-start
    return row

def run(cache, out, epochs, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    for folder in ("logs","checkpoints","results"):
        (out/folder).mkdir(exist_ok=True)
    with np.load(cache, allow_pickle=False) as archive:
        def split(key):
            return torch.from_numpy(archive[f"x_{key}"]), torch.from_numpy(archive[f"y_{key}"])
        train, valid = split("train"), split("valid")
        meta = dict(source_sha256=str(archive["source_sha256"]), epochs=epochs, batch=BATCH,
                    threads=threads, torch=str(torch.__version__), numpy=np.__version__,
                    python=platform.python_version(), cpu=platform.processor(), seeds=SEEDS,
                    train_counts=np.bincount(train[1].numpy(),minlength=7).tolist(),
                    valid_counts=np.bincount(valid[1].numpy(),minlength=7).tolist(),
                    start_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/"results"/"protocol.json",meta)
        runs = []
        def fit(name, seed):
            row = train_one(name,seed,train,valid,epochs,out)
            runs.append(row)
            write_json(out/"results"/"runs.json",runs)
        for name in CONFIGS:
            fit(name,SEEDS[0])
        finalists = [r["config"] for r in sorted(runs,key=lambda r: -r["val_f1"])[:2]]
        for name in finalists:
            fit(name,SEEDS[1])
        means = {name:float(np.mean([r["val_f1"] for r in runs if r["config"]==name])) for name in finalists}
        winner = max(finalists,key=means.get)
        representative = f"{winner}_{SEEDS[0]}"
        selected = dict(finalists=finalists,mean_valid_f1=means,config=winner,run=representative,
                        frozen_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/"results"/"selection.json",selected)
        checkpoint = torch.load(out/"checkpoints"/f"{representative}.pt",weights_only=True)
        model = EmotionCNN(checkpoint["depth"]).to(memory_format=torch.channels_last)
        model.load_state_dict(checkpoint["state"])
        test = split("test")
        result,pred,confidence = evaluate(model,*test)
        result.update(run=representative, evaluated_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/"results"/"test.json",result)
        with (out/"results"/"test_predictions.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=csv.writer(handle)
            writer.writerow(["private_index","label","prediction","confidence"])
            writer.writerows(zip(range(len(pred)),test[1].tolist(),pred.tolist(),confidence.tolist()))
        print(selected,result["accuracy"],result["macro_f1"],flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("--out",type=Path,required=True,help="Use a fresh folder to preserve prior results")
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--threads",type=int,default=6)
    args=parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    if (args.out/"results"/"protocol.json").exists():
        parser.error("Output folder already contains a run. Choose a new --out path.")
    run(args.cache,args.out,args.epochs,args.threads)

