"""Classify an already cropped face. Accepts common image formats through Pillow."""
import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps
import torch
from extended import load_model
from data import LABELS

def predict(checkpoint, image):
    net=load_model(checkpoint)
    with Image.open(image) as source:
        gray=ImageOps.exif_transpose(source).convert("L").resize((48,48),Image.Resampling.BILINEAR)
        x=torch.from_numpy(np.asarray(gray).copy()).reshape(1,1,48,48).float()/127.5-1
    with torch.inference_mode():
        scores=net(x).softmax(1)[0]
    return {LABELS[i]:round(float(scores[i]),6) for i in scores.argsort(descending=True)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    if args.checkpoint is None:
        selected=json.loads((root/"extended"/"results"/"selection.json").read_text())
        source=root if selected["config"]=="C" else root/"extended"
        args.checkpoint=source/"checkpoints"/(selected["run"]+".pt")
    print(json.dumps(predict(args.checkpoint,args.image),indent=2))

