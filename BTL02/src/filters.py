"""Extract the final Conv2d weights from a trained checkpoint."""
import argparse
import numpy as np
import torch
from extended import load_model

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args=parser.parse_args()
    model = load_model(args.checkpoint)
    last_conv = [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)][-1]
    np.save(args.output, last_conv.weight.detach().numpy())

