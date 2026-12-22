"""Run only on training host; the web service never imports torch or pickle."""
import argparse, hashlib
from pathlib import Path
import numpy as np
import torch
from model import expected_shapes,load_weights

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint"); parser.add_argument("output")
    args=parser.parse_args()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if ck.get("size")!="lumina": raise ValueError("Expected own Lumina checkpoint")
    weights=ck["weights"]
    if set(weights)!=set(expected_shapes()): raise ValueError("Invalid tensor names")
    output=Path(args.output)
    if output.suffix!=".npz": raise ValueError("Output must be an NPZ")
    data={name:t.detach().cpu().contiguous().numpy().astype("float32") for name,t in weights.items()}
    for name,shape in expected_shapes().items():
        if data[name].shape!=shape or not np.isfinite(data[name]).all(): raise ValueError("Invalid tensor")
    np.savez(output,**data)
    with output.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    load_weights(output,digest)
    print(digest)
if __name__=="__main__": main()
