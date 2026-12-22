import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import tempfile, hashlib
from pathlib import Path
import numpy as np
from model import *

rng=np.random.default_rng(42)
weights={}
for name,shape in expected_shapes().items():
    if len(shape)==1:
        weights[name]=np.ones(shape,np.float32) if ".weight" in name else np.zeros(shape,np.float32)
    else:
        weights[name]=rng.normal(0,.02,shape).astype(np.float32)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/"weights.npz"
    np.savez(p,**weights)
    with p.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
    m=Lumina(load_weights(p,digest))
    try: load_weights(p,"0"*64); raise AssertionError("checksum accepted")
    except ValueError: pass
    ids=prompt("привет")
    full=m.forward(ids,m.new_state())
    st=m.new_state()
    increment=np.concatenate([m.forward([v],st) for v in ids])
    np.testing.assert_allclose(full,increment,atol=2e-6,rtol=1e-4)
    st=m.new_state()
    chunk=np.concatenate([m.forward(ids[:5],st),m.forward(ids[5:],st)])
    np.testing.assert_allclose(full,chunk,atol=2e-6,rtol=1e-4)
    assert np.isfinite(full).all()
    partial=m.forward(ids[:-1],m.new_state())
    np.testing.assert_allclose(partial,full[:-1],atol=2e-6,rtol=1e-4)
    print("Synthetic model: shape/immutable checksum/full causal versus incremental/chunked KV/causality PASS")
