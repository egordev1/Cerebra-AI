# Synthesis Uria Origin — structured geometry control
**Diagnostic only: strict novelty gate FAILED; not released, not a photograph generator.**
Two own learned stages (categorical plan GRU 46,543 parameters and continuous geometry flow 711,944 parameters) trained on 6,144 self-authored synthetic scene vectors. A conventional deterministic 128×128 renderer displays predicted geometry; it does not generate geometry or repair it. No images, datasets, source generator, audit IDs or held records included.
21,000 optimizer updates; actual optimization 117.598 s on CPU. Blind subtype 32/32, visually coherent 31/32, physical validity 28/32. Four nearest-training geometry flags were visually similar; cannot dismiss possible memorization. Overall strict gate failed, no production replacement and no photo quality established.
 
## Run fresh inference
Use Python with PyTorch 2.4.1 CPU, NumPy and Pillow. Checkpoint loading uses `weights_only=True`, validates finite values and loads strict keys. Example:
 
    python infer.py --class cabin --plan-seed 74001 --continuous-seed 64001 --out sample

Available classes: cabin, townhouse, tower, pavilion. Produces one unselected scene vector and two rendered views, reports physical validation without changing geometry. Exact CPU audit reproduction of first original sample uses the explicit balanced-batch replay flag:
 
    python infer.py --class cabin --plan-seed 74001 --continuous-seed 64001 --audit-batch-replay --out audit-sample
 
The resulting plan, continuous array and both pixel arrays were verified byte-for-byte against the original evaluation's first sample locally using PyTorch 2.4.1 CPU. Other PyTorch releases may sample different categorical outcomes. Aggregate report contains measures and original sealed digest only, without private examples.
