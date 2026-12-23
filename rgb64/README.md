# Synthesis Uria RGB64 local experiments

**These are research checkpoints, not production models.** This branch preserves the full trained FP32 denoisers and source code from local experiments; the parent branch also includes the frozen native128 reconstruction decoder. No original photos, private source/holdout lists, private prompt logs or per-image evaluation data are published. Own weights only, no pretrained external generator.

## Results
- Detail checkpoint: two real training photographs, 400+800 updates, 8/8 recognizable outputs on the last independent seed evaluation; this is memorization, not generalization. Moderate-noise reconstruction diagnostic PSNR 30.24 and 26.18 dB. On eight further seed pairs parent produced 16/16 recognizable images, but near-identical templates.
- Transfer checkpoint: 14 distinct training photographs (7 apples, 7 cups), initialized from detail; 2,174 updates, 240.050 optimizer seconds. New seed-pair test: 0/16 recognizable; more color/composition variation but loss of object structure. The transfer checkpoint **did not pass** and is not promoted.
- Only narrow class captions were used: Russian apple/cup photographs. Unknown text is unsupported in practice. Output is native128 via our residual decoder from a 64×64 RGB diffusion state. No procedural drawing, no input reference image at inference. The source data were lawful credited photographs from the previously documented public source set; actual source bytes are not included.

FP32 SHA-256:
- `uria-rgb64-detail-candidate.pt` c88b4661e82ceacd479f896ed91b8d1ed21c5bf0543ab8bb85e2de0a499702ef
- `uria-rgb64-transfer-candidate.pt` 929e0561887a007205c05e25c723ce0a2f229000432d5e2556d768659e1ed03b
- frozen decoder at root `uria-residual-native128-candidate.pt` 359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12

Run `python rgb64/infer_rgb64.py --model detail --class apple --seed 29601 --out apple.png` (Python 3.12, PyTorch 2.4.1 CPU, Pillow, NumPy; use root requirements). `--model transfer` loads the failed diverse-data experiment for comparisons. This is a true user-owned generative pilot and must not be interpreted as a general photo model.
