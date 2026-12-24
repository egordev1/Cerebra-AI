# Synthesis Uria Origin — geometry + learned noise correction, isolated model-only diagnostic

Own models trained on 2,048 self-authored procedural 3D renderings, native RGB64, four classes (`chair`, `table`, `lamp`, `building`). Only exact checkpoint weights, corresponding source, standalone inference and aggregate report are archived here. No source images, held examples, blind keys, private source paths, external model weights or workflow. Previous Origin branch files remain unchanged.

The flow has 441,972 trainable parameters and was trained 3,200 updates. Independent blind generation recognized 28/32 but the strict shape/quality gate failed (3D coherent 14/32; building 5/8; photographs 0). The 24,451-parameter denoiser trained 2,500 updates separately, using synthetic color/luma corruption. On an independent 32-output frozen-flow diagnostic, learned correction won 32/32 vs raw and 28/32 vs fixed baseline (4 ties), recognizable 28/32, zero shape damage, photographs 0. This **passes only the limited synthetic noise-correction gate**, not general image generation or photo quality. No release authorized. No old production model changed.

## Reproduce one synthetic noise-only sample
Requires Python, torch (tested CPU 2.8.0), Pillow. No network or dataset is used. Both model files are SHA-256 checked, loaded strictly with `weights_only=True`, and checked finite.

```bash
python infer.py --class chair --seed 63001 --raw raw.png --corrected corrected.png
```

The learned correction is optional (`--corrected` omitted returns raw). It never takes real source photos. Seed 63001 raw and corrected RGB pixels were verified byte-identical to the actual archived generation outputs on the stated CPU environment; pixel digests and exact file digests are in `aggregate-report.json`. Other CPU/software versions may yield numerical differences. No optimizer or inference service is started by this archive. Models use native 64×64 output, not photos or production-ready rendering.
