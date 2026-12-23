# Synthesis Uria — native 128 residual codec (Local Experimental 1)

**Own experimental reconstruction model, not text-to-image and not a production release.** Trained locally on AMD Ryzen 5 5600 (4 CPU threads), 2026-12-23. The model learns residual detail from a fixed 64×64 RGB bottleneck represented as 12×32×32. It has 48,108 trainable parameters; no pretrained model or external AI service.

## Verified experiment
- 2,700 optimizer updates, 51 licensed training photos, 8 internal development sources, 16 independent final reconstruction sources. Training and evaluation wall time: 42.484 s.
- Final mean PSNR 27.679 dB vs 25.026 dB bilinear baseline (+2.653 dB); SSIM 0.86225 vs 0.75464 (+0.10761); edge error 0.9026× baseline. All 16 images non-worse on both PSNR and SSIM.
- Independent blinded visual evaluation: both recognizable 16/16, learned model preferred 16/16; the evaluator did not have the A/B key.
- These are reconstructions of supplied images, not generation from a text prompt. Results do not establish photorealistic face or architecture generation. The scalar bottleneck comparison is not a compressed byte-rate claim.

## Run (Python 3.12, PyTorch 2.4.1 CPU)
`python inference.py input.png output.png`
The full FP32 checkpoint is `uria-residual-native128-candidate.pt`, SHA-256 `359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12`. Model source and actual training script are included. The private train/validation manifest, source image bytes, per-image audit results and comparison images are not published; training therefore does not automatically run on this branch. Licensed photo provenance was selected from the previous verified public-source manifest: https://github.com/egordev1/Cerebra-AI/tree/5f2009d9b6d966672cd405a0b4e940dfa3726cc6/uria/ae-feasibility-r2 .

Рабочая Uria не изменена. Эта ветка хранит отдельный полный экспериментальный checkpoint, архитектуру и подтверждённые сводные результаты.
