# Synthesis Uria Origin — matched chair-only diagnostic control archive

**Strict diagnostic failed; not released.** Actual independent blind free-generation evaluation: A24 1/8, B64 3/8 (+2, below +3 and 7/8 thresholds); B at most two coherent coarse chair forms. All generated code grids were unique, no exact train-grid or RGB copy found, no dHash-distance ≤4 candidate; these diagnostics do not prove broad novelty.

Both own 373,024-parameter causal priors freshly initialized on one standard free CPU host, identical architecture, optimizer and 1000 updates each. The sole intentional variable was the training pool (24 versus 64 independently reviewed chair photographs). Frozen codec and residual decoder were unchanged. Inference uses only class and BOS followed by random categorical code sampling. No source pixels, reference, retrieval, or source code grids are provided at inference. The archive contains weights, exact architecture code and aggregate metrics only.

- Training commit: bcfd8a6f691adf273c672c9c5862107006392b2e
- Run: https://github.com/egordev1/Cerebra-AI/actions/runs/51466403631
- A-frozen.pt SHA-256: 880ca14111b6f0b00398d596a75b5198968efbecec60dd254cce4bcd5d829afc
- B-frozen.pt SHA-256: 97f9656f55a12bc5abcf4da9375db6f5b694df754fac9e4adf71a96fcf8f8999
- Exact prior code SHA-256: 23b3171adb1f4e957fb712008dbd9b4465a1842b772727c939e7ce5d94385238
- Frozen VQ codec commit: ea7fdff1e35719fa3789235a2feda59c956072ac; SHA-256: 0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab
- Frozen residual decoder commit: 8573ac84a3b733a60389bb852cdf5357335bc45c, file uria-residual-native128-candidate.pt SHA-256: 359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12

Source dataset: Amazon Berkeley Objects (Amazon.com; dataset builders Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins, Jitendra Malik), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Source-level attribution and exact reviewed train/DEV manifest were published in the training branch; this model-only archive does not duplicate source identities or images. Source transformations: EXIF-corrected RGB, proportional resize/white pad to128, downsampled64 and encoded with frozen VQ.

No workflows or training triggers are added by this branch. No source photos, source token grids, private audit or generated pictures are included.
