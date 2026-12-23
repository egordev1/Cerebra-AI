# Synthesis Uria Origin — causal prior diagnostic archive

**Not released.** Actual independent blind free-generation evaluation: 2/16 correct (chair 0/8, lamp 2/8, paired 0/8); two coarse lamp forms, near-template concern. No exact training grid or RGB copy was detected, but one perceptual hash distance of three is evidence for caution. This model is not a generally capable photo generator.

Own 373,024-parameter causal prior trained on 48 approved public photographs (1000 updates); codec and residual decoder were frozen. Inference uses only class and BOS followed by random categorical code sampling. No source pixels, reference, retrieval, or source code grids are provided at inference. The archive contains weights, exact architecture code and aggregate metrics only.

- Training commit: da1d1bf0c85ee293c0e3155d2f4d657adeb0ff4d
- Run: https://github.com/egordev1/Cerebra-AI/actions/runs/51458064625
- Prior file SHA-256: 06d1653e9bf0a3ff0a5b4f5f2660e0e53087055a5e3b9716d1614766f9128daf
- Exact prior code SHA-256: 23b3171adb1f4e957fb712008dbd9b4465a1842b772727c939e7ce5d94385238
- Frozen VQ codec commit: ea7fdff1e35719fa3789235a2feda59c956072ac; SHA-256: 0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab
- Frozen residual decoder commit: 8573ac84a3b733a60389bb852cdf5357335bc45c, file uria-residual-native128-candidate.pt SHA-256: 359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12

Source dataset: Amazon Berkeley Objects (Amazon.com; dataset builders Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins, Jitendra Malik), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Source-level attribution and exact reviewed train/DEV manifest were published in the training branch; this model-only archive does not duplicate source identities or images. Source transformations: EXIF-corrected RGB, proportional resize/white pad to128, downsampled64 and encoded with frozen VQ.

No workflows or training triggers are added by this branch. No source photos, source token grids, private audit or generated pictures are included.
