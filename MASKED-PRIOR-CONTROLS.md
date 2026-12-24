# Synthesis Uria Origin — causal / masked chair prior diagnostic archive

**Strict diagnostic failed; not released.** Actual independent blind free-generation evaluation: A causal 1/8, B masked bidirectional 2/8 (+1, below +3 and 7/8 thresholds); B at most one coherent coarse form group, heavily blurred. All generated code grids were unique, no exact train-grid or RGB copy found, no dHash-distance ≤4 candidate; these diagnostics do not prove broad novelty.

Both own 373,216-parameter priors freshly initialized on one standard free CPU host, identical architecture, optimizer and 1000 updates each on the same 64 chair training photos. Both used the same 640,000 loss-site targets. A uses shifted causal teacher context during training and B bidirectional context with all targeted sites masked. The differing context/objective family means native losses are descriptive, not proof of quality. Frozen codec and residual decoder were unchanged. Inference uses only class and BOS, either categorical causal free generation or all-mask start and monotonic eight-round categorical refinement. No source pixels, reference, retrieval, or source code grids are provided at inference. The archive contains weights, exact architecture code and aggregate metrics only.

- Training commit: 01d7b7c68edcaaac0699941df381f2f981de430c
- Run: https://github.com/egordev1/Cerebra-AI/actions/runs/51468742810
- A-frozen.pt SHA-256: 5703abbbfb936f38d61230b0c32c5a003ff3b44c82f51e1f0b3296ce0b72357f
- B-frozen.pt SHA-256: be8d91d2b5e7eda6960afef4f692ad50e0ef98578f4883d5feec6c5daa3d4e0e
- Exact masked prior code SHA-256: 03560260ec27ef2dcc0d6eeee07a47e43ddf3abd05bfb3a4e43cd189302e8a99
- Frozen VQ codec commit: ea7fdff1e35719fa3789235a2feda59c956072ac; SHA-256: 0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab
- Frozen residual decoder commit: 8573ac84a3b733a60389bb852cdf5357335bc45c, file uria-residual-native128-candidate.pt SHA-256: 359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12

Source dataset: Amazon Berkeley Objects (Amazon.com; dataset builders Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins, Jitendra Malik), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Source-level attribution and exact reviewed train/DEV manifest were published in the training branch; this model-only archive does not duplicate source identities or images. Source transformations: EXIF-corrected RGB, proportional resize/white pad to128, downsampled64 and encoded with frozen VQ.

No workflows or training triggers are added by this branch. No source photos, source token grids, private audit or generated pictures are included.
