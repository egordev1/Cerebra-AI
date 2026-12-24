# Synthesis Uria Origin — chair codec adaptation diagnostic archive

**Strict diagnostic failed; not released.** Both own VQ codecs (91,763 parameters each) were cloned from the same original frozen codec and trained for 800 updates each, A on 64 and B on 128 chair photos. Only the training pool differed intentionally. Original codebook initialization, reconstruction objective, fixed palette and residual decoder were preserved before training. The codec weights changed, including the codebook meanings; no prior was trained, and previously trained priors must not be used with these candidates.

The separate known-input reconstruction check had 12/13 numeric criteria pass, but the B−A auxiliary PSNR gain of 0.215401 dB did not reach the 0.3 dB threshold. Blind recognition was unchanged: frozen/A/B each 11/12 on DEV and 5/6 auxiliary. This is reconstruction, **not free generation**. Neither candidate is approved for release.

- Training commit: 1e372b0199768621cf3ea03ff24a791aee1bdf0f
- Run: https://github.com/egordev1/Cerebra-AI/actions/runs/51474618170
- A-codec-frozen.pt SHA-256: 3dbe3e9172ae226eacef176c77db201530bb4f3ef65017eed6c68805e6375734
- B-codec-frozen.pt SHA-256: f797a10d00ddd9de17a53141a78cbc19a7f877251a8bcbe88a17b138bbd5caad
- Exact adaptation core SHA-256: fac4d31cdb40f45477a8f05b7daa0db584bb97f0487c15092b760a164d351db8
- Frozen original VQ codec commit: ea7fdff1e35719fa3789235a2feda59c956072ac; SHA-256: 0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab
- Frozen residual decoder commit: 8573ac84a3b733a60389bb852cdf5357335bc45c, file uria-residual-native128-candidate.pt SHA-256: 359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12

Source dataset: Amazon Berkeley Objects (Amazon.com; dataset builders Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins, Jitendra Malik), CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Source-level attribution and exact reviewed train/DEV manifest were published in the training branch; this model-only archive does not duplicate source identities or images.

No workflows or training triggers are added by this branch. No source photos, source token grids, private audit or generated pictures are included.
