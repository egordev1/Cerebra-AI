# Synthesis Uria Origin — leaf global-latent research

**Experimental diagnostic, failed acceptance gate. Not a release or production model.**

This isolated archive contains the exact EMA inference decoder from a small 32×32 RGB leaf-photo VAE. It accepts a freshly sampled 64-dimensional standard Gaussian latent; no image, source record, retrieval, template or encoder is used during generation. The original training checkpoint is not included. The decoder reproduces all 32 archived local diagnostic outputs pixel for pixel.

Data: iBean, Makerere AI Lab and National Crops Resources Research Institute (NaCRRI), MIT license; copyright (c) 2020 AIR Lab Makerere University. See DATASET-LICENSE-MIT.txt and the original [repository](https://github.com/AI-Lab-Makerere/ibean). Official [publisher distribution](https://huggingface.co/datasets/AI-Lab-Makerere/beans), training split only. No dataset photos, individual records, test inputs, or reference reconstructions are included. File-level visual duplicate screening cannot establish independent plants or geographic locations.

The full training model had 1,089,619 parameters and executed 3,000 weight updates. Independent blind review: 12/32 outputs roughly resembled leaf compositions, around five distinct recognizable layouts, and no convincing fine detail. The release-quality threshold was not met. The fixed 16-training-image reconstruction diagnostic also failed (10/16). This archive is for reproducibility, not a photograph generator, disease diagnosis, or product release.

Use `LeafDecoder` and `sample` from `decoder.py`, load `decoder.pt` using `torch.load(..., weights_only=True)`, and `load_state_dict(..., strict=True)`. CPU execution only; no external model or network requests at inference.
