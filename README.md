# Synthesis Uria Origin — codec control

Frozen **known-input image reconstruction** milestone, not a released image generator. This isolated branch stores the exact compact learned VQ codec (91,763 parameters) and technical aggregate evidence from [run 51456398671](https://github.com/egordev1/Cerebra-AI/actions/runs/51456398671). No workflow, prior, source photos, individual image IDs, latent indices or held-out samples are included.

The codec maps a supplied 64×64 RGB input to 16×16 discrete code indices from 64 learned entries of dimension 16. The theoretical index budget is 1,536 bits (192 bytes), excluding framing, codebook and model weights. Numeric DEV comparison to a same-bit palette baseline used 48 training and 16 development images; private final images were not used. Independent visual review recognized 15/16 VQ reconstructions (7/8 chairs, 8/8 lamps). These are reconstructions of supplied images, not text-to-image samples. A text-conditioned prior has not been trained.

## Exact provenance

- `codec-frozen.pt` SHA256: `0b15193de9b4197d8a6fc98e133ff09ade846cab5a739452f0f2cc9a9b65c6ab`
- `vq_core.py` SHA256: `f2a7c0945a3575d633f6f19b29ca763465131fc318750d8796ef01e51f286d8d`, identical to the [original pinned implementation](https://github.com/egordev1/Cerebra-AI/blob/e2493779000f39407be7b0e6e271c5e2091c50f7/origin-scratch/vq_core.py).
- Separate unchanged [residual/native128 decoder](https://github.com/egordev1/Cerebra-AI/blob/4052b89c3ad35a3f77d29a810ee5ca5119c52212/uria-residual-native128-candidate.pt) SHA256: `359e285e680318ed7d084399f36cf7afb90593bfc013e6998e72d1f36bbaed12`.
- `codec-report.json` contains aggregates only.

Load the checkpoint with PyTorch 2.4.1 CPU, `torch.load(..., map_location="cpu", weights_only=True)`; call `Codec().load_state_dict(checkpoint["weights"])` using the pinned `vq_core.py`. The checkpoint also contains learned palette baseline values.

Data provenance: [Amazon Berkeley Objects (ABO)](https://registry.opendata.aws/amazon-berkeley-objects/), official turntable photography, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Amazon.com; dataset builders Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora, Jasmine Collins, Jitendra Malik. Reviewed source preprocessing: full-frame aspect-preserving within 114×114 via Pillow 11.3.0 thumbnail (Lanczos) on centered white 128×128, then bilinear antialiased 64×64 input to codec. No source pixels are redistributed here.

No product/production deployment or generation quality claim is implied.
