# Architectural Fixes & Upgrades Design Spec

## Overview
This document outlines the design for the first sub-project derived from the `training_optimization_analysis.md` report. It focuses on resolving critical architectural bottlenecks and bugs in the `ds-jf` pipeline to improve generation stability and training efficiency.

## 1. Decoder Upsampling Fix
**Problem**: The `LatentDecoder` currently uses an anti-checkerboard filter `[1,2,1]/4` applied after a `Tanh` activation. This hardcoded filter is not identity at initialization, disrupting the zero-init training signal.
**Solution**: 
- Completely remove the post-activation filter.
- Replace the `ConvTranspose2d` layers with a standard upsampling block: `nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)` followed by a standard `nn.Conv2d` with `kernel_size=3` and `padding=1`.
- This approach inherently avoids checkerboard artifacts without the need for post-activation blurring.

## 2. SparseGlobalAttention 2D Pooling
**Problem**: `SparseGlobalAttention` compresses the 2D spatial sequence into a lower rank `K` using a 1D stride (`mean(dim=3)`). Because the spatial sequence is flattened (`H*W`), 1D striding groups horizontal rows but destroys 2D vertical locality.
**Solution**:
- Update the `SparseGlobalAttention.forward` signature to accept `grid_dim: tuple[int, int] | None = None`.
- Infer or extract `H` and `W` from `grid_dim` (or default to `sqrt(seq_len)` if square).
- Instead of 1D mean pooling, reshape the Key/Value sequences to `(B, h, head_dim, H, W)` and apply `F.adaptive_avg_pool2d` with `output_size=(K_h, K_w)`, where `K_h * K_w = self.proj_seq_len`.
- This correctly preserves the 2D spatial context.

## 3. Decoupled Conditioning Fusion
**Problem**: `DualSpaceJambaFlow` currently fuses text and time embeddings additively: `cond_emb = time_emb + text_emb`. This pooled text embedding is fed into AdaLNZero alongside the time embedding, while the full sequence `text_cond` is also separately passed to `CrossAttention`.
**Solution**:
- Remove the pooled text component (`cond.mean(dim=1)`) and its linear projection.
- Feed **only** `time_emb` into the `cond_emb` variable for AdaLNZero.
- Let the `text_cond` token sequence be handled exclusively by the `CrossAttention` layers inside the backbone blocks.
- This creates a clean decoupling: Time scales/shifts the features, while Text cross-attends to the features.

## 4. Output Projection Initialization
**Problem**: The final output projection layer in `DualSpaceJambaFlow` consists of an uninitialized `ConvTranspose2d` + `Conv2d`, which outputs random velocity vectors at the start of training. For Continuous Flow Matching, the model should ideally predict `v = 0` at initialization so $x_t$ does not deviate chaotically.
**Solution**:
- Apply `nn.init.zeros_(self.output_proj[-1].weight)` and `nn.init.zeros_(self.output_proj[-1].bias)` to the final `Conv2d` layer.

## 5. Whole-Backbone Compile
**Problem**: In `models/pipeline.py`, the pipeline iterates through `self.backbone.blocks` and applies `torch.compile` to each block individually. This prevents Dynamo from fusing operations across block boundaries (e.g., residual connections).
**Solution**:
- Compile the entire backbone instance at once: `self.backbone = torch.compile(self.backbone, mode="max-autotune", dynamic=False)`.

## Scope Check
All changes are bounded and independent of the other optimization sub-projects (Loss Balancing, Core Training Stability). There are no unresolved placeholders or ambiguous requirements.
