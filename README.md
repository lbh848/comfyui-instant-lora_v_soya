# ComfyUI Instant Reference

A custom node for ComfyUI that turns a reference image set into a quick LoRA and applies it back to the current workflow.

It is aimed at fast character or style adaptation runs with minimal setup. The node prepares captions, runs a lightweight training profile, caches matching runs, and reuses the generated LoRA when possible.
Under the hood, it uses `sd-scripts` for tagging and LoRA training.

This node is still fairly rough and has only been tested with simple workflows so far. If you run into issues, please open an issue with your workflow details and logs.

## Example

![Reference adaptation example](./assets/readme-example.png)

## Workflow Example

![Workflow example](./assets/workflows.png)
Drop `assets/workflows.png` into ComfyUI to load the included SDXL example workflow.

## Train/Apply Split Workflow Example

![Train/apply workflow example](./assets/workflow-train-apply.png)
Example layout using `Instant Reference LoRA Train` followed by `Instant Reference LoRA Apply`, with the trained `lora_stack` passed into the apply node.

## Nodes

### Instant Reference LoRA

Main combined node. It takes a reference `IMAGE` batch plus whatever typed inputs the selected profile declares with `{{name:TYPE}}` tokens, prepares captions, runs the selected training profile, caches identical runs, and outputs the patched `MODEL`, patched `CLIP`, generated `lora_path`, and `lora_stack`.

### Instant Reference LoRA Train

Training-only node. It uses the same profile-driven inputs and cache behavior as the combined node, but only trains or reuses a LoRA and outputs it as `lora_stack` for downstream nodes.

### Instant Reference LoRA Apply

Apply-only node. It takes an incoming `lora_stack`, applies each LoRA entry in order to the provided `MODEL` and `CLIP`, and passes the stack through unchanged.

### Reference Tagging Options

Helper node for caption generation settings. Use it to control WD tagger thresholds and basic caption cleanup such as prepending tags, appending tags, excluding tags, replacing tags, and underscore removal.

### Reference Train Options

Helper node for training overrides. Use it to override steps, learning rate, network size, alpha, resolution, seed, caching behavior, and whether to force retraining instead of reusing a cached result.

## Profiles

### SDXL Reference LoRA

Default SDXL-oriented profile based on `sdxl_train_network.py`. It trains a LoCon-style LoRA at `1024x1024`, uses `bf16`, keeps the run short with `50` default steps, and is meant for fast reference adaptation on SDXL checkpoints. Its profile declares only `{{model:MODEL}}`, so only a model slot is exposed alongside the images.

### Anima Reference LoRA

An Anima-oriented profile based on `anima_train_network.py`. It also runs at `1024x1024` with `50` default steps, trains a lightweight LoRA for the UNet only, and its profile declares `{{model:MODEL}}`, `{{clip:CLIP}}`, and `{{vae:VAE}}`, so those sockets are exposed automatically.

### Anima LoRA V2

`md_soya Anima LoRA V2` and `md_soya Anima Train Options V2` use
[anima_lora](https://github.com/sorryhyun/anima_lora) through its public preprocessing
and training commands. The existing nodes and their sd-scripts backend remain available.
The character and style examples are in `workflows/*(anima)_v2.json`.

V2 uses the Python executable running ComfyUI. It enables latent/text embedding caches,
the engine's fused attention projections, per-block compilation and activation memory
budgeting. `use_timestep_mask` enables optional T-LoRA. Attention defaults to PyTorch
SDPA; selecting `flash` requires a compatible FlashAttention installation. `RESOLUTION`
matches V1: `1024` means a maximum area of 1024 x 1024; `width,height` uses their product.
Preprocessing keeps smaller images at their native size, reduces larger images while
preserving aspect ratio, and center-crops to V1's bucket grid (64 pixels by default).
Each execution starts a new training run. Preview, output handling and checkpoint
retention reuse the existing node pipeline.

V2 generated previews apply the registered `DiTSpectrumPatch` node before the existing
sampler when `preview_spectrum` is enabled (default). This also applies to the optional
no-LoRA comparison preview. The patch adds
Spectrum only; modulation guidance, SMC-CFG, DCW and SPD are not enabled. Install and
load `comfyui-spectrum-ksampler` to generate V2 previews. Existing V1 previews retain
their sampling behavior. Instance previews still reuse the input image.

Preview sampler and scheduler choices follow the installed ComfyUI registries, including
`er_sde`. In a local fixed-seed comparison, Spectrum with `euler_ancestral` / `normal`
produced grainy previews even without a LoRA; disabling Spectrum or using `euler` /
`normal` removed that artifact. The V2 examples use the verified Spectrum combination
`er_sde` / `simple`, 26 steps and CFG 5. Check previews separately from training.
V2 disables TensorBoard logs and progress JSONL output; the node retains its diagnostic
`run.log`. The resolved image dimensions are printed during preprocessing and recorded
in the run's `commands.json` for comparisons.

The application's Install and Update buttons install this node's requirements.
During the following ComfyUI startup, the node automatically downloads these
source checkouts into its own `runtime/` and checks the training/cache commands:

- `anima_lora`: commit `c52491c6c5664e5a6aa9f0defafd6255a0410548`.
- `anime_tools`: tag `v0.9.4`, commit `f5e0c69fd1d7554cef566ea5aafc9b0ee18bdf67`.

The subprocess imports those sources directly. Upstream package metadata requires
Python 3.13; this node uses ComfyUI's Python 3.12 environment and checks the public
training and embedding-cache commands during setup. The upstream GUI and other
model families are separate from this runtime.

No manual engine download, shell command or path setting is needed. Missing packages
are also installed automatically when the node loads. A ready marker avoids downloads
and command checks on subsequent starts; setup failures are logged and retried on the
next start. The automatic setup uses the existing ComfyUI Python environment and
creates no additional virtual environment. It does not modify ComfyUI or host-project
source/configuration. The existing V1 backend and workflows remain available.
`engine_path` can still select an existing anima_lora checkout.

The style V2 workflow carries the November 6 plain-LoRA recipe: rank 32,
alpha 128, LR 5e-5, AdamW, batch 1, gradient accumulation 2,
constant LR with 5% warmup, per-micro-batch median clipping (k 2, window 50,
sigma bands 0.2/0.4/0.6/0.8), weight-SVD initialization, caption dropout 0.1,
adapter EMA 0.1, sigmoid sampling with bias 0 and flow shift 1, FP32 stream,
and REPA/T-LoRA mask disabled. The additional settings are editable on
`md_soya Anima Train Options V2`; omitted inputs preserve the previous
character-workflow behavior. The application preset selects the training basis
and supplies `max_train_epochs` only in Epochs mode (8 by default for the style
preset); STEP modes supply 0 and use `steps_override`. Epochs mode uses
`epochs * ceil(image_count / gradient_accumulation_steps)` optimizer updates
at batch 1. Warmup is a fraction of those updates. Saved checkpoints use the
EMA weights when `ema_window > 0`. The resolved values remain in `train.toml`.
The installer checks pinned engine revisions and preserves replaced checkouts
under `runtime/backups/`.
# MOSS Image INT8 training

The `moss` profile uses sd-scripts v0.12.3 in `runtime/moss`, separately from
the existing ANIMA and SDXL runtime. Load a non-distilled MOSS Base or SFT
ConvRot INT8 model, `qwen3.5_9b_int8_convrot.safetensors` with CLIP type
`moss_image`, and the FLUX.2 VAE. W4A8 GPTQ text encoders are unsupported.

For 16GB GPUs keep batch 1, rank/alpha 16, gradient checkpointing, cached
latents and cached text outputs enabled, and text encoder training disabled.
The frozen base uses INT8 for both forward and backward
(`convrot_int8_bwd = "int8"`), while the adapter is saved in BF16. The backward
quantizes gradients, so it is not numerically identical to BF16 backward.
Per-block Inductor compilation is enabled; the first step for a new bucket
can take longer to compile. Static bucket shapes avoid requiring the Visual
Studio C++ compiler for dynamic shapes on Windows. Compilation caches persist under `data/cache/m1c` and `data/cache/m1t` in the Comfy
Workshop layout (or `runtime/c/m1c` and `runtime/c/m1t` standalone) with
`TORCHINDUCTOR_UNIQUE_KERNEL_NAMES=0` to stay within Windows' path limit.
Memory use and speed depend on the input captions, buckets and GPU.

This profile uses sd-scripts' kernels and gradient checkpointing. It does not
reproduce anima_lora's separate INT8 streaming, FlashAttention and activation
budget implementation, so its RTX 5070 Ti benchmark is not a speed guarantee
for this profile. Custom profiles can set `convrot_int8_bwd = "bf16"` and
`compile = false` to use the previous execution path.

The runtime installs the same CUDA PyTorch build as ComfyUI and its own
MOSS dependencies. Each MOSS run receives a unique directory with the
resolved configuration, command, dataset hashes, package list and separate
model/preprocessing source snapshots in `moss-runtime.json`.

Trainer documentation:
https://github.com/kohya-ss/sd-scripts/blob/cb70b96858477e716a2096292ab8aab433277f38/docs/moss_image_train_network.md

