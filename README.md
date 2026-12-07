[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-brightgreen)](https://github.com/comfyanonymous/ComfyUI)
[![Models](https://img.shields.io/badge/models-LightX2V-yellow)](https://huggingface.co/lightx2v)

# ComfyUI-Lightx2vWrapper

ComfyUI custom nodes for [LightX2V](https://github.com/ModelTC/LightX2V). The
wrapper exposes LightX2V's modular configuration and runner APIs, together
with ComfyUI-friendly file inputs and output previews.

[中文文档](README_CN.md)

## Supported workflows

The repository includes runnable workflow examples under
[`example_workflows/`](example_workflows/):

- [Wan 2.2](example_workflows/lighx2v_wan2.2.json) text/image-to-video
- [SekoTalk](example_workflows/lightx2v_seko_talk.json) and [static
  SekoTalk](example_workflows/lightx2v_seko_talk_static.json)
- [Multi-person SekoTalk](example_workflows/lightx2v_seko_talk_multi_talk.json)
- [MiniMax-H3 Causal](example_workflows/lightx2v_minimax_h3_causal.json) FP8 audio-video generation on one H100
- [MiniMax-H3 Causal Sampler](example_workflows/lightx2v_minimax_h3_causal_sampler.json) uses the dedicated FP8 Loader and previews the MP4 with its audio. Clear `adaln_cache_dir` if you have not built the optional cache for the selected task and checkpoint.
- [SeedVR2](example_workflows/lightx2v_seedvr.json) video restoration
- [SwiftVR image](example_workflows/lightx2v_swiftvr_image.json) and [SwiftVR
  video](example_workflows/lightx2v_swiftvr_video.json) restoration
- [DA3 MONO image](example_workflows/lightx2v_da3_mono_image.json) and [DA3 MONO
  video](example_workflows/lightx2v_da3_mono_video.json) relative depth

The examples are versioned with the wrapper and are the best reference for
current node names and connections.

### MiniMax-H3 Causal

In **LightX2V Inference Config**, set `model_cls` to `minimax_h3_causal` and
select your directory under `ComfyUI/models/lightx2v/` in the `model_name` dropdown.
The example selects `SekoTalk-H3-1125`.
Use `refa2v` to drive the video with the input audio, or `refa2av` to generate
audio from a voice reference. Older workflows saved with `None` automatically
resolve the package when exactly one H3 package is installed.
The example runs in the ComfyUI process through **Config Combiner V3** and
**Modular Inference V2**. Connect its standard IMAGE and AUDIO outputs to
**CreateVideo** at 24 fps and **SaveVideo**.

```text
ComfyUI/models/lightx2v/SekoTalk-H3-1125/
  transformer_ref/config.json
  vae/config.json
  text_encoder/                              # config.json, vision weights and index
  audio_vae/                                 # audio VAE config and weights
  processor/
  tokenizer/
  quantized/
    Sekotalk_H3_1125_fp8_f32_accum.safetensors
    minimax_h3_text_encoder_fp8_sgl.safetensors
    minimax_h3_video_vae_fp8_f16_accum_bias_fp16.safetensors
```

The three FP8 files supply the DiT, language encoder and video VAE. Reference
images also need the vision weights under `text_encoder/`. Its
`model.safetensors.index.json` must map each `model.visual.*` tensor to a file
in that directory. The audio VAE uses its original weights. The FP8 package
can run without a BF16 DiT. In the dedicated H3 Loader, set `base_model` to
the package name and leave `dit_original` blank. Existing packages with a
`base/` directory are also supported. Each FP8 component is selected automatically
when there is one candidate. For multiple candidates, connect **LightX2V
Quantization** and select the file for that component. For the example model,
the optional four-step AdaLN cache goes under `adaln/Sekotalk_H3_1125_bf16/`.
For H3 Causal, pass the desired `width` and `height` to **Inference Config**.
The example uses `fixed_shape`. The wrapper rounds each dimension down to a
multiple of 32. The `fixed_area` preset applies to SekoTalk resize modes.
Duration is converted at 24 fps
and rounded up to 22, 39, 56, or another valid frame count. The H100 profile
requires SM90 FP8-F32 GEMM, `sgl-kernel` and FlashAttention 3. [Hopper kernel installation](lightx2v/lightx2v_kernel/nvidia/README.md)

## Installation

Clone the repository with its LightX2V submodule into ComfyUI's
`custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone --recursive https://github.com/ModelTC/ComfyUI-Lightx2vWrapper.git
cd ComfyUI-Lightx2vWrapper
python -m pip install -r lightx2v/requirements.txt
python -m pip install -r requirements.txt
```

For an existing checkout, update the submodule with:

```bash
git submodule update --init --recursive
```

Download the model files from [LightX2V on Hugging Face](https://huggingface.co/lightx2v)
and place them under `ComfyUI/models/lightx2v/`.

## Node groups

- **Configuration:** `LightX2VInferenceConfig`, `LightX2VTeaCache`,
  `LightX2VQuantization`, and `LightX2VMemoryOptimization`.
- **Composition:** `LightX2VConfigCombinerV2` and `LightX2VConfigCombinerV3`.
- **Inference:** `LightX2VModularInferenceV2`.
- **Talk inputs:** single-object, file-list, JSON, and multi-object talk
  combiners.
- **Video inputs and restoration:** `LightX2VInputVideoPath`, SeedVR2 and
  SwiftVR loaders/samplers, plus `LightX2VOutputVideoPreview`.
- **Depth Anything 3 MONO:** `LightX2VDA3MonoLoader`, image sampler returning a
  depth `IMAGE` and sky `MASK`, and streaming video sampler returning an MP4
  path for `LightX2VOutputVideoPreview`.
- **LoRA:** `LightX2VLoRALoader`.

The inference node currently accepts the model classes exposed by
`model_utils.support_model_cls_list`: Wan 2.1/2.2 variants, MiniMax-H3 Causal, SekoTalk,
Qwen Image, and SeedVR2. The retired `*_distill` values remain selectable as
compatibility aliases for saved ComfyUI workflows and are normalized before
LightX2V's runner is built.

The wrapper keeps one LightX2V GPU runner resident across these node groups.
Switching between Wan/SekoTalk, SeedVR2/SwiftVR, and DA3 MONO releases the previous
runner before loading the next one. Cached restoration loader outputs remain
usable; their runner is rebuilt when selected again.

When LightX2V loads a runner, it asks ComfyUI to unload its resident models
first. When ComfyUI next frees GPU memory for one of its own models, the wrapper
evicts the resident LightX2V runner. This also applies to cached restoration
loader outputs; they rebuild their runner on the next sampler call. An active
LightX2V request is protected from eviction until it finishes. Switching
models can therefore incur a reload, but resident model allocations do not
accumulate across the two model managers. This hook uses ComfyUI's
`model_management.free_memory` entry point; changes to that internal API
require revalidation.

## Model files

Place each model in its own directory under `ComfyUI/models/lightx2v/`. DA3 MONO
uses `ComfyUI/models/geometry_estimation/depth_anything_3_mono_large.safetensors`;
the official checkpoint is also accepted as
`ComfyUI/models/geometry_estimation/DA3MONO-LARGE/model.safetensors`. The DA3
loader exposes internal resolution, longest/shortest-side resize or crop,
attention backend, backbone dtype, norm backend, and CUDA Graph controls. The
image sampler returns a preview at the input resolution; the video sampler
streams frames to MP4 and preserves source audio. Numeric NPY/NPZ output is
optional and disabled by default. LoRA
files can be placed in either `ComfyUI/models/lightx2v/loras/` or
`ComfyUI/models/loras/`.

```text
ComfyUI/models/lightx2v/
├── Wan2.2-I2V-A14B-distill-fp8/
├── seedvr2_ema_3b_fp8/
└── loras/
```

The exact directory names depend on the downloaded checkpoint. The model
picker only lists directories that exist on the local ComfyUI installation.

## Development

Install the development hook and run the same checks used by CI:

```bash
python -m pip install pre-commit
pre-commit install
pre-commit run --all-files
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for pull request and workflow
validation guidelines.
