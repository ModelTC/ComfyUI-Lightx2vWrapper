[![许可证](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-自定义节点-brightgreen)](https://github.com/comfyanonymous/ComfyUI)
[![模型](https://img.shields.io/badge/models-LightX2V-yellow)](https://huggingface.co/lightx2v)

# ComfyUI-Lightx2vWrapper

[English](README.md) | 中文

[LightX2V](https://github.com/ModelTC/LightX2V) 的 ComfyUI 自定义节点封装，
提供模块化配置、ComfyUI 文件输入以及视频输出预览。

## 已提供的工作流

仓库在 [`example_workflows/`](example_workflows/) 中提供了与当前节点注册表
同步的示例：

- [Wan 2.2](example_workflows/lighx2v_wan2.2.json) 文生视频/图生视频
- [SekoTalk](example_workflows/lightx2v_seko_talk.json) 和[静态
  SekoTalk](example_workflows/lightx2v_seko_talk_static.json)
- [多人 SekoTalk](example_workflows/lightx2v_seko_talk_multi_talk.json)
- [MiniMax-H3 Causal](example_workflows/lightx2v_minimax_h3_causal.json) 单 H100 FP8 音视频生成
- [MiniMax-H3 Causal Sampler](example_workflows/lightx2v_minimax_h3_causal_sampler.json) 使用专用 FP8 Loader，生成并预览带音轨的 MP4。若未为所选任务和权重生成 AdaLN 缓存，将 `adaln_cache_dir` 留空即可。
- [SeedVR2](example_workflows/lightx2v_seedvr.json) 视频修复
- [SwiftVR 图像](example_workflows/lightx2v_swiftvr_image.json) 和 [SwiftVR
  视频](example_workflows/lightx2v_swiftvr_video.json) 修复
- [DA3 MONO 图像](example_workflows/lightx2v_da3_mono_image.json) 和 [DA3 MONO
  视频](example_workflows/lightx2v_da3_mono_video.json) 相对深度

示例工作流会随封装器一起更新，可作为当前节点名称和连线方式的参考。

### MiniMax-H3 Causal

在 `LightX2V Inference Config` 里将 `model_cls` 设为 `minimax_h3_causal`，
从 `model_name` 下拉框选择 `ComfyUI/models/lightx2v/` 下的模型目录。示例选择 `SekoTalk-H3-1125`。
`refa2v` 让人物跟随输入音频说话，用 `refa2av` 将输入音频作为音色参考并生成新音轨。
旧工作流保存的 `None` 也可以在只安装一套 H3 时自动匹配。
示例通过 `Config Combiner V3 → Modular Inference V2` 在 ComfyUI 进程内运行，
输出标准的 `IMAGE` 和 `AUDIO`，可直接接 `CreateVideo`（24 fps）和 `SaveVideo`。

```text
ComfyUI/models/lightx2v/SekoTalk-H3-1125/
  transformer_ref/config.json
  vae/config.json
  text_encoder/                              # config.json、视觉权重及其索引
  audio_vae/                                 # 音频 VAE 配置和权重
  processor/
  tokenizer/
  quantized/
    Sekotalk_H3_1125_fp8_f32_accum.safetensors
    minimax_h3_text_encoder_fp8_sgl.safetensors
    minimax_h3_video_vae_fp8_f16_accum_bias_fp16.safetensors
```

三份 FP8 分别提供 DiT、文本编码器的语言部分和视频 VAE。参考图仍需要
`text_encoder/` 下的视觉权重。`model.safetensors.index.json` 中的 `model.visual.*`
必须指向包内实际存在的文件。音频 VAE 使用原始权重。此布局无需额外保存 BF16 DiT。
专用 H3 Loader 的 `base_model` 填模型包名，`dit_original` 可留空。
原有的 `base/` 布局也兼容。每个 FP8 组件只有一个候选时会自动匹配，同类文件有多份时，
连接 `LightX2V Quantization` 并从对应下拉框选择。
示例模型对应的可选四步 AdaLN 缓存放在 `adaln/Sekotalk_H3_1125_bf16/` 下。
H3 Causal 的输出尺寸直接取自 **Inference Config** 的 `width` 和 `height`。
示例设为 `fixed_shape`。封装器将宽高分别向下对齐到 32 的倍数。
`fixed_area` 供 SekoTalk 的缩放模式使用。时长按 24 fps 换算并向上对齐到 22、39、56 等合法帧数。
H100 FP8 需要 SM90 FP8-F32 GEMM、`sgl-kernel` 和 FlashAttention 3。[Hopper 内核安装说明](lightx2v/lightx2v_kernel/nvidia/README.md)

## 安装

将仓库和 LightX2V 子模块一起克隆到 ComfyUI 的 `custom_nodes` 目录：

```bash
cd ComfyUI/custom_nodes
git clone --recursive https://github.com/ModelTC/ComfyUI-Lightx2vWrapper.git
cd ComfyUI-Lightx2vWrapper
python -m pip install -r lightx2v/requirements.txt
python -m pip install -r requirements.txt
```

如果已有仓库但还没有子模块：

```bash
git submodule update --init --recursive
```

从 [Hugging Face 的 LightX2V 页面](https://huggingface.co/lightx2v) 下载模型，
放到 `ComfyUI/models/lightx2v/` 下。

## 节点分组

- **配置：** `LightX2VInferenceConfig`、`LightX2VTeaCache`、
  `LightX2VQuantization`、`LightX2VMemoryOptimization`
- **组合：** `LightX2VConfigCombinerV2`、`LightX2VConfigCombinerV3`
- **推理：** `LightX2VModularInferenceV2`
- **Talk 输入：** 单对象、文件列表、JSON 和多人 Talk 组合节点
- **视频输入与修复：** `LightX2VInputVideoPath`、SeedVR2/SwiftVR 加载器与
  采样器、`LightX2VOutputVideoPreview`
- **Depth Anything 3 MONO：** `LightX2VDA3MonoLoader`、返回深度 `IMAGE` 和天空
  `MASK` 的单图采样器、流式写出 MP4 的视频采样器
- **LoRA：** `LightX2VLoRALoader`

推理节点当前支持 `model_utils.support_model_cls_list` 中的 Wan 2.1/2.2
变体、MiniMax-H3 Causal、SekoTalk、Qwen Image 和 SeedVR2。旧 workflow 使用的 `*_distill`
值仍作为兼容别名保留，构建 LightX2V runner 前会自动归一化。

这些节点组共用一个常驻的 LightX2V GPU runner。Wan/SekoTalk 与
SeedVR2/SwiftVR/DA3 MONO 切换时，插件先释放旧 runner，再加载新模型；ComfyUI
缓存的超分加载器输出仍可复用，再次使用时会重建 runner。

LightX2V 加载 runner 前会先让 ComfyUI 卸载它管理的常驻模型；ComfyUI
随后为原生模型清理 GPU 显存时，插件会释放 LightX2V 的常驻 runner。
缓存的超分加载器输出会在下次采样时重建 runner。正在运行的 LightX2V
推理不会被中途卸载。切换模型需要重新加载，但两套模型管理器的常驻模型
显存不会因连续切换而一直累积。该机制接入 ComfyUI 的
`model_management.free_memory`；此内部接口变动时需要重新验证。

## 模型目录

每个模型放在 `ComfyUI/models/lightx2v/` 下的独立目录中。DA3 MONO 使用
`ComfyUI/models/geometry_estimation/depth_anything_3_mono_large.safetensors`，
也接受官方格式的 `ComfyUI/models/geometry_estimation/DA3MONO-LARGE/model.safetensors`。
加载节点可设置内部处理分辨率、最长/最短边的 resize/crop、注意力后端、
骨干精度、归一化后端和 CUDA Graph。图像节点输出与输入同尺寸的深度预览，
视频节点逐帧推理并写出 MP4，同时保留源音轨。浮点 NPY/NPZ 默认不保存。
LoRA 可以放在
`ComfyUI/models/lightx2v/loras/` 或 `ComfyUI/models/loras/`：

```text
ComfyUI/models/lightx2v/
├── Wan2.2-I2V-A14B-distill-fp8/
├── seedvr2_ema_3b_fp8/
└── loras/
```

具体目录名取决于下载的 checkpoint；模型选择器只会列出当前 ComfyUI 中存在
的目录。

## 开发

安装 pre-commit 并运行 CI 使用的检查：

```bash
python -m pip install pre-commit
pre-commit install
pre-commit run --all-files
```

贡献流程和 workflow 验证要求见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
