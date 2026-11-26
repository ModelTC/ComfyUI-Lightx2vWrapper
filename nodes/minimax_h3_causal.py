"""Single-H100 FP8 inference for the MiniMax-H3 causal AV runner."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import folder_paths
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from ..file_handlers import AudioFileHandler, ImageFileHandler
from ..model_utils import get_model_base_path, h3_base_directory, h3_fp8_files
from ._lightx2v_runner import run_request
from ._runner_memory import active_lightx2v_request, get_runner, make_runner_handle
from .seedvr import _prepare_output_video

_PRESETS = Path(__file__).resolve().parents[1] / "lightx2v/configs/minimax_h3_causal/h100"


def _model_path(name):
    """Accept shared-storage paths and paths relative to models/lightx2v."""
    if not name.strip():
        raise ValueError("Enter a model path")
    return Path(folder_paths.models_dir) / "lightx2v" / Path(name.strip()).expanduser()


def _startup_config(task, base_model, dit_original, dit_fp8, text_encoder_fp8, video_vae_fp8, adaln_cache_dir):
    if task not in ("refa2v", "refa2av"):
        raise ValueError(f"Unknown H3 causal task {task!r}")
    base = _model_path(base_model)
    if not base.is_dir():
        raise FileNotFoundError(f"Missing MiniMax-H3 base directory: {base}")
    config = json.loads((_PRESETS / f"{task}_realtime_768p_fp8_sp4.json").read_text())
    config.pop("parallel")
    for key, value in (
        # The causal runner requires a checkpoint path even when it loads only the FP8 DiT.
        ("dit_original_ckpt", dit_original.strip() or dit_fp8),
        ("dit_quantized_ckpt", dit_fp8),
        ("text_encoder_quantized_ckpt", text_encoder_fp8),
        ("video_vae_quantized_ckpt", video_vae_fp8),
    ):
        path = _model_path(value)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key}: {path}")
        config[key] = str(path)
    config.update(
        model_cls="minimax_h3_causal",
        task=task,
        model_path=str(base),
        text_encoder_tensor_parallel=False,
        text_encoder_cpu_offload=True,
        text_encoder_offload_granularity="block",
        vae_decode_parallel=False,
        vae_decode_overlap=False,
        audio_vae_decode_overlap=False,
        use_compile=False,
        vae_use_compile=False,
        use_adaln_cache=bool(adaln_cache_dir.strip()),
    )
    if config["use_adaln_cache"]:
        config["adaln_cache_dir"] = str(_model_path(adaln_cache_dir))
    return config


def package_startup_config(inference, quantization):
    if not inference["model_path"]:
        raise ValueError("Select a MiniMax-H3 package under models/lightx2v")
    package = Path(inference["model_path"])
    base = h3_base_directory(package)
    if base is None:
        raise FileNotFoundError(f"Place the MiniMax-H3-Ref2VA-Diffusers components in {package} or its base/ directory")
    quant = quantization or {}
    for key, value in quant.items():
        if key.endswith("_quant_scheme") and value != "Default" and (key, value) != ("dit_quant_scheme", "fp8-f32-accum"):
            raise ValueError(f"The H100 H3 profile uses an FP8-F32 DiT and video VAE and an FP8-SGL text encoder. Incompatible {key}={value}")
    selected = {}
    for role, paths in h3_fp8_files(package).items():
        choice = quant.get(role, "Auto")
        if choice != "Auto":
            path = get_model_base_path() / choice
            if path not in paths:
                raise ValueError(f"{choice} is not a {role} checkpoint in the selected package {package.name}")
        elif len(paths) == 1:
            path = paths[0]
        elif not paths:
            raise FileNotFoundError(f"Missing {role} in {package} or {package / 'quantized'}")
        else:
            names = ", ".join(path.name for path in paths)
            raise ValueError(f"Select {role} in LightX2V Quantization for {package.name}. Found {names}")
        selected[role] = str(path)
    dit = Path(selected["dit_fp8"])
    prefix = dit.name[: -len("_fp8_f32_accum.safetensors")]
    originals = {p for parent in (package, dit.parent) for p in (parent / f"{prefix}_bf16.pt", parent / f"{prefix}.pt") if p.is_file()}
    if len(originals) > 1:
        raise ValueError(f"Multiple matching original DiTs for {dit.name}: {', '.join(str(p) for p in sorted(originals))}")
    original = next(iter(originals), None)
    task = inference["task"]
    cache = package / "adaln" / (original.stem if original else f"{prefix}_bf16")
    # The upstream causal cache name contains the schedule, but no checkpoint identity.
    profile = f"{task}_04steps_shift_5.0_3.0"
    cached = (cache / "minimax_h3_causal" / profile / "manifest.json").is_file() and inference["infer_steps"] == 4
    config = _startup_config(task, str(base), str(original or dit), **selected, adaln_cache_dir=str(cache) if cached else "")
    config["infer_steps"] = inference["infer_steps"]
    config["attn_type"] = inference["attention_type"]
    return config


@contextmanager
def h3_media_paths(images, audio):
    with tempfile.TemporaryDirectory() as inputs:
        handler = ImageFileHandler()
        paths = [handler.save(frame, str(Path(inputs) / f"ref_{i}.png")) for i, frame in enumerate(images)]
        yield paths, AudioFileHandler().save(audio, str(Path(inputs) / "audio.wav"))


class LightX2VMiniMaxH3CausalLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "task": (["refa2v", "refa2av"], {"tooltip": "Use driving audio (refa2v) or generate audio from a voice reference (refa2av)."}),
                "base_model": ("STRING", {"default": "SekoTalk-H3-1125"}),
                "dit_original": ("STRING", {"default": "", "tooltip": "Leave blank for a prequantized FP8 DiT."}),
                "dit_fp8": ("STRING", {"default": "SekoTalk-H3-1125/quantized/Sekotalk_H3_1125_fp8_f32_accum.safetensors"}),
                "text_encoder_fp8": ("STRING", {"default": "SekoTalk-H3-1125/quantized/minimax_h3_text_encoder_fp8_sgl.safetensors"}),
                "video_vae_fp8": ("STRING", {"default": "SekoTalk-H3-1125/quantized/minimax_h3_video_vae_fp8_f16_accum_bias_fp16.safetensors"}),
            },
            "optional": {
                "adaln_cache_dir": ("STRING", {"default": "", "tooltip": "Optional AdaLN cache root built for this exact checkpoint and task."}),
            },
        }

    RETURN_TYPES = ("LIGHTX2V_H3_CAUSAL_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "LightX2V/MiniMax-H3"

    def load(self, task, base_model, dit_original, dit_fp8, text_encoder_fp8, video_vae_fp8, adaln_cache_dir=""):
        config = _startup_config(task, base_model, dit_original, dit_fp8, text_encoder_fp8, video_vae_fp8, adaln_cache_dir)
        return (make_runner_handle(config, task=task),)


class LightX2VMiniMaxH3CausalSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("LIGHTX2V_H3_CAUSAL_MODEL",),
                "reference_image": ("IMAGE",),
                "audio": ("AUDIO",),
                "prompt": ("STRING", {"multiline": True, "default": "A person looks toward the camera and speaks."}),
                "width": ("INT", {"default": 512, "min": 32, "step": 32}),
                "height": ("INT", {"default": 512, "min": 32, "step": 32}),
                "num_frames": ("INT", {"default": 56, "min": 22, "step": 17, "tooltip": "22, 39, 56, … frames at 24 fps."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "filename_prefix": ("STRING", {"default": "lightx2v_h3_causal/H3"}),
            },
            "optional": {
                "motions": ("STRING", {"default": "", "multiline": True, "tooltip": 'Optional timed cues, e.g. [{"frame":0,"text":"Nod slowly."}]'}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename",)
    FUNCTION = "sample"
    CATEGORY = "LightX2V/MiniMax-H3"

    def sample(self, model, reference_image, audio, prompt, width, height, num_frames, seed, filename_prefix, motions=""):
        if not prompt.strip():
            raise ValueError("MiniMax-H3 requires a global prompt")
        if min(width, height) <= 0 or width % 32 or height % 32 or num_frames < 22 or (num_frames - 5) % 17:
            raise ValueError("Width and height must be multiples of 32; use 22, 39, 56, … frames")
        cues = json.loads(motions) if motions.strip() else None
        progress = ProgressBar(100)

        def on_progress(current, total):
            throw_exception_if_processing_interrupted()
            progress.update_absolute(int(current), int(total))

        with active_lightx2v_request(), h3_media_paths(reference_image, audio) as (image_paths, audio_path):
            runner = get_runner(model)
            path, filename, subfolder = _prepare_output_video(filename_prefix, width, height)
            # Publish only completed clips, on the same filesystem as the temporary MP4.
            with tempfile.TemporaryDirectory(dir=path.parent) as staging:
                clip = Path(staging) / "clip.mp4"
                runner.set_progress_callback(on_progress)
                try:
                    run_request(
                        runner,
                        {
                            "task": model["task"],
                            "image_path": image_paths,
                            "audio_path": audio_path,
                            "prompt": prompt,
                            "motions": cues,
                            "size": [height, width],
                            "num_frames": num_frames,
                            "seed": seed,
                            "save_result_path": str(clip),
                        },
                    )
                    clip.replace(path)
                finally:
                    runner.set_progress_callback(None)
        return (str(Path(subfolder) / filename),)
