# coding: utf-8

import json
from pathlib import Path
from typing import Dict, List

import folder_paths


def get_model_base_path() -> Path:
    models_base = folder_paths.models_dir
    lightx2v_path = Path(models_base) / "lightx2v"
    if not lightx2v_path.exists():
        lightx2v_path.mkdir(parents=True, exist_ok=True)
    return lightx2v_path


def scan_models() -> List[str]:
    models = []
    base_path = get_model_base_path()

    if base_path.exists():
        for item in base_path.iterdir():
            if item.is_dir() and item.name != "loras":
                models.append(item.name)

    models.sort()

    return ["None"] + models if models else ["None"]


def h3_fp8_files(package: Path):
    """Index FP8 files in this package without walking the sharded base model."""
    files = {"dit_fp8": [], "text_encoder_fp8": [], "video_vae_fp8": []}
    for directory in (package, package / "quantized"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.safetensors")):
            name = path.name.lower()
            if "fp8" not in name or not path.is_file():
                continue
            if "text_encoder" in name and "sgl" in name:
                files["text_encoder_fp8"].append(path)
            elif "video_vae" in name:
                files["video_vae_fp8"].append(path)
            elif name.endswith("_fp8_f32_accum.safetensors"):
                files["dit_fp8"].append(path)
    return files


def h3_fp8_choices():
    root = get_model_base_path()
    choices = {key: ["Auto"] for key in ("dit_fp8", "text_encoder_fp8", "video_vae_fp8")}
    for package in sorted(root.iterdir()):
        if package.is_dir() and package.name != "loras":
            for key, paths in h3_fp8_files(package).items():
                choices[key].extend(str(path.relative_to(root)) for path in paths)
    return choices


def h3_base_directory(package: Path):
    for base in (package, package / "base", package / "MiniMax-H3-Ref2VA-Diffusers"):
        if (base / "transformer_ref/config.json").is_file() and (base / "audio_vae").is_dir():
            return base
    return None


def auto_h3_package():
    root = get_model_base_path()
    candidates = sorted(p.name for p in root.iterdir() if p.is_dir() and h3_base_directory(p) and h3_fp8_files(p)["dit_fp8"])
    if len(candidates) == 1:
        return str(root / candidates[0])
    if candidates:
        raise ValueError(f"Select model_name in LightX2V Inference Config. Available H3 packages: {', '.join(candidates)}")
    raise FileNotFoundError(
        f"No H3 causal package found under {root}. Add the Diffusers base and FP8 weights, or select a package to check its files."
    )


def support_model_cls_list() -> List[str]:
    """Return model classes understood by the bundled LightX2V revision.

    The retired ``*_distill`` entries are kept as compatibility aliases for saved
    ComfyUI workflows.  The current LightX2V runner registry uses the base Wan
    class plus ``distill_method`` instead; ``bridge.translator.inference``
    canonicalizes those aliases before the runner is built.
    """
    return [
        "wan2.1",
        "wan2.1_vace",
        "seko_talk",
        "seko_talk_ar",
        "wan2.2_moe",
        "wan2.2",
        "wan2.2_s2v",
        "qwen_image",
        "minimax_h3_causal",
        "seedvr2",
        # Legacy workflow values; normalized before build_runner().
        "wan2.1_distill",
        "wan2.1_mean_flow_distill",
        "wan2.2_moe_distill",
    ]


def get_loras_models(model_path: Path) -> List[str]:
    loras = []
    if model_path.exists():
        for item in model_path.iterdir():
            if item.is_file():
                if item.suffix.lower() in [".safetensors", ".pt", ".pth", ".ckpt"]:
                    loras.append(item.name)
    return loras


def scan_loras() -> List[str]:
    base_path = get_model_base_path()
    loras_path = base_path / "loras"
    loras = get_loras_models(loras_path)

    models_base = folder_paths.models_dir
    loras_path = Path(models_base) / "loras"

    loras2 = get_loras_models(loras_path)
    loras.extend(loras2)

    loras.sort()

    return ["None"] + loras if loras else ["None"]


def get_model_full_path(model_name: str) -> str:
    if model_name == "None" or not model_name:
        return ""

    base_path = get_model_base_path()
    model_path = base_path / model_name

    if model_path.exists():
        return str(model_path)
    return ""


def get_lora_full_path(lora_name: str) -> str:
    if lora_name == "None" or not lora_name:
        return ""

    base_path = get_model_base_path()
    lora_path = base_path / "loras" / lora_name

    if lora_path.exists():
        return str(lora_path)

    models_base = folder_paths.models_dir
    loras_path = Path(models_base) / "loras" / lora_name

    if loras_path.exists():
        return str(loras_path)

    return ""


def get_model_info(model_name: str) -> Dict:
    if model_name == "None" or not model_name:
        return {}

    base_path = get_model_base_path()
    config_path = base_path / model_name / "config.json"

    if config_path.exists():
        with open(config_path, "r") as f:
            return json.load(f)
    return {}
