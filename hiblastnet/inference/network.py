"""Load a single network and resolve its tile geometry."""

import math

from ..models import build_model_kwargs, get_model
from ..utils.checkpoint import get_checkpoint_model_identity, load_state_dict_into_model
from ..utils.retired import RETIRED_MODEL_OPTIONS


def resolve_tiling(checkpoint, overrides, *, allow_override=False):
    saved = checkpoint.get("inference_tiling") or {}
    legacy_tiles = checkpoint.get("sampler_config") or {}
    defaults = {
        "tile_height": 1024,
        "tile_width": 640,
        "stride_y": 768,
        "stride_x": 480,
        "hann_min_weight": 0.001,
    }
    resolved = {}
    for key, default in defaults.items():
        recorded = saved.get(key, legacy_tiles.get(key))
        requested = overrides.get(key)
        if recorded is not None and requested is not None and requested != recorded and not allow_override:
            raise ValueError(
                f"{key}={requested} conflicts with checkpoint value {recorded}; pass --override-checkpoint-geometry"
            )
        if (
            recorded is None
            and key.startswith("stride")
            and checkpoint.get("dataset_mode") == "full_leaf_online"
        ):
            tile_key = "tile_height" if key == "stride_y" else "tile_width"
            if requested is None and resolved[tile_key] != defaults[tile_key]:
                raise ValueError(f"Legacy checkpoint lacks {key}; specify it explicitly")
        resolved[key] = (
            requested if requested is not None else (recorded if recorded is not None else default)
        )
    if min(resolved["tile_height"], resolved["tile_width"], resolved["stride_y"], resolved["stride_x"]) <= 0:
        raise ValueError("Tile and stride dimensions must be positive")
    if resolved["stride_y"] > resolved["tile_height"] or resolved["stride_x"] > resolved["tile_width"]:
        raise ValueError("Stride cannot exceed tile size")
    if not math.isfinite(resolved["hann_min_weight"]) or not 0 < resolved["hann_min_weight"] <= 1:
        raise ValueError("hann_min_weight must be finite and in (0, 1]")
    return resolved


def model_from_checkpoint(checkpoint, device, model_name=None, num_classes=4, weights="selected"):
    name, deploy = get_checkpoint_model_identity(
        checkpoint, default_model_name=model_name or "gcnet_s", default_deploy=False
    )
    config = checkpoint.get("model_config", {})
    accepted = {
        "gcnet_channels",
        "gcnet_ppm_channels",
        "gcnet_head_channels",
        "gcnet_detail_channels_multiplier",
        "gcnet_multiscale_detail_refinement",
        "gcnet_multiscale_detail_channels",
        "gcnet_multiscale_context_branch",
        "gcnet_multiscale_boundary_fusion",
        "lesion_aux_head",
        "decoder_embed_dim",
        "drop_path_rate",
        # Older checkpoints record disabled research options; they are checked and ignored.
        *RETIRED_MODEL_OPTIONS,
    }
    kwargs = {key: value for key, value in config.items() if key in accepted}
    model = get_model(
        **build_model_kwargs(name=name, num_classes=num_classes, pretrained=False, deploy=deploy, **kwargs)
    ).to(device)
    model, _ = load_state_dict_into_model(model, checkpoint, weights=weights)
    return model.eval()
