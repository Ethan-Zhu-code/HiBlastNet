from typing import Dict, List, Optional, Tuple, Union

import torch


def read_checkpoint(checkpoint_path, device, weights_only=False):
    load_kwargs = {"map_location": device}
    try:
        return torch.load(checkpoint_path, weights_only=weights_only, **load_kwargs)
    except TypeError:
        return torch.load(checkpoint_path, **load_kwargs)


def selected_weight_kind(checkpoint):
    if not isinstance(checkpoint, dict):
        return "raw"
    kind = checkpoint.get("selection_weight_kind")
    if kind is None:
        # Older training checkpoints used EMA for validation without recording it.
        ema_state = checkpoint.get("ema_state")
        kind = "ema" if isinstance(ema_state, dict) and isinstance(ema_state.get("ema"), dict) else "raw"
    if kind not in {"raw", "ema"}:
        raise ValueError(f"Unsupported selection_weight_kind: {kind}")
    return kind


def extract_state_dict(checkpoint, weights="selected"):
    if weights not in {"selected", "raw", "ema"}:
        raise ValueError(f"Unsupported weights selection: {weights}")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        kind = selected_weight_kind(checkpoint) if weights == "selected" else weights
        if kind == "ema":
            ema_state = checkpoint.get("ema_state")
            if not isinstance(ema_state, dict) or not isinstance(ema_state.get("ema"), dict):
                raise ValueError("EMA weights were requested but are missing from the checkpoint")
            return ema_state["ema"]
        return checkpoint["state_dict"]
    if weights == "ema":
        raise ValueError("EMA weights were requested from a raw state dict")
    return checkpoint


def normalize_checkpoint(checkpoint, default_model_name=None):
    if isinstance(checkpoint, dict):
        return checkpoint

    normalized = {"state_dict": checkpoint}
    if default_model_name is not None:
        normalized["model_name"] = default_model_name
    return normalized


def get_checkpoint_model_identity(checkpoint, *, default_model_name=None, default_deploy=False):
    checkpoint = normalize_checkpoint(checkpoint, default_model_name=default_model_name)
    model_name = checkpoint.get("model_name", default_model_name)
    model_deploy = bool(checkpoint.get("model_deploy", default_deploy))
    return model_name, model_deploy


def load_state_dict_into_model(model, checkpoint, strict=True, weights="selected"):
    state_dict = extract_state_dict(checkpoint, weights=weights)
    if model.__class__.__name__ == "UNet" and "inc.double_conv.0.weight" in state_dict:
        # The archived model used explicit down1 ... up4 names. Our equivalent
        # implementation uses ModuleLists. Never match weights by iteration order.
        prefixes = {"inc.double_conv.": "stem.", "outc.conv.": "classifier."}
        for block in range(4):
            prefixes[f"down{block + 1}.maxpool_conv.1.double_conv."] = f"encoder.{block}.1."
            prefixes[f"up{block + 1}.up."] = f"decoder.{block}.upsample."
            prefixes[f"up{block + 1}.conv.double_conv."] = f"decoder.{block}.fuse."
        mapped = {}
        for key, value in state_dict.items():
            new = next((prefixes[p] + key[len(p) :] for p in prefixes if key.startswith(p)), key)
            if new in mapped:
                raise ValueError(f"Ambiguous U-Net checkpoint key: {key}")
            mapped[new] = value
        state_dict = mapped
    model.load_state_dict(state_dict, strict=strict)
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    return model, metadata


def load_checkpoint_into_model(
    model, checkpoint_path, device, weights_only=False, strict=True, weights="selected"
):
    checkpoint = read_checkpoint(checkpoint_path, device=device, weights_only=weights_only)
    return load_state_dict_into_model(model, checkpoint, strict=strict, weights=weights)


def extract_logits(
    model_output: Union[torch.Tensor, Dict[str, torch.Tensor], List[torch.Tensor], Tuple[torch.Tensor, ...]],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if isinstance(model_output, dict):
        if "logits" in model_output:
            return model_output["logits"], model_output.get("aux")
        if "out" in model_output:
            return model_output["out"], model_output.get("aux")
        if not model_output:
            raise ValueError("Model returned an empty output dictionary")
        return next(iter(model_output.values())), model_output.get("aux")
    if isinstance(model_output, (list, tuple)):
        return model_output[-1], None
    return model_output, None
