"""Unified Python config loading and checkpoint config validation for R2."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import math
import os
import pprint

CONFIG_VERSION = 5
SECTIONS = ("experiment", "model", "data", "train", "loss", "test", "runtime")
SUPPORTED_DATASETS = ("3dmatch", "kitti")


class ConfigError(ValueError):
    pass


def get_dataset_type(config: dict) -> str:
    dataset = str(config.get("data", {}).get("dataset", "3dmatch")).lower()
    if dataset not in SUPPORTED_DATASETS:
        raise ConfigError(
            f"Unsupported data.dataset={dataset!r}; expected one of {SUPPORTED_DATASETS}"
        )
    return dataset


def _validate_common(config: dict, model_cls=None) -> None:
    missing = [section for section in SECTIONS if section not in config]
    if missing:
        raise ConfigError(f"Missing config sections: {missing}")
    if model_cls is not None:
        parameters = set(inspect.signature(model_cls.__init__).parameters) - {"self"}
        model_keys = set(config["model"])
        if model_keys != parameters:
            raise ConfigError(
                f"Model config keys must be {sorted(parameters)}, got {sorted(model_keys)}"
            )
    if config["model"]["local_backbone"] != "spconv":
        raise ConfigError("Set model.local_backbone to spconv.")
    deep_supervision_layers = config["model"]["deep_supervision_layers"]
    if not isinstance(deep_supervision_layers, (list, tuple)):
        raise ConfigError("model.deep_supervision_layers must be a list or tuple")
    if any(
        not isinstance(layer, int) or isinstance(layer, bool)
        for layer in deep_supervision_layers
    ):
        raise ConfigError("model.deep_supervision_layers must contain only integers")
    if list(deep_supervision_layers) != sorted(set(deep_supervision_layers)):
        raise ConfigError("model.deep_supervision_layers must be sorted and unique")
    transformer_layers = int(config["model"]["transformer_layers"])
    if any(
        layer < 1 or layer >= transformer_layers for layer in deep_supervision_layers
    ):
        raise ConfigError(
            "model.deep_supervision_layers must be positive and precede the final layer"
        )

    loss_cfg = config["loss"]
    supported = {
        "lambda_mse",
        "lambda_union_angle",
        "union_k",
        "union_radius",
        "union_min_edge",
        "union_angle_tol",
        "deep_supervision",
    }
    unknown = set(loss_cfg) - supported
    if unknown:
        raise ConfigError(f"Unknown loss options: {sorted(unknown)}")

    for key in ("lambda_mse", "lambda_union_angle"):
        value = loss_cfg.get(key, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"loss.{key} must be a number")
        if float(value) < 0.0:
            raise ConfigError(f"loss.{key} must be non-negative")

    auxiliary = loss_cfg["deep_supervision"]
    if set(auxiliary) != {"enabled", "layers", "betas"}:
        raise ConfigError("deep_supervision needs enabled, layers and betas")
    if list(auxiliary["layers"]) != list(deep_supervision_layers):
        raise ConfigError("Deep supervision layers must match the model")
    if len(auxiliary["betas"]) != len(deep_supervision_layers):
        raise ConfigError("One loss weight is required per auxiliary head")
    if bool(auxiliary["enabled"]) != bool(deep_supervision_layers):
        raise ConfigError("Enable deep supervision exactly when heads are present")
    if any(float(v) <= 0 for v in auxiliary["betas"]):
        raise ConfigError("Auxiliary loss weights must be positive")


def _validate_3dmatch(config: dict) -> None:
    checkpoint = config["test"]["checkpoint"]
    if (
        set(checkpoint) != {"path"}
        or not isinstance(checkpoint["path"], str)
        or not checkpoint["path"]
    ):
        raise ConfigError("test.checkpoint must contain one nonempty path only")
    for benchmark in config["test"]["benchmarks"]:
        if benchmark["benchmark"].lower() not in {"3dmatch", "3dlomatch"}:
            raise ConfigError(f"Unknown benchmark: {benchmark['benchmark']}")
    train_dataset = config["data"]["train_dataset"]
    crop_probability = float(train_dataset.get("crop_probability", 1.0))
    point_keep_ratio = float(train_dataset.get("point_keep_ratio", 1.0))
    if not 0.0 <= crop_probability <= 1.0:
        raise ConfigError("data.train_dataset.crop_probability must be in [0, 1]")
    if not 0.0 < point_keep_ratio <= 1.0:
        raise ConfigError("data.train_dataset.point_keep_ratio must be in (0, 1]")
    crop_min_overlap = float(train_dataset.get("crop_min_overlap_after", 0.1))
    crop_max_overlap = float(train_dataset.get("crop_max_overlap_after", 1.0))
    if not 0.0 <= crop_min_overlap <= crop_max_overlap <= 1.0:
        raise ConfigError(
            "data.train_dataset crop overlap bounds must satisfy "
            "0 <= crop_min_overlap_after <= crop_max_overlap_after <= 1"
        )
    planar_crop_enabled = bool(train_dataset.get("augmentation_crop", False))
    slab_crop_enabled = bool(train_dataset.get("augmentation_overlap_slab_crop", False))
    if planar_crop_enabled and slab_crop_enabled:
        raise ConfigError(
            "augmentation_crop and augmentation_overlap_slab_crop are mutually exclusive"
        )
    evaluation = config["train"]["evaluation"]
    subset = evaluation.get("subset")
    if (
        not isinstance(subset, str)
        or not subset
        or os.path.basename(subset) != subset
        or any(c in subset for c in "/\\:")
        or subset in {".", ".."}
    ):
        raise ConfigError("Validation subset must be a valid metadata basename")
    acceptance = evaluation.get("acceptance_distance", 0.2)
    if (
        isinstance(acceptance, bool)
        or not isinstance(acceptance, (int, float))
        or not math.isfinite(acceptance)
        or acceptance <= 0
    ):
        raise ConfigError(
            "Validation acceptance_distance must be positive finite meters"
        )
    if type(evaluation.get("batch_size")) is not int or evaluation["batch_size"] < 1:
        raise ConfigError("Validation batch size must be a positive integer.")
    if type(evaluation.get("num_workers")) is not int or evaluation["num_workers"] < 0:
        raise ConfigError("Validation num_workers must be a nonnegative integer")
    val_dataset = config["data"]["val_dataset"]
    if val_dataset.get("use_augmentation", True) or val_dataset.get("rotated", True):
        raise ConfigError("Validation augmentation and rotated must be disabled")
    if "subset" in val_dataset:
        raise ConfigError("Set validation subset only in train.evaluation.subset")
    evaluation_fps = evaluation.get("fps_n_override")
    if evaluation_fps is not None:
        if evaluation_fps != "all" and (
            not isinstance(evaluation_fps, int)
            or isinstance(evaluation_fps, bool)
            or evaluation_fps < 1
        ):
            raise ConfigError(
                "train.evaluation.fps_n_override must be a positive int, 'all', or None"
            )


def _validate_kitti(config: dict) -> None:
    tr, loss = config["train"], config["loss"]
    if config["data"]["test_dataset"].get("use_augmentation", False):
        raise ConfigError("Evaluation augmentation must be disabled")
    aug = config["data"]["train_dataset"].get("geometry_augmentation", {})
    if aug.get("enabled", False):
        if not config["data"]["train_dataset"].get("use_augmentation", False):
            raise ConfigError("Geometry augmentation requires training augmentation")
        for name in (
            "crop_probability",
            "density_probability",
            "cutout_probability",
            "min_overlap",
            "min_relative_overlap",
            "min_total_keep",
        ):
            if not 0.0 <= aug[name] <= 1.0:
                raise ConfigError(f"Invalid augmentation {name}")
        for name in ("crop_keep_range", "density_keep_range", "cutout_remove_range"):
            lo, hi = aug[name]
            if not 0.0 < lo <= hi <= 1.0:
                raise ConfigError(f"Invalid augmentation range {name}")
        if aug["cutout_remove_range"][1] >= 1.0:
            raise ConfigError("Cannot remove all points")
        for name in ("min_points", "overlap_probes", "max_attempts"):
            if type(aug[name]) is not int or aug[name] < 1:
                raise ConfigError(f"Invalid augmentation {name}")
        if not math.isfinite(aug["overlap_radius_m"]) or aug["overlap_radius_m"] <= 0:
            raise ConfigError("Overlap radius must be positive finite meters")
        if aug["min_points"] < config["model"]["fps_n"]:
            raise ConfigError("Minimum retained points must cover FPS budget")
    if tr["evaluation"]["subset"] != "val":
        raise ConfigError("Use the KITTI validation split during training.")
    if tr["optimizer"]["name"] != "AdamW":
        raise ConfigError("Only AdamW is implemented")
    if (
        tr["scheduler"]["name"] != "CosineAnnealingLR"
        or tr["scheduler"]["interval"] != "epoch"
    ):
        raise ConfigError("KITTI uses epoch-wise CosineAnnealingLR")
    for value in (
        tr["num_epochs"],
        config["data"]["loader"]["batch_size_per_gpu"],
        config["runtime"]["log_every"],
    ):
        if type(value) is not int or value < 1:
            raise ConfigError("Epochs, batch size, and log interval must be positive")
    for value in (
        tr["optimizer"]["lr"],
        tr["grad_clip_norm"],
        config["model"]["voxel_size_in"],
        loss["union_radius"],
        loss["union_min_edge"],
        config["test"]["rotation_threshold_deg"],
        config["test"]["translation_threshold_m"],
    ):
        if not math.isfinite(value) or value <= 0:
            raise ConfigError(
                "Geometry, optimizer, and evaluation scales must be positive finite values"
            )


def validate_config(config: dict, model_cls=None) -> None:
    _validate_common(config, model_cls=model_cls)
    dataset_type = get_dataset_type(config)
    if dataset_type == "3dmatch":
        _validate_3dmatch(config)
    elif dataset_type == "kitti":
        _validate_kitti(config)


def load_config(path: str, model_cls=None) -> dict:
    path = ospath(path)
    spec = importlib.util.spec_from_file_location(f"r2_config_{hash(path)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = copy.deepcopy(module.CONFIG)
    validate_config(config, model_cls=model_cls)
    return config


def validate_checkpoint_config(checkpoint: dict, model_cls=None) -> dict:
    """Validate the configuration stored in a full training checkpoint."""
    if checkpoint.get("config_version") != CONFIG_VERSION:
        raise ConfigError(
            f"Checkpoint config_version must be {CONFIG_VERSION}, "
            f"got {checkpoint.get('config_version')}"
        )
    config = copy.deepcopy(checkpoint["config"])
    validate_config(config, model_cls=model_cls)
    return config


def assert_model_configs_equal(expected: dict, actual: dict) -> None:
    if expected != actual:
        raise ConfigError(
            f"Model config differs from checkpoint:\n"
            f"current={pprint.pformat(expected)}\n"
            f"checkpoint={pprint.pformat(actual)}"
        )


def apply_train_overrides(config: dict, args) -> None:
    """Apply CLI options before constructing loaders or saving the run configuration."""
    train = config["train"]
    loader = config["data"]["loader"]
    for option, section, key in (
        ("data_root", config["data"], "dataset_root"),
        ("output_dir", config["experiment"], "output_dir"),
        ("epochs", train, "num_epochs"),
        ("batch_size", loader, "batch_size_per_gpu"),
        ("workers", loader, "num_workers"),
    ):
        value = getattr(args, option, None)
        if value is not None:
            section[key] = value

    resume = getattr(args, "resume", None)
    weight = getattr(args, "weight", None)
    if resume is not None or weight is not None:
        train["resume"], train["init_checkpoint"] = resume, weight
    if train.get("resume") and train.get("init_checkpoint"):
        raise ConfigError("Choose either --resume or --weight.")
    if (
        train["num_epochs"] < 1
        or loader["batch_size_per_gpu"] < 1
        or loader["num_workers"] < 0
    ):
        raise ConfigError("Use positive epochs and batch size, and nonnegative workers.")
    validate_config(config)


def save_config_snapshot(config: dict, save_dir: str) -> None:
    """Save a standalone config with all inherited settings and CLI overrides."""
    os.makedirs(save_dir, exist_ok=True)
    with open(ospath(save_dir, "config_resolved.py"), "w", encoding="utf-8") as file:
        file.write("CONFIG = ")
        file.write(pprint.pformat(config, sort_dicts=False, width=120))
        file.write("\n")


def ospath(*parts: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.join(*parts)))
