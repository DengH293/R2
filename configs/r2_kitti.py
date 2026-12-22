"""KITTI Odometry with 1,500 anchors per scan and a 400-epoch schedule."""

import os

CONFIG = {
    "experiment": {
        "name": "r2_kitti_fps1500_400e",
        "output_dir": "outputs",
        "use_timestamp": True,
    },
    "model": {
        "base_channels": 512,
        "nhead": 8,
        "dim_feedforward": 512,
        "transformer_layers": 16,
        "dropout": 0.0,
        "dec_hidden_dim": 512,
        "voxel_size_in": 0.0025,
        "voxel_coordinate_space": "normalized",
        "fps_n": 1500,
        "attention_sampling": "fps",
        "attention_voxel_size": 0.05,
        "deep_supervision_layers": [4, 8, 12],
        "local_backbone": "spconv",
    },
    "data": {
        "dataset": "kitti",
        "dataset_root": os.environ.get("R2_DATA_ROOT", "data/kitti"),
        "train_dataset": {
            "point_limit": 30000,
            "use_augmentation": True,
            "geometry_augmentation": {
                "enabled": True,
                "crop_probability": 0.3,
                "crop_keep_range": [0.8, 0.95],
                "density_probability": 0.5,
                "density_keep_range": [0.65, 1.0],
                "cutout_probability": 0.3,
                "cutout_remove_range": [0.05, 0.1],
                "min_points": 3000,
                "min_total_keep": 0.5,
                "overlap_radius_m": 0.6,
                "overlap_probes": 2048,
                "min_overlap": 0.3,
                "min_relative_overlap": 0.7,
                "max_attempts": 3,
            },
        },
        "test_dataset": {"point_limit": None, "use_augmentation": False},
        "loader": {"batch_size_per_gpu": 4, "num_workers": 4},
    },
    "train": {
        "num_epochs": 400,
        "optimizer": {"name": "AdamW", "lr": 0.0002, "weight_decay": 0.01},
        "scheduler": {
            "name": "CosineAnnealingLR",
            "interval": "epoch",
            "min_lr": 1e-6,
        },
        "grad_clip_norm": 1.0,
        "evaluation": {"subset": "val", "num_workers": 1},
    },
    "loss": {
        "lambda_mse": 10.0,
        "lambda_union_angle": 1.0,
        "union_k": 64,
        "union_radius": 0.05,
        "union_min_edge": 0.005,
        "union_angle_tol": 0.001,
        "deep_supervision": {
            "enabled": True,
            "layers": [4, 8, 12],
            "betas": [0.025, 0.05, 0.075],
        },
    },
    "test": {
        "checkpoint": {
            "path": os.environ.get("R2_CHECKPOINT", "checkpoints/r2_kitti.pth")
        },
        "save_dir": "outputs/eval_kitti",
        "rotation_threshold_deg": 5.0,
        "translation_threshold_m": 2.0,
        "num_workers": 2,
        "fps_n_override": 1500,
    },
    "runtime": {"seed": 3407, "log_every": 10},
}
