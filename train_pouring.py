"""
Modal-based finetuning pipeline for NVIDIA GR00T-N1.6-3B.
Configured for: LeRobot-worldwide-hackathon/91-AM-PM-pouring-liquid
- Single SO-101 arm (6 DOF)
- Two cameras: top + gripper

Usage:
    modal run train_pouring.py --steps 5000
"""

import hashlib
import json
import os
import re
import subprocess
import time
import modal


def parse_training_log(line: str) -> dict | None:
    """Parse a GR00T training log line into a metrics dict."""
    step_match = re.search(r"[Ss]tep[:\s]+(\d+)", line)
    loss_match = re.search(r"[Ll]oss[:\s]+([\d.]+)", line)
    lr_match = re.search(r"[Ll][Rr][:\s]+([\d.e-]+)", line)

    if step_match and loss_match:
        metrics = {
            "step": int(step_match.group(1)),
            "loss": float(loss_match.group(1)),
        }
        if lr_match:
            metrics["lr"] = float(lr_match.group(1))
        return metrics
    return None


app = modal.App("groot-pouring-finetune")

# Create persistent volumes for outputs and HuggingFace cache
outputs_volume = modal.Volume.from_name("groot-outputs", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("groot-hf-cache", create_if_missing=True)

# Pre-built flash-attn wheel for torch 2.7 + CUDA 12.6 + Python 3.10
# From community repo: mjun0812/flash-attention-prebuild-wheels
FLASH_ATTN_WHEEL = (
    "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/"
    "v0.0.8/flash_attn-2.7.4.post1+cu126torch2.7-cp310-cp310-linux_x86_64.whl"
)

image = (
    modal.Image.from_registry(
        # Use CUDA 12.6 to match the flash-attn wheel
        "nvidia/cuda:12.6.2-devel-ubuntu22.04",
        add_python="3.10",
    )
    .apt_install(
        "git",
        "cmake",
        "build-essential",
        "ffmpeg",
        "libsm6",
        "libxext6",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "ninja-build",
    )
    .pip_install("uv")
    # 1) Install GPU PyTorch 2.7 from the cu126 index (fast, no build)
    .run_commands(
        "uv pip install --system --index-url https://download.pytorch.org/whl/cu126 "
        "'torch==2.7.0+cu126'"
    )
    # 2) Install the matching prebuilt flash-attn wheel (no build)
    .run_commands(
        f"uv pip install --system '{FLASH_ATTN_WHEEL}'"
    )
    # 3) Install build dependencies and pinned packages FIRST
    # This ensures we control the exact versions, especially transformers==4.51.3
    # to avoid the VideoInput import error (https://github.com/NVIDIA/Isaac-GR00T/issues/513)
    .run_commands(
        "uv pip install --system "
        "'transformers==4.51.3' "
        "'numpy==1.26.4' "
        "'accelerate' "
        "'datasets' "
        "'huggingface_hub' "
        "'safetensors' "
        "'tokenizers' "
        "'sentencepiece' "
        "'pillow' "
        "'opencv-python' "
        "'albumentations' "
        "'av' "
        "'scipy' "
        "'einops' "
        "'diffusers' "
        "'timm' "
        "'wandb' "
        "packaging ninja setuptools wheel psutil"
    )
    # 4) Clone Isaac-GR00T repo
    .run_commands(
        "git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T /groot"
    )
    # 5) Install GR00T WITHOUT deps - prevents it from pulling conflicting versions
    # wheel is already installed from step 3, so editable install will work
    .run_commands(
        "cd /groot && uv pip install --system --no-build-isolation --no-deps -e ."
    )
)

# Modality config for single SO-101 arm with dual cameras (top + gripper)
# Dataset: LeRobot-worldwide-hackathon/91-AM-PM-pouring-liquid
SINGLE_ARM_DUAL_CAM_CONFIG = '''
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig,
)

# Single SO-101 arm with top and gripper cameras
single_arm_config = {
    "video": ModalityConfig(
        delta_indices=[0], 
        modality_keys=["top", "gripper"]  # Two cameras
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["arm", "gripper"],  # 5 arm joints + 1 gripper
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),  # Action chunking horizon
        modality_keys=["arm", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(single_arm_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
'''

# Modality JSON mapping for the dataset
# Maps GR00T's expected keys to the actual dataset columns
# Format: {"start": start_idx, "end": end_idx} for joint groups
# Video/Annotation format: {"original_key": "column_name"}
MODALITY_JSON = '''{
  "state": {
    "arm": {"start": 0, "end": 5},
    "gripper": {"start": 5, "end": 6}
  },
  "action": {
    "arm": {"start": 0, "end": 5},
    "gripper": {"start": 5, "end": 6}
  },
  "video": {
    "top": {"original_key": "observation.images.top"},
    "gripper": {"original_key": "observation.images.gripper"}
  },
  "annotation": {
    "human.task_description": {"original_key": "task_index"}
  }
}'''


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=6 * 60 * 60,  # 6 hours
    volumes={
        "/outputs": outputs_volume,
        "/root/.cache/huggingface": hf_cache_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(
    dataset: str,
    steps: int = 5000,
    batch_size: int = 32,
    job_name: str = "pouring_finetune",
    learning_rate: float = 1e-4,
):
    """Run GR00T finetuning for pouring task."""
    
    # Sanity check: verify torch and flash_attn are correctly installed
    import torch
    print("=" * 60)
    print("Environment Check")
    print("=" * 60)
    print(f"  torch: {torch.__version__}")
    print(f"  cuda available: {torch.cuda.is_available()}")
    print(f"  cuda version: {torch.version.cuda}")
    
    import flash_attn
    print(f"  flash_attn: {flash_attn.__version__}")
    
    import transformers
    from transformers import image_utils
    print(f"  transformers: {transformers.__version__}")
    print(f"  has image_utils.VideoInput: {hasattr(image_utils, 'VideoInput')}")
    
    print("=" * 60)

    output_dir = f"/outputs/{job_name}"
    os.makedirs(output_dir, exist_ok=True)

    # Write modality config
    config_path = f"{output_dir}/single_arm_config.py"
    with open(config_path, "w") as f:
        f.write(SINGLE_ARM_DUAL_CAM_CONFIG)

    modality_path = f"{output_dir}/modality.json"
    with open(modality_path, "w") as f:
        f.write(MODALITY_JSON)

    # Download dataset
    dataset_path = f"{output_dir}/dataset"
    print(f"Downloading dataset: {dataset}")
    subprocess.run(
        [
            "huggingface-cli",
            "download",
            dataset,
            "--repo-type",
            "dataset",
            "--local-dir",
            dataset_path,
        ],
        check=True,
    )

    # Copy modality.json to dataset meta folder (required by GR00T)
    dataset_modality_path = f"{dataset_path}/meta/modality.json"
    os.makedirs(f"{dataset_path}/meta", exist_ok=True)
    with open(dataset_modality_path, "w") as f:
        f.write(MODALITY_JSON)
    print(f"Wrote modality config to {dataset_modality_path}")

    # Build training command
    cmd = [
        "python",
        "/groot/gr00t/experiment/launch_finetune.py",
        "--base_model_path",
        "nvidia/GR00T-N1.6-3B",
        "--dataset_path",
        dataset_path,
        "--modality_config_path",
        config_path,
        "--embodiment_tag",
        "NEW_EMBODIMENT",
        "--num_gpus",
        "1",
        "--output_dir",
        f"{output_dir}/checkpoints",
        "--max_steps",
        str(steps),
        "--global_batch_size",
        str(batch_size),
        "--learning_rate",
        str(learning_rate),
        "--save_steps",
        "500",
        "--save_total_limit",
        "5",
        "--warmup_ratio",
        "0.05",
        "--dataloader_num_workers",
        "4",
    ]

    print(f"Running: {' '.join(cmd)}")

    # Run with output capture for JSON logging
    metrics_log = []
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/groot"
    )

    for line in process.stdout:
        print(line, end="")
        metrics = parse_training_log(line)
        if metrics:
            metrics_log.append(metrics)

    process.wait()

    # Save metrics to JSON
    log_path = f"{output_dir}/training_log.json"
    with open(log_path, "w") as f:
        json.dump(metrics_log, f, indent=2)

    print(f"Saved training metrics to {log_path}")

    # Commit the volumes to persist outputs
    outputs_volume.commit()
    hf_cache_volume.commit()

    return process.returncode


@app.local_entrypoint()
def main(
    dataset: str = "LeRobot-worldwide-hackathon/91-AM-PM-pouring-liquid",
    steps: int = 5000,
    batch_size: int = 32,
    job_name: str = "pouring_finetune",
    learning_rate: float = 1e-4,
):
    """Local entrypoint for running GR00T finetuning on Modal."""

    # Generate unique run ID from timestamp
    run_hash = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    unique_job_name = f"{job_name}_{run_hash}"

    print("=" * 60)
    print("GR00T Finetuning for Water Pouring Task")
    print("=" * 60)
    print(f"  Dataset: {dataset}")
    print(f"  Robot: SO-101 (single arm, 6 DOF)")
    print(f"  Cameras: top + gripper")
    print(f"  Steps: {steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Job name: {unique_job_name}")
    print("=" * 60)

    return_code = train.remote(
        dataset=dataset,
        steps=steps,
        batch_size=batch_size,
        job_name=unique_job_name,
        learning_rate=learning_rate,
    )

    if return_code == 0:
        print("\n" + "=" * 60)
        print("Training completed successfully!")
        print(f"Outputs saved to Modal volume: groot-outputs/{unique_job_name}/")
        print("=" * 60)
    else:
        print(f"\nTraining failed with return code: {return_code}")

    return return_code
