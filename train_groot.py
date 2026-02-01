"""
Modal-based finetuning pipeline for NVIDIA GR00T-N1.6-3B.

Usage:
    modal run train_groot.py --dataset pepijn223/bimanual-so100-handover-cube --steps 5000
"""

import hashlib
import json
import os
import re
import subprocess
import time
import modal


def parse_training_log(line: str) -> dict | None:
    """Parse a GR00T training log line into a metrics dict.

    GR00T uses a format like:
    Step: 100/5000, Loss: 0.1234, LR: 1.0e-4
    """
    # Try to match step and loss patterns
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


app = modal.App("groot-finetuning")

# Create persistent volumes for outputs and HuggingFace cache
outputs_volume = modal.Volume.from_name("groot-outputs", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("groot-hf-cache", create_if_missing=True)

# Build the Docker image with Isaac-GR00T installed
image = (
    modal.Image.debian_slim(python_version="3.10")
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
    # Install torch and build dependencies first (required for flash-attn build)
    .run_commands(
        "uv pip install --system torch packaging ninja setuptools wheel"
    )
    # Clone and install Isaac-GR00T with --no-build-isolation for flash-attn
    .run_commands(
        "git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T /groot",
        "cd /groot && uv pip install --system --no-build-isolation -e .",
    )
)

# Modality config for dual SO-101 with eagle camera
DUAL_SO101_CONFIG = '''
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig,
)

dual_so101_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["top"]),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["left_arm", "left_gripper", "right_arm", "right_gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=["left_arm", "left_gripper", "right_arm", "right_gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(dual_so101_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
'''

MODALITY_JSON = '''{
  "state": {"left_arm": [0,1,2,3,4], "left_gripper": [5], "right_arm": [6,7,8,9,10], "right_gripper": [11]},
  "action": {"left_arm": [0,1,2,3,4], "left_gripper": [5], "right_arm": [6,7,8,9,10], "right_gripper": [11]},
  "video": {"top": "observation.images.top"},
  "annotation": {"task_description": "task_index"}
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
    job_name: str = "groot_finetune",
    learning_rate: float = 1e-4,
):
    """Run GR00T finetuning."""

    output_dir = f"/outputs/{job_name}"
    os.makedirs(output_dir, exist_ok=True)

    # Write modality config
    config_path = f"{output_dir}/dual_so101_config.py"
    with open(config_path, "w") as f:
        f.write(DUAL_SO101_CONFIG)

    modality_path = f"{output_dir}/modality.json"
    with open(modality_path, "w") as f:
        f.write(MODALITY_JSON)

    # Download dataset
    dataset_path = f"{output_dir}/dataset"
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
    dataset: str = "pepijn223/bimanual-so100-handover-cube",
    steps: int = 5000,
    batch_size: int = 32,
    job_name: str = "groot_finetune",
    learning_rate: float = 1e-4,
):
    """Local entrypoint for running GR00T finetuning on Modal."""

    # Generate unique run ID from timestamp
    run_hash = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    unique_job_name = f"{job_name}_{run_hash}"

    print("Starting GR00T finetuning on Modal")
    print(f"  Dataset: {dataset}")
    print(f"  Steps: {steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Job name: {unique_job_name}")

    return_code = train.remote(
        dataset=dataset,
        steps=steps,
        batch_size=batch_size,
        job_name=unique_job_name,
        learning_rate=learning_rate,
    )

    if return_code == 0:
        print("Training completed successfully!")
        print(f"Outputs saved to: groot-outputs/{unique_job_name}/")
    else:
        print(f"Training failed with return code: {return_code}")

    return return_code
