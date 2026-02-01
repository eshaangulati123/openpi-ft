"""
Modal-based finetuning pipeline for LeRobot pi0.5 model.

Usage:
    modal run train_pi05.py --dataset lerobot/pusht --steps 10 --batch-size 8
"""

import hashlib
import json
import re
import subprocess
import time
import modal


def parse_training_log(line: str) -> dict | None:
    """Parse a training log line into a metrics dict."""
    # Match pattern: step:N smpl:N ep:N epch:F loss:F grdn:F lr:F updt_s:F data_s:F
    pattern = r"step:(\d+)\s+smpl:(\d+)\s+ep:(\d+)\s+epch:([\d.]+)\s+loss:([\d.]+)\s+grdn:([\d.]+)\s+lr:([\d.e-]+)\s+updt_s:([\d.]+)\s+data_s:([\d.]+)"
    match = re.search(pattern, line)
    if match:
        return {
            "step": int(match.group(1)),
            "samples": int(match.group(2)),
            "episodes": int(match.group(3)),
            "epoch": float(match.group(4)),
            "loss": float(match.group(5)),
            "grad_norm": float(match.group(6)),
            "lr": float(match.group(7)),
            "update_s": float(match.group(8)),
            "data_s": float(match.group(9)),
        }
    return None

app = modal.App("pi05-finetuning")

# Create persistent volumes for outputs and HuggingFace cache
outputs_volume = modal.Volume.from_name("pi05-outputs", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("pi05-hf-cache", create_if_missing=True)

# Build the Docker image with lerobot[pi] installed
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "cmake",
        "build-essential",
        "ffmpeg",
        "libsm6",
        "libxext6",
        "libgl1-mesa-glx",
        "libglib2.0-0",
    )
    .pip_install("uv")
    .run_commands(
        "uv pip install --system 'lerobot[pi] @ git+https://github.com/huggingface/lerobot.git'"
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",  # 80GB VRAM for pi0 (4B params) - needs ~50GB with optimizer states
    timeout=4 * 60 * 60,  # 4 hours
    volumes={
        "/outputs": outputs_volume,
        "/root/.cache/huggingface": hf_cache_volume,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(
    dataset: str,
    steps: int = 3000,
    batch_size: int = 8,
    job_name: str = "pi05_finetune",
):
    """Run lerobot-train for pi0.5 finetuning."""

    # Build the training command
    cmd = [
        "lerobot-train",
        "--policy.type=pi0",
        f"--dataset.repo_id={dataset}",
        "--dataset.episodes=[0,1,2]",  # Use first 3 episodes for testing
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--output_dir=/outputs/{job_name}",
        "--save_freq=500",
        "--log_freq=10",
        "--policy.push_to_hub=false",
        "--policy.use_amp=true",  # Enable mixed precision
        "--policy.gradient_checkpointing=true",  # Reduce memory usage
    ]

    print(f"Running command: {' '.join(cmd)}")

    # Run the training command with real-time output parsing
    metrics_log = []

    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

    for line in process.stdout:
        print(line, end="")  # Echo to console
        metrics = parse_training_log(line)
        if metrics:
            metrics_log.append(metrics)

    process.wait()

    # Save metrics to JSON
    log_path = f"/outputs/{job_name}/training_log.json"
    with open(log_path, "w") as f:
        json.dump(metrics_log, f, indent=2)

    print(f"Saved training metrics to {log_path}")

    # Commit the volumes to persist outputs
    outputs_volume.commit()
    hf_cache_volume.commit()

    return process.returncode


@app.local_entrypoint()
def main(
    dataset: str = "lerobot/pusht",
    steps: int = 3000,
    batch_size: int = 8,
    job_name: str = "pi05_finetune",
):
    """Local entrypoint for running pi0.5 finetuning on Modal."""

    # Generate unique run ID from timestamp
    run_hash = hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    unique_job_name = f"{job_name}_{run_hash}"

    print(f"Starting pi0.5 finetuning on Modal")
    print(f"  Dataset: {dataset}")
    print(f"  Steps: {steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Job name: {unique_job_name}")

    return_code = train.remote(
        dataset=dataset,
        steps=steps,
        batch_size=batch_size,
        job_name=unique_job_name,
    )

    if return_code == 0:
        print("Training completed successfully!")
    else:
        print(f"Training failed with return code: {return_code}")

    return return_code
