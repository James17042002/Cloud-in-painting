import os
import subprocess
import sys

"""
HPC Baseline Training & Evaluation Driver

This script automates the full baseline pipeline:
1. Trains a pix2pix model on the 16,000 image cloud dataset.
2. Evaluates the final model on the 4,000 image validation set.
3. Computes PSNR and SSIM.

Environment:
- Ensures Protocol Buffers bypass is active.
- Automatically handles 'mps' on Mac or 'cuda' on HPC.

Usage:
    python train_baseline.py
"""

# Protocol Buffers bypass for wandb/protobuf compatibility
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

def run_command(cmd_list):
    """Execute a system command and pipe output to terminal."""
    print(f"\n[EXEC] {' '.join(cmd_list)}")
    try:
        # We use 'python' assuming it maps to the correct environment
        subprocess.run(cmd_list, check=True)
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] Command failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")
        sys.exit(0)

def main():
    # --- STEP 1: TRAINING ---
    # We use 10 epochs of constant learning rate + 10 epochs of decay.
    # Batch size 4 is a safe baseline for standard HPC V100/A100 GPUs.
    train_cmd = [
        sys.executable, "pytorch-CycleGAN-and-pix2pix/train.py",
        "--dataroot", ".",
        "--name", "cloud_baseline",
        "--model", "pix2pix",
        "--dataset_mode", "cloud",
        "--batch_size", "4",
        "--n_epochs", "10",
        "--n_epochs_decay", "10",
        "--save_epoch_freq", "5",
        "--no_html",             # Disable HTML visualizer for speed on HPC
    ]

    print("\n" + "="*50)
    print("   STARTING PHASE 1: BASELINE TRAINING")
    print("="*50)
    run_command(train_cmd)

    # --- STEP 2: EVALUATION ---
    # After training completes, we evaluate the 'latest' checkpoint 
    # on the validation split using our new evaluate.py script.
    eval_cmd = [
        sys.executable, "pytorch-CycleGAN-and-pix2pix/evaluate.py",
        "--dataroot", ".",
        "--name", "cloud_baseline",
        "--model", "pix2pix",
        "--dataset_mode", "cloud",
        "--epoch", "latest"
    ]

    print("\n" + "="*50)
    print("   STARTING PHASE 2: QUANTITATIVE EVALUATION")
    print("="*50)
    run_command(eval_cmd)

    print("\n" + "="*50)
    print("   BASELINE PIPELINE COMPLETE")
    print("="*50)
    print("Your models are saved in: checkpoints/cloud_baseline/")
    print("Evaluation report saved in: checkpoints/cloud_baseline/eval_results_latest.txt")

if __name__ == "__main__":
    main()
