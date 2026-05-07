# Cloud In-Painting (Pix2Pix GAN)

## Project Overview
This repository contains an advanced generative image translation pipeline using the pix2pix GAN architecture to successfully reconstruct and remove cloud occlusions from optical satellite imagery. 

### Key Features
*   **Designed and architected** an advanced generative image translation pipeline using the pix2pix GAN architecture to successfully reconstruct and remove cloud occlusions from optical satellite imagery.
*   **Engineered** a dynamic PyTorch dataset loader utilizing synthetic alpha-blending logic to autonomously generate varying levels of randomized cloud coverage for robust model evaluation.
*   **Executed** a comprehensive ablation study to evaluate multi-modal dependencies, systematically zeroing out input channels to analyze the independent contributions of SAR versus Optical data.
*   **Developed** customized evaluation functions utilizing tensor-level PyTorch convolutions to efficiently compute Structural Similarity Index (SSIM) and Peak Signal-to-Noise Ratio (PSNR).

## Evaluation Results

To comprehensively evaluate the model's performance, an ablation study was conducted across varying levels of cloud coverage (20% to 80%). The models were tested using:
1. **Optical + SAR (Baseline)**
2. **Optical Only**
3. **SAR Only**

The results of this ablation study are presented below:

### Peak Signal-to-Noise Ratio (PSNR)
![PSNR vs Cloudiness](./psnr_vs_cloudiness.png)

### Structural Similarity Index (SSIM)
![SSIM vs Cloudiness](./ssim_vs_cloudiness.png)

## Repository Structure
- `training/`: Scripts and batch files used for training the baseline model and submitting jobs to the HPC cluster.
- `evaluation/`: Scripts and notebooks for running evaluations, visualizing predictions, and computing metrics.
- `dataset_tools/`: Utilities and notebooks for generating cloud masks, checking cloud coverage, and verifying the dataset.
- `pytorch-CycleGAN-and-pix2pix/`: The core pix2pix implementation used as the backbone of the project.
- `A0272484X/`: Final submission directory containing the final evaluation scripts.
