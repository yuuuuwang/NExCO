# NExCO

NExCO is a PyTorch implementation for neural combinatorial optimization with mask-based transition-to-tour generation and rewrite. The code supports three routing and graph optimization benchmarks:

- Traveling Salesman Problem (TSP)
- Capacitated Vehicle Routing Problem (CVRP)
- Maximum Independent Set (MIS)

The repository includes training and evaluation entry points, pretrained checkpoints, and example test datasets for TSP and CVRP.

<p align="center">
  <img src="assets/pipeline.png" width="95%" alt="NExCO pipeline">
</p>

## Highlights

- One unified `train.py` entry point for training and evaluation.
- Supported tasks: `tsp`, `cvrp`, and `mis`.
- Consistency-style training and inference with local rewrite.
- Pretrained checkpoints for TSP, CVRP, and MIS under `ckpts/`.
- Ready-to-run scripts under `scripts/`.

## Repository Structure

```text
NExCO-main/
├── train.py                         # Main training and evaluation entry
├── diffusion/
│   ├── co_datasets/                 # TSP, CVRP, and MIS dataset loaders
│   ├── consistency/                 # Task-specific consistency trainers/inference
│   ├── models/                      # GNN and Transformer backbones
│   └── utils/                       # Schedulers, decoders, local search helpers
├── scripts/                         # Training and testing scripts
├── data/
│   ├── tsp_test/                    # TSP evaluation files
│   └── test_dataset/cvrp/           # CVRP evaluation files
├── ckpts/                           # Pretrained checkpoints
└── assets/                          # Figures used in this README
```

## Installation

NExCO uses the same software environment as [T2TCO](https://github.com/Thinklab-SJTU/T2TCO). The recommended setup is to create the conda environment from T2TCO's `environment.yml`, then use that environment to run this repository.

```bash
git clone https://github.com/Thinklab-SJTU/T2TCO.git
cd T2TCO
conda env create -f environment.yml
conda activate t2tco
```

T2TCO also notes that TSP experiments require compiling the Cython heatmap-merging extension. Build the equivalent extension in this repository:

```bash
cd /path/to/NExCO-main
cd diffusion/utils/cython_merge
python setup.py build_ext --inplace
```

This repository also includes CVRP local-search code. If the prebuilt artifacts do not match your platform, rebuild them:

```bash
cd /path/to/NExCO-main
cd diffusion/utils/local_search/c_classic
make
```

## Quick Start

Run all commands from the repository root:

```bash
cd NExCO-main
```

### Evaluate TSP

```bash
bash scripts/test_tsp100.sh
bash scripts/test_tsp500.sh
bash scripts/test_tsp1000.sh
```

Or run a single command manually:

```bash
python train.py \
  --task tsp \
  --do_test \
  --storage_path ./ \
  --test_split data/tsp_test/tsp100_concorde_7.75585.txt \
  --ckpt_path ckpts/tsp100.ckpt \
  --consistency \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --rewrite_steps 5 \
  --rewrite_iterations 0 \
  --rewrite_ratio 0.1 \
  --m1 0.9 \
  --m2 0.7 \
  --two_opt_iterations 5000 \
  --offline
```

### Evaluate CVRP

```bash
bash scripts/test_cvrp50.sh
bash scripts/test_cvrp100.sh
bash scripts/test_cvrp200.sh
```

Example manual command:

```bash
python train.py \
  --task cvrp \
  --do_test \
  --storage_path ./ \
  --test_split data/test_dataset/cvrp/cvrp100_hgs-20s_15.563.txt \
  --ckpt_path ckpts/cvrp100.ckpt \
  --consistency \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --rewrite_steps 1 \
  --rewrite_iterations 5 \
  --rewrite_ratio 0.4 \
  --m1 0.4 \
  --m2 0.5 \
  --two_opt_iterations 1 \
  --offline
```

### Evaluate MIS

```bash
bash scripts/test_miser.sh
bash scripts/test_misrb.sh
```

## Training

Training scripts are provided for each task and problem size:

```bash
# TSP
bash scripts/train_tsp100.sh
bash scripts/train_tsp500.sh
bash scripts/train_tsp1000.sh

# CVRP
bash scripts/train_cvrp50.sh
bash scripts/train_cvrp100.sh
bash scripts/train_cvrp200.sh

# MIS
bash scripts/train_er.sh
bash scripts/train_misrb.sh
bash scripts/train_misrb_large.sh
```

Most training scripts were written for a SLURM cluster. For local training, remove the `#SBATCH` lines and replace `srun python train.py` with `python train.py`.

## Citation

If this repository is useful for your research, please cite the corresponding paper. 
```
@inproceedings{wang2026nexco,
  title={Nexco: Native solution expansion for diffusion-based combinatorial optimization},
  author={Wang, Yu and Li, Yang and Ma, Jiale and Yan, Junchi and Chang, Yi},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026}
}
```