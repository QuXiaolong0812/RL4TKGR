# RL4TKGR

This repository contains the reference implementation of RL4TKGR, a reinforcement learning-based temporal knowledge graph reasoning model for predicting chronic gastritis diagnoses and treatments from longitudinal clinical records.

## Overview

RL4TKGR uses a dual-path policy network to represent historical and non-historical reasoning paths. A dynamic event balance factor weights the two paths during reward aggregation and action scoring. The implementation supports temporal knowledge graph training and time-aware filtered evaluation using mean reciprocal rank (MRR) and Hits@1, Hits@3, and Hits@10.

The repository includes executable training and evaluation code, all command-line hyperparameters used by the implementation, and public benchmark-format datasets for smoke testing the pipeline. The chronic gastritis temporal knowledge graph data used in the study are not included.

## Requirements

- Python 3.10 or later
- PyTorch 2.0 or later
- A CUDA-capable GPU is recommended for full-scale training; CPU execution is available for small-scale checks but may be slow

Install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Install the PyTorch build that matches your operating system and CUDA environment by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The remaining packages can then be installed with `pip install -r requirements.txt`.

## Repository layout

```text
RL4TKGR/
├── data/                 Public benchmark-format datasets for pipeline checks
├── dataset/
│   └── baseDataset.py     Dataset loading and time-aware filter construction
├── model/
│   ├── agent.py           Dual-path policy network and dynamic weight module
│   ├── environment.py     Temporal graph environment and candidate actions
│   ├── episode.py         Rollout and beam-search procedures
│   └── policyGradient.py  Reinforcement-learning objective
├── utils/
│   ├── trainer.py         Training loop and checkpoint saving
│   └── tester.py          Time-aware filtered evaluation
├── main.py                Training and evaluation entry point
├── prediction.py          Evaluation entry point
├── requirements.txt       Python dependencies
└── README.md
```

## Data format

Each dataset directory must contain the following text files:

```text
train.txt
valid.txt
test.txt
stat.txt
```

`train.txt`, `valid.txt`, and `test.txt` contain one temporal knowledge graph quadruple per line:

```text
subject_id relation_id object_id timestamp_id
```

All identifiers are zero-based integers. `stat.txt` contains one line with the number of entities and the number of relations:

```text
number_of_entities number_of_relations
```

Optional serialized caches named `state_actions_space.pkl` can be placed inside the same dataset directory to accelerate candidate-action retrieval. If this file is absent, the environment constructs candidate actions directly from the input quadruples.

## Chronic gastritis data access

The individual-level CG-TKG clinical dataset is not distributed in this repository because it was derived from real-world clinical diagnosis and treatment records and is subject to institutional ethics approval, confidentiality requirements, and hospital data-governance restrictions.

Researchers who require access to data should contact the corresponding author. Requests are subject to review and approval by the source institution and the relevant ethics and data-governance bodies.

## Running the code

Run all commands from the repository root.

Display the available options:

```bash
python main.py --help
```

Train on a dataset directory and evaluate the final model:

```bash
python main.py \
  --do_train --do_test \
  --data_path data/ICEWS14 \
  --save_path outputs/icews14 \
  --seed 42 \
  --batch_size 512 \
  --max_epochs 400 \
  --path_length 3
```

The supplied `ICEWS14` directory is intended as a public-format example. It does not include precomputed action caches, so candidate actions are constructed directly from the input quadruples. The complete experiments reported in the manuscript require an authorized CG-TKG dataset.

Use CUDA when a compatible PyTorch installation and GPU are available:

```bash
python main.py --cuda --do_train --do_test --data_path data/ICEWS14 --save_path outputs/icews14
```

Evaluate a saved checkpoint:

```bash
python prediction.py \
  --data_path data/ICEWS14 \
  --load_model_path outputs/icews14/checkpoint.pth \
  --save_path outputs/icews14_evaluation
```

To reproduce the study configuration with an authorized CG-TKG dataset, point `--data_path` to the supplied dataset directory and use the following settings:

```bash
python main.py \
  --cuda --do_train --do_test \
  --data_path /path/to/authorized/CG-TKG \
  --save_path outputs/cg_tkg \
  --seed 42 \
  --batch_size 512 \
  --lr 0.001 \
  --weight_decay 0.00001 \
  --ent_dim 100 --rel_dim 100 --time_dim 20 \
  --state_dim 100 --hidden_dim 100 \
  --path_length 3 --max_action_num 50 \
  --beam_size 100 --max_epochs 400
```

The implementation uses time-aware filtered ranking. For each query `(subject, relation, timestamp)`, other known objects observed with the same query are excluded before ranking the ground-truth object.

## Reproducibility notes

- `--seed` initializes Python, NumPy, and PyTorch random-number generators. The default seed is 42.
- Results can vary across hardware, CUDA versions, PyTorch versions, and nondeterministic GPU kernels.
- Training checkpoints and logs are written to `--save_path`. These outputs are excluded from version control.
- The release excludes precomputed, dataset-specific action caches because they are derived from the underlying datasets and can be regenerated from authorized input data.
- Full reporting of experimental results, statistical analyses, computational cost, and supplementary case analysis is provided with the associated manuscript materials.

## Citation

If you use this code, please cite the associated RL4TKGR manuscript:

```text
Reinforcement Learning-Based Temporal Knowledge Graph Reasoning for Predicting Chronic Gastritis Diagnosis and Treatment: Development and Validation Study.
```

## License

Please add a license file before redistributing modified versions of this repository.
