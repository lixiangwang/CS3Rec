# CS3

This repository provides the official implementation and experiment scripts for the paper **"CS3: Efficient Online Capability Synergy for Two-Tower Recommendation"**. The code supports experiments on the **Taobao**, **KuaiRand**, and **RecSys2017** datasets.

## Directory Structure

- `train_taobao_*.py`: Training scripts for the Taobao dataset
- `train_KuaiRand_*.py`: Training scripts for the KuaiRand dataset
- `train_recsys2017_*.py`: Training scripts for the RecSys2017 dataset

Each script corresponds to a different model or variant evaluated in the paper.

## Requirements

- Pyorch==1.10.0
- scikit-learn
- deepctr
- deepctr_torch
- deepmatch
- keras
- matplotlib
- numpy
- pandas
