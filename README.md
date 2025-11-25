# SRL-RNN Reproduction with LSTM, Transformer, and Temporal Attention

This repository contains our end-to-end reproducibility study of SRL-RNN (Wang et al., KDD 2018), a framework for learning dynamic treatment regimes (DTRs) from ICU data using a combination of supervised learning and off-policy reinforcement learning.
We rebuild the full pipeline—MIMIC-III cohort construction, feature engineering, actor–critic model implementation, and evaluation—and extend the original model with two modern sequence encoders: a Transformer and an LSTM with temporal attention.

This project was completed as part of CSE 6250: Big Data for Health, Fall 2025 at Georgia Tech.
Link to Report: https://www.overleaf.com/read/tnvdzscyrbqm#dba5ef

The datasets we used in this project are:
  - MIMIC-III v1.4 (https://physionet.org/content/mimiciii/1.4/#files)
  - mimic-III-10k (https://www.kaggle.com/datasets/bilal1907/mimic-iii-10k/data)

## Overview

Our goals were to:
- Reproduce core results from the SRL-RNN paper
- Construct patient trajectories from MIMIC-III
- Build daily 24h physiological, demographic, diagnosis, and medication features
- Implement the joint SL + RL training objective (actor–critic off-policy)
- Replicate evaluation metrics: Jaccard similarity and Q-based mortality trends
- Extend the original architecture

We implemented two major extensions:
- Transformer Encoder — tests whether global temporal attention improves long-horizon clinical modeling
- LSTM + Temporal Attention — adds causal multi-head attention on top of LSTM outputs

Both variants live in the "transformer" and "attention" branches respectively and plug into the same actor–critic structure.

Because the original paper omits important preprocessing details, we reconstructed everything in PySpark, including:
- Adult-cohort filtering
- Drug → ATC-3 mapping
- Diagnosis top-K selection
- Daily physio aggregation
- Spark-based distributed LOCF/NOCB imputation (instead of KNN due to compute limits)
- Strict schema alignment between train/val/test (critical to avoid dead models)

## Getting Started

### 1.) Run Preprocessing
  `python src/preprocessing/build_ndc_to_atc3.py
  python scripts/run_preprocessing.py`

### 2.) Train Model
  `python train.py`

### 3.) Evaluate Checkpoint
  `python evaluate.py`

## Summary of Findings
- All three encoders reproduced the qualitative behavior from the SRL-RNN paper.
- Jaccard scores were lower than the original (expected due to smaller dataset + non-KNN imputation).
- Transformer slightly improved clinician-matching.
- Temporal attention achieved the highest estimated return even with fewer epochs.
- Q→Mortality curves matched the expected monotonic trend reported by Wang et al.

## Acknowledgments

This work reproduces and extends:
Wang et al., “Supervised Reinforcement Learning with Recurrent Neural Network for Dynamic Treatment Recommendation,” KDD 2018.
