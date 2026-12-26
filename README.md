# Zero-Knowledge-Proofs-Oblivious-Transfer-in-Federated-Learning-Assignment3


Assignment 3: Zero-Knowledge Proofs & Oblivious Transfer in Federated Learning

## Project Overview

This project implements a privacy-preserving **Federated Learning (FL)** prototype in PyTorch that integrates **Zero-Knowledge Proofs (ZKP)** and **1-out-of-N Oblivious Transfer (OT)**. Building on the ECG arrhythmia classification workflow from Assignment 2, the objective is to verify client model updates without revealing raw data or weights, enable private aggregation mask/slice selection, and compare the security and performance trade-offs against a standard `FedAvg` baseline.

## Protocol Design & Security Assumptions

* **Phase A — Zero-Knowledge Proof (`ZKProverVerifier`):** Combines a non-interactive **Schnorr / Sigma Protocol** (Fiat-Shamir heuristic over a cyclic prime group `P = 2^127 - 1`, `G = 5`) with an **L2 norm-bound check** (`UPDATE_NORM_BOUND = 15.0`). Clients prove knowledge of their update commitment scalar without revealing it, allowing the server to reject forged proofs or poisoned/out-of-bound updates before aggregation.
* **Phase B — 1-out-of-N Oblivious Transfer (`ObliviousTransfer1ofN`):** Implements a Diffie-Hellman-based (Chou-Orlandi style) `1-out-of-4` OT protocol using a SHA-256 stream cipher.
  * **Receiver Privacy:** The sender cannot determine which mask/slice index the receiver selected.
  * **Sender Privacy:** The receiver can only decrypt the chosen item; all unselected items remain encrypted.
* **Note on Cryptographic Parameters:** The cyclic group uses a 127-bit Mersenne prime for fast pure-Python simulation. Production deployments should use a 2048-bit MODP group or a standard elliptic curve (e.g., `secp256r1`).

## Dataset Description

* **Dataset:** MIT-BIH Arrhythmia Database (with automatic synthetic ECG fallback if CSVs are missing)
* **Source:** `Kaggle` preprocessed beat-segmented CSV format (`mitbih_train.csv`, `mitbih_test.csv`)
* **Sequence Length:** 187 time steps per heartbeat
* **Preprocessing:** Missing/corrupted values are cleaned and signals undergo per-record z-score normalization (μ=0, σ=1).
* **Target Variable:** Multi-class Classification (`5` heartbeat classes: `N`, `S`, `V`, `F`, `Q`)

## Federated Learning Setup & Baselines

A lightweight `1D-CNN` (`ECG1DCNN`) is trained across `K = 5` simulated clients for `R = 10` communication rounds (`E = 2` local epochs per round, batch size `64`, Adam `lr = 1e-3`). Client `4` is simulated as a malicious client injecting large poisoning perturbations (`N(0, 5^2)`).

The following three modes are implemented and compared:

* **Plain `FedAvg`:** Standard federated averaging with no verification (accepts malicious updates).
* **`FedAvg` + ZKP:** Verifies each client's Schnorr proof and L2 update norm bound before aggregation, rejecting forged or out-of-bound updates.
* **`FedAvg` + ZKP + OT:** Adds `1-out-of-4` Oblivious Transfer so clients/server privately retrieve an aggregation mask/slice without leaking their choice.

## Evaluation Metrics & Results

Models and protocols are evaluated on the held-out test set using standardized classification and cryptographic overhead metrics:

* **Accuracy:** Overall proportion of correct predictions across all classes.
* **Precision & Recall (Macro & Weighted):** Class-level and overall detection performance.
* **F1-Score (Macro & Weighted):** Harmonic mean of Precision and Recall.
* **Malicious Rejection Rate (%):** Percentage of poisoned/out-of-bound updates successfully blocked before aggregation.
* **ZKP & OT Overhead:** Proof generation time (ms), verification time (ms), OT execution time (ms), and OT transfer size (bytes).

## Results Summary

*(Update this table after running the script with your actual outputs.)*

| Mode | Accuracy | Macro F1 | Weighted F1 | Rejection Rate (%) | ZKP Overhead (ms) | OT Overhead (ms / bytes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain `FedAvg` | 0.2475 | 0.0794 | 0.0982 | 0.0% | 0.00 | 0.00 (0 B) |
| `FedAvg` + ZKP | 0.5675 | 0.4578 | 0.4336 | 100% | 46.48 | 0.00 (0 B) |
| `FedAvg` + ZKP + OT | 0.5675 | 0.4578 | 0.4336 | 100% | 47.00 | 19.96 (4176 B) |

Visual comparisons are automatically saved in `results/plots/`:

* `accuracy_comparison.png` — Test Accuracy vs. Communication Round
* `f1_macro_comparison.png` — Test Macro F1-Score vs. Communication Round
* `rejection_rate.png` — Malicious / Out-of-Bound Update Rejection Rate (%)

Numerical logs are saved in `results/metrics/assignment3_results.json`.
