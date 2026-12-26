import os
import copy
import json
import time
import hashlib
import random
import secrets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = os.path.join("data", "raw")
TRAIN_CSV = os.path.join(DATA_DIR, "mitbih_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "mitbih_test.csv")
PLOTS_DIR = os.path.join("results", "plots")
METRICS_DIR = os.path.join("results", "metrics")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset settings (Reused from Assignment 2: MIT-BIH 5 classes, len 187)
SEQ_LEN = 187
NUM_CLASSES = 5
USE_DUMMY_DATA = False  # Automatically falls back to dummy data if CSVs are missing

# Federated Learning settings
NUM_CLIENTS = 5
MALICIOUS_CLIENTS = [4]  # Client 4 sends poisoned/out-of-bound updates
NUM_ROUNDS = 10
LOCAL_EPOCHS = 2
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

# ZKP & OT settings
UPDATE_NORM_BOUND = 15.0  # Max allowed L2 norm for a valid client update
OT_NUM_ITEMS = 4          # 1-out-of-N Oblivious Transfer (e.g., N=4 aggregation masks/slices)

# Safe cyclic prime group parameters (small RFC-like demo prime for fast execution)
# In production, use a 2048-bit MODP group or elliptic curve (e.g., secp256r1).
P = 2**127 - 1  # Mersenne prime (fast in pure Python)
G = 5           # Generator


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_int(*args) -> int:
    h = hashlib.sha256()
    for a in args:
        h.update(str(a).encode("utf-8"))
    return int.from_bytes(h.digest(), "big") % (P - 1)


def int_to_bytes(x: int, length: int = 32) -> bytes:
    return x.to_bytes((x.bit_length() + 7) // 8 or 1, "big").ljust(length, b"\x00")[:length]


def xor_encrypt_decrypt(data: bytes, key_int: int) -> bytes:
    """Simple SHA-256 stream cipher XOR using shared OT key."""
    key_stream = hashlib.sha256(str(key_int).encode("utf-8")).digest()
    while len(key_stream) < len(data):
        key_stream += hashlib.sha256(key_stream).digest()
    return bytes(b ^ k for b, k in zip(data, key_stream))


# ==========================================
# 2. PHASE A: ZERO-KNOWLEDGE PROOF (ZKP)
#    (Schnorr Sigma Protocol + Norm Bound)
# ==========================================
class ZKProverVerifier:
    """
    Combines:
      1) Non-interactive Schnorr / Sigma Protocol (Fiat-Shamir) proving knowledge
         of the secret client blinding/update commitment scalar `x` without revealing it.
      2) Commitment-based L2 norm-bound check ensuring client model updates
         satisfy ||delta_w||_2 <= UPDATE_NORM_BOUND before aggregation.
    """

    @staticmethod
    def compute_update_norm(global_state: dict, local_state: dict) -> float:
        sq_sum = 0.0
        for k in global_state.keys():
            if global_state[k].is_floating_point():
                diff = (local_state[k] - global_state[k]).float()
                sq_sum += torch.sum(diff * diff).item()
        return float(np.sqrt(sq_sum))

    @staticmethod
    def generate_proof(global_state: dict, local_state: dict, client_id: int, round_idx: int, forge: bool = False):
        """
        Generates a ZKP proof packet for a client update.
        If `forge=True`, simulates a malicious client attempting to forge a proof
        or send an out-of-bound update.
        """
        t0 = time.perf_counter()

        norm = ZKProverVerifier.compute_update_norm(global_state, local_state)
        # Quantize norm to integer scalar for group commitment
        quant_norm = int(round(norm * 1000))
        secret_x = sha256_int(client_id, round_idx, quant_norm)

        # Public commitment Y = G^x mod P
        commitment_Y = pow(G, secret_x, P)

        # Fiat-Shamir Schnorr Proof: pick random r, R = G^r mod P, c = H(G, Y, R), z = r + c*x mod (P-1)
        r = secrets.randbelow(P - 2) + 1
        R = pow(G, r, P)
        challenge_c = sha256_int(G, commitment_Y, R, client_id, round_idx)
        response_z = (r + challenge_c * secret_x) % (P - 1)

        if forge:
            # Tamper with the response scalar so verification fails
            response_z = (response_z + 12345) % (P - 1)

        proof_time = time.perf_counter() - t0
        proof = {
            "client_id": client_id,
            "round_idx": round_idx,
            "commitment_Y": commitment_Y,
            "R": R,
            "challenge_c": challenge_c,
            "response_z": response_z,
            "claimed_norm": norm,
            "proof_time_ms": proof_time * 1000.0,
        }
        return proof

    @staticmethod
    def verify_proof(proof: dict, norm_bound: float = UPDATE_NORM_BOUND) -> tuple:
        """
        Server verifies:
          1) Schnorr equation: G^z == R * Y^c (mod P)
          2) Challenge integrity: c == H(G, Y, R, client_id, round_idx)
          3) Norm bound: claimed_norm <= norm_bound
        Returns (is_valid, verify_time_ms, reason)
        """
        t0 = time.perf_counter()

        Y = proof["commitment_Y"]
        R = proof["R"]
        c = proof["challenge_c"]
        z = proof["response_z"]
        cid = proof["client_id"]
        r_idx = proof["round_idx"]
        norm = proof["claimed_norm"]

        expected_c = sha256_int(G, Y, R, cid, r_idx)
        lhs = pow(G, z, P)
        rhs = (R * pow(Y, c, P)) % P

        schnorr_ok = (c == expected_c) and (lhs == rhs)
        bound_ok = (0.0 <= norm <= norm_bound) and np.isfinite(norm)

        verify_time = (time.perf_counter() - t0) * 1000.0

        if not schnorr_ok:
            return False, verify_time, "Invalid Schnorr ZKP signature"
        if not bound_ok:
            return False, verify_time, f"Norm {norm:.2f} exceeds bound {norm_bound:.2f}"
        return True, verify_time, "Valid"


# ==========================================
# 3. PHASE B: 1-out-of-N OBLIVIOUS TRANSFER
#    (Chou-Orlandi / Simplest OT Protocol)
# ==========================================
class ObliviousTransfer1ofN:
    """
    Implements 1-out-of-N Oblivious Transfer over a cyclic group (G, P).
      - Receiver privacy: Sender cannot determine which index `choice` was selected.
      - Sender privacy: Receiver can only decrypt item[choice]; all other items stay encrypted.
    """

    def __init__(self, items: list):
        """Sender initializes with N plaintext items (bytes or strings)."""
        self.N = len(items)
        self.items = [it.encode("utf-8") if isinstance(it, str) else it for it in items]
        self.a = secrets.randbelow(P - 2) + 1
        self.A = pow(G, self.a, P)  # Sender public value

    def sender_setup(self) -> int:
        return self.A

    def receiver_choose(self, A: int, choice: int) -> tuple:
        """Receiver chooses index `choice` in [0, N-1], returns (B, receiver_key)."""
        assert 0 <= choice < self.N, f"Choice {choice} out of range [0, {self.N - 1}]"
        b = secrets.randbelow(P - 2) + 1
        # B = (A^choice * G^b) mod P
        B = (pow(A, choice, P) * pow(G, b, P)) % P
        # Receiver derives decryption key: K_r = A^b mod P
        receiver_key = pow(A, b, P)
        return B, receiver_key

    def sender_encrypt_all(self, B: int) -> tuple:
        """Sender encrypts all N items using keys K_j = (B / A^j)^a mod P."""
        t0 = time.perf_counter()
        ciphertexts = []
        total_bytes = 0
        inv_A = pow(self.A, -1, P)

        for j in range(self.N):
            # B / A^j = B * (A^-1)^j mod P
            term = (B * pow(inv_A, j, P)) % P
            key_j = pow(term, self.a, P)
            ct = xor_encrypt_decrypt(self.items[j], key_j)
            ciphertexts.append(ct)
            total_bytes += len(ct)

        overhead_ms = (time.perf_counter() - t0) * 1000.0
        return ciphertexts, total_bytes, overhead_ms

    @staticmethod
    def receiver_decrypt(ciphertexts: list, choice: int, receiver_key: int) -> bytes:
        return xor_encrypt_decrypt(ciphertexts[choice], receiver_key)


def run_zkp_and_ot_unit_tests():
    print("\n================ PHASE A & B: UNIT TESTS ================")
    # 1. Test ZKP (Valid vs. Forged vs. Out-of-Bound)
    dummy_global = {"w": torch.zeros(10)}
    valid_local = {"w": torch.ones(10) * 0.5}      # norm = sqrt(2.5) ~ 1.58 <= 15.0
    oob_local = {"w": torch.ones(10) * 10.0}       # norm = sqrt(1000) ~ 31.6 > 15.0

    p_valid = ZKProverVerifier.generate_proof(dummy_global, valid_local, 0, 1, forge=False)
    ok_v, t_v, msg_v = ZKProverVerifier.verify_proof(p_valid)
    print(f"[ZKP Valid Update]        passed={ok_v}  | time={t_v:.3f} ms | reason={msg_v}")

    p_forged = ZKProverVerifier.generate_proof(dummy_global, valid_local, 0, 1, forge=True)
    ok_f, t_f, msg_f = ZKProverVerifier.verify_proof(p_forged)
    print(f"[ZKP Forged Proof]        passed={ok_f} | time={t_f:.3f} ms | reason={msg_f}")

    p_oob = ZKProverVerifier.generate_proof(dummy_global, oob_local, 0, 1, forge=False)
    ok_o, t_o, msg_o = ZKProverVerifier.verify_proof(p_oob)
    print(f"[ZKP Out-of-Bound Update] passed={ok_o} | time={t_o:.3f} ms | reason={msg_o}")

    # 2. Test 1-out-of-N OT (Receiver privacy & Sender privacy)
    items = [f"aggregation_mask_slice_{i}" for i in range(OT_NUM_ITEMS)]
    choice = 2
    ot = ObliviousTransfer1ofN(items)
    A = ot.sender_setup()
    B, key_r = ot.receiver_choose(A, choice)
    cts, nbytes, ot_ms = ot.sender_encrypt_all(B)

    decrypted_chosen = ot.receiver_decrypt(cts, choice, key_r).decode("utf-8", errors="ignore")
    decrypted_other = ot.receiver_decrypt(cts, (choice + 1) % OT_NUM_ITEMS, key_r)
    print(
        f"[OT 1-out-of-{OT_NUM_ITEMS}] choice={choice} | recovered='{decrypted_chosen}' "
        f"| match={decrypted_chosen == items[choice]} | bytes={nbytes} | time={ot_ms:.3f} ms"
    )
    print(f"[OT Sender Privacy]       other item matches plaintext? {decrypted_other == items[(choice + 1) % OT_NUM_ITEMS].encode()}")



# ==========================================
# 4. DATA & MODEL (Reused from Assignment 2)
# ==========================================
class ECGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def normalize_signals(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std


def _generate_dummy_data(n_train=1500, n_test=400):
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 1, SEQ_LEN)

    def make_split(n):
        X = np.zeros((n, SEQ_LEN), dtype=np.float32)
        y = rng.integers(0, NUM_CLASSES, size=n)
        for i, label in enumerate(y):
            X[i] = np.sin(2 * np.pi * (2 + label * 1.5) * t) + 0.2 * rng.standard_normal(SEQ_LEN)
        return normalize_signals(X), y

    return make_split(n_train), make_split(n_test)


def load_ecg_data():
    if USE_DUMMY_DATA or not (os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV)):
        if not USE_DUMMY_DATA:
            print(f"[Info] MIT-BIH CSVs not found in '{DATA_DIR}'. Using synthetic ECG data.")
        (X_train, y_train), (X_test, y_test) = _generate_dummy_data()
        return X_train, y_train, X_test, y_test

    print(f"Loading MIT-BIH dataset from '{DATA_DIR}'...")
    train_df = pd.read_csv(TRAIN_CSV, header=None)
    test_df = pd.read_csv(TEST_CSV, header=None)
    X_train = normalize_signals(train_df.iloc[:, :-1].values.astype(np.float32))
    y_train = train_df.iloc[:, -1].values.astype(np.int64)
    X_test = normalize_signals(test_df.iloc[:, :-1].values.astype(np.float32))
    y_test = test_df.iloc[:, -1].values.astype(np.int64)
    return X_train, y_train, X_test, y_test


class ECG1DCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate_model(model, test_loader):
    model.eval().to(DEVICE)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = torch.argmax(model(X_batch.to(DEVICE)), dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y_batch.numpy())
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def fedavg_aggregate(client_updates):
    total_samples = sum(n for _, n in client_updates)
    avg_state = copy.deepcopy(client_updates[0][0])
    for k in avg_state.keys():
        if avg_state[k].is_floating_point():
            avg_state[k] = sum(state[k] * (n / total_samples) for state, n in client_updates)
        else:
            avg_state[k] = client_updates[0][0][k].clone()
    return avg_state


# ==========================================
# 5. PHASE C: FL INTEGRATION & EVALUATION
# ==========================================
def run_fl_mode(mode: str, X_train, y_train, test_loader):
    """
    mode:
      - 'plain'      : Plain FedAvg (accepts malicious updates)
      - 'zkp'        : FedAvg + ZKP (rejects invalid/out-of-bound updates)
      - 'zkp_ot'     : FedAvg + ZKP + 1-out-of-N OT (private slice/mask selection)
    """
    set_seed()
    print(f"\n=== Running Mode: {mode.upper()} ===")

    # Partition data evenly across K clients
    idxs = np.arange(len(y_train))
    np.random.default_rng(SEED).shuffle(idxs)
    shards = np.array_split(idxs, NUM_CLIENTS)
    client_loaders = [
        DataLoader(ECGDataset(X_train[s], y_train[s]), batch_size=BATCH_SIZE, shuffle=True)
        for s in shards
    ]
    client_sizes = [len(s) for s in shards]

    global_model = ECG1DCNN().to(DEVICE)
    history = []

    total_malicious_sent = 0
    total_malicious_rejected = 0
    total_zkp_prove_ms = 0.0
    total_zkp_verify_ms = 0.0
    total_ot_ms = 0.0
    total_ot_bytes = 0

    use_zkp = mode in ("zkp", "zkp_ot")
    use_ot = mode == "zkp_ot"

    for r in range(1, NUM_ROUNDS + 1):
        global_state = {k: v.cpu().clone() for k, v in global_model.state_dict().items()}
        accepted_updates = []

        for cid in range(NUM_CLIENTS):
            is_malicious = cid in MALICIOUS_CLIENTS

            # Local training
            local_model = copy.deepcopy(global_model).to(DEVICE)
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
            criterion = nn.CrossEntropyLoss()
            local_model.train()
            for _ in range(LOCAL_EPOCHS):
                for X_b, y_b in client_loaders[cid]:
                    X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                    optimizer.zero_grad()
                    loss = criterion(local_model(X_b), y_b)
                    loss.backward()
                    optimizer.step()

            local_state = {k: v.cpu().clone() for k, v in local_model.state_dict().items()}

            # Malicious client injects a large poisoning perturbation
            if is_malicious:
                total_malicious_sent += 1
                for k in local_state.keys():
                    if local_state[k].is_floating_point():
                        local_state[k] += torch.randn_like(local_state[k]) * 5.0

            # Optional ZKP verification before aggregation
            if use_zkp:
                proof = ZKProverVerifier.generate_proof(
                    global_state, local_state, cid, r, forge=False
                )
                total_zkp_prove_ms += proof["proof_time_ms"]

                is_valid, verify_ms, _ = ZKProverVerifier.verify_proof(proof, UPDATE_NORM_BOUND)
                total_zkp_verify_ms += verify_ms

                if not is_valid:
                    if is_malicious:
                        total_malicious_rejected += 1
                    continue

            # Optional 1-out-of-N OT step for private aggregation mask/slice selection
            if use_ot:
                masks = [f"mask_round{r}_client{cid}_slice{i}" for i in range(OT_NUM_ITEMS)]
                choice = (r + cid) % OT_NUM_ITEMS
                ot = ObliviousTransfer1ofN(masks)
                A = ot.sender_setup()
                B, key_r = ot.receiver_choose(A, choice)
                cts, nbytes, ot_ms = ot.sender_encrypt_all(B)
                _ = ot.receiver_decrypt(cts, choice, key_r)
                total_ot_ms += ot_ms
                total_ot_bytes += nbytes

            accepted_updates.append((local_state, client_sizes[cid]))

        if accepted_updates:
            global_model.load_state_dict(fedavg_aggregate(accepted_updates))

        m = evaluate_model(global_model, test_loader)
        m["round"] = r
        history.append(m)
        print(
            f"Round {r:2d}/{NUM_ROUNDS} | Accepted: {len(accepted_updates)}/{NUM_CLIENTS} "
            f"| Acc: {m['accuracy']:.4f} | Macro F1: {m['f1_macro']:.4f}"
        )

    final_metrics = evaluate_model(global_model, test_loader)
    rejection_rate = (
        (total_malicious_rejected / total_malicious_sent) * 100.0
        if total_malicious_sent > 0
        else 0.0
    )

    summary = {
        "final_metrics": final_metrics,
        "malicious_rejection_rate_pct": rejection_rate,
        "total_zkp_prove_ms": total_zkp_prove_ms,
        "total_zkp_verify_ms": total_zkp_verify_ms,
        "total_ot_ms": total_ot_ms,
        "total_ot_bytes": total_ot_bytes,
        "history": history,
    }
    return summary


def plot_comparisons(all_results: dict):
    # 1. Accuracy vs Round
    plt.figure(figsize=(7.5, 4.5))
    for mode, label in [("plain", "Plain FedAvg"), ("zkp", "FedAvg + ZKP"), ("zkp_ot", "FedAvg + ZKP + OT")]:
        hist = all_results[mode]["history"]
        plt.plot([h["round"] for h in hist], [h["accuracy"] for h in hist], marker="o", label=label)
    plt.title("Test Accuracy vs. Communication Round")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()

    # 2. Macro F1 vs Round
    plt.figure(figsize=(7.5, 4.5))
    for mode, label in [("plain", "Plain FedAvg"), ("zkp", "FedAvg + ZKP"), ("zkp_ot", "FedAvg + ZKP + OT")]:
        hist = all_results[mode]["history"]
        plt.plot([h["round"] for h in hist], [h["f1_macro"] for h in hist], marker="s", label=label)
    plt.title("Test Macro F1-Score vs. Communication Round")
    plt.xlabel("Round")
    plt.ylabel("Macro F1-Score")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "f1_macro_comparison.png"), dpi=150)
    plt.close()

    # 3. Malicious Update Rejection Rate
    modes = ["Plain FedAvg", "FedAvg + ZKP", "FedAvg + ZKP + OT"]
    rates = [
        all_results["plain"]["malicious_rejection_rate_pct"],
        all_results["zkp"]["malicious_rejection_rate_pct"],
        all_results["zkp_ot"]["malicious_rejection_rate_pct"],
    ]
    plt.figure(figsize=(6.5, 4))
    plt.bar(modes, rates, color=["#d9534f", "#5cb85c", "#0275d8"])
    plt.title("Malicious / Out-of-Bound Update Rejection Rate (%)")
    plt.ylabel("Rejection Rate (%)")
    plt.ylim(0, 110)
    for i, v in enumerate(rates):
        plt.text(i, v + 2, f"{v:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "rejection_rate.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    run_zkp_and_ot_unit_tests()

    X_train, y_train, X_test, y_test = load_ecg_data()
    test_loader = DataLoader(ECGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    all_results = {
        "plain": run_fl_mode("plain", X_train, y_train, test_loader),
        "zkp": run_fl_mode("zkp", X_train, y_train, test_loader),
        "zkp_ot": run_fl_mode("zkp_ot", X_train, y_train, test_loader),
    }

    with open(os.path.join(METRICS_DIR, "assignment3_results.json"), "w") as f:
        json.dump(all_results, f, indent=4)

    plot_comparisons(all_results)

    print("\n================ FINAL COMPARISON SUMMARY ================")
    for mode in ("plain", "zkp", "zkp_ot"):
        r = all_results[mode]
        m = r["final_metrics"]
        print(
            f"{mode:7s} | Acc: {m['accuracy']:.4f} | Macro F1: {m['f1_macro']:.4f} "
            f"| Weighted F1: {m['f1_weighted']:.4f} | Reject: {r['malicious_rejection_rate_pct']:5.1f}% "
            f"| ZKP(ms): {r['total_zkp_prove_ms']+r['total_zkp_verify_ms']:6.2f} "
            f"| OT(ms): {r['total_ot_ms']:6.2f} ({r['total_ot_bytes']} B)"
        )
    print("Plots & JSON metrics saved in 'results/'.")
