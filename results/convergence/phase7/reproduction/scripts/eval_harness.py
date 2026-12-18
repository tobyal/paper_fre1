"""
Locked, Leak-Free Evaluation Harness for Missing-Modality MSA.
Supports:
  - Protocol A: Official RECAP/LNLN Random Frame/Token Missing, r in {0.0, 0.1, ..., 0.9}
  - Protocol B: Whole-Modality Missing (6 non-empty subsets: L, A, V, LA, LV, AV)
  - Protocol C: Missing (r=0.5) + Additive Gaussian Sensor Noise (sigma=0.5 on A & V)

Strict Anti-Overfitting Protocol:
  - Validation selection uses ONLY fixed deterministic masks on `valid` split at r in {0.0, 0.2, 0.5, 0.8}.
  - Single checkpoint minimizing `val_avg_MAE` is evaluated once on `test` across Protocols A, B, C.
  - Fixes the LNLN/RECAP `f1_score(y_pred, y_true)` argument swap bug by using `f1_score(y_true, y_pred)`.
"""
import os
import json
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score


VAL_RATES = [0.0, 0.2, 0.5, 0.8]
TEST_RATES = [round(0.1 * i, 1) for i in range(10)]  # 0.0 .. 0.9
WHOLE_MODALITY_CASES = [
    ("only_L",  (0.0, 1.0, 1.0)),
    ("only_A",  (1.0, 0.0, 1.0)),
    ("only_V",  (1.0, 1.0, 0.0)),
    ("drop_V",  (0.0, 0.0, 1.0)),
    ("drop_A",  (0.0, 1.0, 0.0)),
    ("drop_L",  (1.0, 0.0, 0.0)),
]

DATASET_META = {
    "mosi": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi/unaligned_50.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 500, 375],  # L, V, A
        "input_dims": [768, 20, 5],      # L, V, A
    },
    "sims": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/sims/unaligned_39.pkl",
        "bert_pretrained": "bert-base-chinese",
        "input_length": [39, 55, 400],   # L, V, A
        "input_dims": [768, 709, 33],    # L, V, A
    },
    "mosei": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosei/unaligned_50.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 500, 500],  # L, V, A
        "input_dims": [768, 35, 74],     # L, V, A
    },
    "mosi_ssl": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/mosi_ssl_hubert_marlin.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 64, 128],   # L, V(MARLIN), A(HuBERT)
        "input_dims": [768, 768, 768],   # L, V(MARLIN), A(HuBERT)
    },
    "mosi_hubert": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi/unaligned_50.pkl",
        "ssl_audio_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/hubert_base_feats.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 500, 128],  # L, V(Legacy Facet), A(HuBERT)
        "input_dims": [768, 20, 768],    # L, V(Legacy Facet), A(HuBERT)
    },
    "mosi_marlin": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi/unaligned_50.pkl",
        "ssl_vision_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/marlin_vit_base_feats.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 64, 375],   # L, V(MARLIN), A(Legacy COVAREP)
        "input_dims": [768, 768, 5],     # L, V(MARLIN), A(Legacy COVAREP)
    },
    "mosi_hubert_fer7": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi/unaligned_50.pkl",
        "ssl_audio_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/hubert_base_feats.pkl",
        "ssl_vision_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/fer_vit_base_logits7.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 64, 128],   # L, V(FER-7d), A(HuBERT)
        "input_dims": [768, 7, 768],
    },
    "mosi_hubert_fer768": {
        "data_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi/unaligned_50.pkl",
        "ssl_audio_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/hubert_base_feats.pkl",
        "ssl_vision_path": "/mnt/sda/ubuntu/lkx/papers/paper_fre1/data/mosi_ssl/fer_vit_base_768.pkl",
        "bert_pretrained": "bert-base-uncased",
        "input_length": [50, 64, 128],   # L, V(FER-768d), A(HuBERT)
        "input_dims": [768, 768, 768],
    },
}


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate_missing_deterministic(modality, input_mask, input_len, missing_rate_arr, rng, mode="text", noise_std=0.0):
    """
    Exact functional equivalent of LNLN / RECAP `generate_m`, using a local numpy RandomState
    so it NEVER corrupts global numpy RNG state.
    Returns: (modality_m, input_len, input_mask, missing_mask)
      - input_mask: (N, T) 1 for valid positions, 0 for padding
      - missing_mask: (N, T) 1 for OBSERVED valid positions, 0 for missing or padding
    """
    if mode == "text":
        # Note: if sequence has no 0 padding, argmin returns 0 -> handle properly!
        # Keep exact compatibility with LNLN/RECAP for valid lengths, while safeguarding full-length seqs
        has_zero = (input_mask == 0).any(axis=1)
        input_len = np.where(has_zero, np.argmin(input_mask, axis=1), input_mask.shape[1])
    else:
        input_mask = np.array(
            [np.array([1] * int(length) + [0] * (modality.shape[1] - int(length)), dtype=np.float32)
             for length in input_len],
            dtype=np.float32,
        )

    u = rng.uniform(size=input_mask.shape)
    missing_mask = (u > missing_rate_arr.repeat(input_mask.shape[1], axis=1)).astype(np.float32) * input_mask

    if mode == "text":
        for i in range(len(missing_mask)):
            L = int(input_len[i])
            if L > 0:
                missing_mask[i, 0] = 1.0
                missing_mask[i, L - 1] = 1.0
        # Replace missing valid tokens with [UNK] = 100
        modality_m = missing_mask * modality + 100.0 * (input_mask - missing_mask)
    else:
        modality_m = missing_mask[:, :, None] * modality
        if noise_std > 0.0:
            noise = rng.normal(0.0, noise_std, size=modality_m.shape).astype(np.float32)
            modality_m = modality_m + noise * missing_mask[:, :, None]

    return modality_m.astype(np.float32), input_len, input_mask.astype(np.float32), missing_mask.astype(np.float32)


class RawSplitCache:
    """Loads pickle once into RAM and creates fast Dataset views without reloading pickle."""
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        meta = DATASET_META[dataset_name]
        with open(meta["data_path"], "rb") as f:
            raw = pickle.load(f)
        if "ssl_audio_path" in meta:
            with open(meta["ssl_audio_path"], "rb") as f:
                hub = pickle.load(f)
            for _sp in ("train", "valid", "test"):
                _ids = raw[_sp]["id"]
                raw[_sp]["audio"] = np.stack([hub["feats"][sid] for sid in _ids], axis=0).astype(np.float32)
                raw[_sp]["audio_lengths"] = np.array([hub["lengths"][sid] for sid in _ids], dtype=np.int64)
        if "ssl_vision_path" in meta:
            with open(meta["ssl_vision_path"], "rb") as f:
                mar = pickle.load(f)
            for _sp in ("train", "valid", "test"):
                _ids = raw[_sp]["id"]
                raw[_sp]["vision"] = np.stack([mar["feats"][sid] for sid in _ids], axis=0).astype(np.float32)
                raw[_sp]["vision_lengths"] = np.array([mar["lengths"][sid] for sid in _ids], dtype=np.int64)
        self.splits = {}
        for split in ("train", "valid", "test"):
            d = raw[split]
            audio = d["audio"].astype(np.float32)
            audio[audio == -np.inf] = 0.0
            audio[np.isnan(audio)] = 0.0
            vision = d["vision"].astype(np.float32)
            vision[vision == -np.inf] = 0.0
            vision[np.isnan(vision)] = 0.0
            text = d["text_bert"].astype(np.float32)
            labels = d["regression_labels"].astype(np.float32)
            # Clean any extreme audio outliers only if inf/nan (preserve raw features faithfully)
            self.splits[split] = {
                "text": text,
                "vision": vision,
                "audio": audio,
                "audio_lengths": np.array(d["audio_lengths"], dtype=np.int64),
                "vision_lengths": np.array(d["vision_lengths"], dtype=np.int64),
                "labels": labels,
                "ids": d["id"],
            }
            if dataset_name == "sims":
                for m in ("T", "A", "V"):
                    k = f"regression_labels_{m}"
                    if k in d:
                        self.splits[split][f"labels_{m}"] = d[k].astype(np.float32)


class LockedEvalDataset(Dataset):
    """Deterministic corrupted split for validation or testing."""
    def __init__(self, split_dict, rates_lav, mask_seed: int, noise_std: float = 0.0):
        self.text = split_dict["text"]
        self.vision = split_dict["vision"]
        self.audio = split_dict["audio"]
        self.labels = split_dict["labels"]
        N = len(self.labels)
        r_l, r_a, r_v = rates_lav
        mr_l = np.full((N, 1), r_l, dtype=np.float32)
        mr_a = np.full((N, 1), r_a, dtype=np.float32)
        mr_v = np.full((N, 1), r_v, dtype=np.float32)

        # Match LNLN/RECAP exact per-modality seeding (each modality seeded identically with mask_seed)
        text_m_ids, _, self.text_valid_mask, self.text_obs_mask = generate_missing_deterministic(
            self.text[:, 0, :], self.text[:, 1, :], None, mr_l, np.random.RandomState(mask_seed), mode="text"
        )
        self.text_m = np.concatenate([
            text_m_ids[:, None, :],
            self.text_valid_mask[:, None, :],
            self.text[:, 2:3, :],
        ], axis=1).astype(np.float32)

        self.audio_m, _, self.audio_valid_mask, self.audio_obs_mask = generate_missing_deterministic(
            self.audio, None, split_dict["audio_lengths"], mr_a, np.random.RandomState(mask_seed), mode="audio", noise_std=noise_std
        )
        self.vision_m, _, self.vision_valid_mask, self.vision_obs_mask = generate_missing_deterministic(
            self.vision, None, split_dict["vision_lengths"], mr_v, np.random.RandomState(mask_seed), mode="vision", noise_std=noise_std
        )
        self.mr_l = mr_l
        self.mr_a = mr_a
        self.mr_v = mr_v

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": torch.from_numpy(self.text[idx]),
            "text_m": torch.from_numpy(self.text_m[idx]),
            "text_valid_mask": torch.from_numpy(self.text_valid_mask[idx]),
            "text_obs_mask": torch.from_numpy(self.text_obs_mask[idx]),
            "audio": torch.from_numpy(self.audio[idx]),
            "audio_m": torch.from_numpy(self.audio_m[idx]),
            "audio_valid_mask": torch.from_numpy(self.audio_valid_mask[idx]),
            "audio_obs_mask": torch.from_numpy(self.audio_obs_mask[idx]),
            "vision": torch.from_numpy(self.vision[idx]),
            "vision_m": torch.from_numpy(self.vision_m[idx]),
            "vision_valid_mask": torch.from_numpy(self.vision_valid_mask[idx]),
            "vision_obs_mask": torch.from_numpy(self.vision_obs_mask[idx]),
            "labels": {
                "M": torch.tensor([self.labels[idx]], dtype=torch.float32),
                "missing_rate_l": torch.tensor([self.mr_l[idx, 0]], dtype=torch.float32),
                "missing_rate_a": torch.tensor([self.mr_a[idx, 0]], dtype=torch.float32),
                "missing_rate_v": torch.tensor([self.mr_v[idx, 0]], dtype=torch.float32),
            },
        }


class DynamicTrainDataset(Dataset):
    """
    Clean per-epoch missing-modality training dataset.
    Call `resample(epoch)` at the start of every epoch to generate fresh missing masks cleanly
    without race conditions across DataLoader workers.
    """
    def __init__(self, split_dict, base_seed: int, protocol: str = "lnln_official", whole_drop_prob: float = 0.0):
        self.text = split_dict["text"]
        self.vision = split_dict["vision"]
        self.audio = split_dict["audio"]
        self.audio_lengths = split_dict["audio_lengths"]
        self.vision_lengths = split_dict["vision_lengths"]
        self.labels = split_dict["labels"]
        self.base_seed = base_seed
        self.protocol = protocol
        self.whole_drop_prob = whole_drop_prob
        self.resample(0)

    def resample(self, epoch: int):
        N = len(self.labels)
        rng = np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 7)
        mrs = [rng.uniform(0.0, 1.0, size=(N, 1)).astype(np.float32) for _ in range(3)]
        for i in range(3):
            zero_idx = rng.choice(N, size=N // 2, replace=False)
            mrs[i][zero_idx] = 0.0
        if self.whole_drop_prob > 0.0:
            # Randomly drop 1 or 2 entire modalities on a fraction of training samples
            for idx in range(N):
                if rng.rand() < self.whole_drop_prob:
                    case_idx = rng.randint(0, len(WHOLE_MODALITY_CASES))
                    rl, ra, rv = WHOLE_MODALITY_CASES[case_idx][1]
                    mrs[0][idx, 0], mrs[1][idx, 0], mrs[2][idx, 0] = rl, ra, rv

        self.mr_l, self.mr_a, self.mr_v = mrs
        text_m_ids, _, self.text_valid_mask, self.text_obs_mask = generate_missing_deterministic(
            self.text[:, 0, :], self.text[:, 1, :], None, self.mr_l,
            np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 11), mode="text"
        )
        self.text_m = np.concatenate([
            text_m_ids[:, None, :],
            self.text_valid_mask[:, None, :],
            self.text[:, 2:3, :],
        ], axis=1).astype(np.float32)
        self.audio_m, _, self.audio_valid_mask, self.audio_obs_mask = generate_missing_deterministic(
            self.audio, None, self.audio_lengths, self.mr_a,
            np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 13), mode="audio"
        )
        self.vision_m, _, self.vision_valid_mask, self.vision_obs_mask = generate_missing_deterministic(
            self.vision, None, self.vision_lengths, self.mr_v,
            np.random.RandomState(self.base_seed * 10007 + epoch * 31 + 17), mode="vision"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text": torch.from_numpy(self.text[idx]),
            "text_m": torch.from_numpy(self.text_m[idx]),
            "text_valid_mask": torch.from_numpy(self.text_valid_mask[idx]),
            "text_obs_mask": torch.from_numpy(self.text_obs_mask[idx]),
            "audio": torch.from_numpy(self.audio[idx]),
            "audio_m": torch.from_numpy(self.audio_m[idx]),
            "audio_valid_mask": torch.from_numpy(self.audio_valid_mask[idx]),
            "audio_obs_mask": torch.from_numpy(self.audio_obs_mask[idx]),
            "vision": torch.from_numpy(self.vision[idx]),
            "vision_m": torch.from_numpy(self.vision_m[idx]),
            "vision_valid_mask": torch.from_numpy(self.vision_valid_mask[idx]),
            "vision_obs_mask": torch.from_numpy(self.vision_obs_mask[idx]),
            "labels": {
                "M": torch.tensor([self.labels[idx]], dtype=torch.float32),
                "missing_rate_l": torch.tensor([self.mr_l[idx, 0]], dtype=torch.float32),
                "missing_rate_a": torch.tensor([self.mr_a[idx, 0]], dtype=torch.float32),
                "missing_rate_v": torch.tensor([self.mr_v[idx, 0]], dtype=torch.float32),
            },
        }


def compute_metrics(dataset_name: str, y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    preds = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    truth = np.asarray(y_true, dtype=np.float64).reshape(-1)

    if dataset_name.startswith("mosi") or dataset_name == "mosei":
        preds_a7 = np.clip(preds, -3.0, 3.0)
        truth_a7 = np.clip(truth, -3.0, 3.0)
        preds_a5 = np.clip(preds, -2.0, 2.0)
        truth_a5 = np.clip(truth, -2.0, 2.0)

        mae = float(np.mean(np.abs(preds - truth)))
        corr = float(np.corrcoef(preds, truth)[0, 1]) if np.std(preds) > 1e-8 else 0.0
        acc7 = float(np.mean(np.round(preds_a7) == np.round(truth_a7)))
        acc5 = float(np.mean(np.round(preds_a5) == np.round(truth_a5)))

        non_zeros = truth != 0
        nz_truth = truth[non_zeros] > 0
        nz_preds = preds[non_zeros] > 0
        nz_acc2 = float(accuracy_score(nz_truth, nz_preds))
        nz_f1 = float(f1_score(nz_truth, nz_preds, average="weighted"))

        h0_truth = truth >= 0
        h0_preds = preds >= 0
        h0_acc2 = float(accuracy_score(h0_truth, h0_preds))
        h0_f1 = float(f1_score(h0_truth, h0_preds, average="weighted"))

        return {
            "Has0_acc_2": round(h0_acc2 * 100.0, 4),
            "Has0_F1": round(h0_f1 * 100.0, 4),
            "Non0_acc_2": round(nz_acc2 * 100.0, 4),
            "Non0_F1": round(nz_f1 * 100.0, 4),
            "Mult_acc_5": round(acc5 * 100.0, 4),
            "Mult_acc_7": round(acc7 * 100.0, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),
        }
    elif dataset_name == "sims":
        preds_c = np.clip(preds, -1.0, 1.0)
        truth_c = np.clip(truth, -1.0, 1.0)

        def bucketize(arr, edges):
            out = np.zeros_like(arr, dtype=np.int64)
            for i in range(len(edges) - 1):
                m = np.logical_and(arr > edges[i], arr <= edges[i + 1])
                out[m] = i
            return out

        p2, t2 = bucketize(preds_c, [-1.01, 0.0, 1.01]), bucketize(truth_c, [-1.01, 0.0, 1.01])
        p3, t3 = bucketize(preds_c, [-1.01, -0.1, 0.1, 1.01]), bucketize(truth_c, [-1.01, -0.1, 0.1, 1.01])
        p5, t5 = bucketize(preds_c, [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]), bucketize(truth_c, [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01])

        mae = float(np.mean(np.abs(preds_c - truth_c)))
        corr = float(np.corrcoef(preds_c, truth_c)[0, 1]) if np.std(preds_c) > 1e-8 else 0.0
        acc2 = float(np.mean(p2 == t2))
        acc3 = float(np.mean(p3 == t3))
        acc5 = float(np.mean(p5 == t5))
        # True weighted F1: f1_score(y_true, y_pred)
        f1_true = float(f1_score(t2, p2, average="weighted"))
        # Legacy swapped F1 logged strictly for comparison with published LNLN/RECAP tables
        f1_legacy = float(f1_score(p2, t2, average="weighted"))

        return {
            "Mult_acc_2": round(acc2 * 100.0, 4),
            "Mult_acc_3": round(acc3 * 100.0, 4),
            "Mult_acc_5": round(acc5 * 100.0, 4),
            "F1_true": round(f1_true * 100.0, 4),
            "F1_legacy": round(f1_legacy * 100.0, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def build_val_loaders(cache: RawSplitCache, batch_size: int = 64, mask_seed: int = 2026):
    loaders = {}
    for r in VAL_RATES:
        ds = LockedEvalDataset(cache.splits["valid"], (r, r, r), mask_seed=mask_seed)
        loaders[r] = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return loaders


def evaluate_all_protocols(predict_fn, cache: RawSplitCache, dataset_name: str, mask_seed: int, batch_size: int = 64):
    """
    Runs a trained model's `predict_fn(batch) -> Tensor(B,)` across:
      - Protocol A: r in 0.0 .. 0.9 (mean + per-rate)
      - Protocol B: 6 whole-modality missing configurations (mean + per-case)
      - Protocol C: r=0.5 + Gaussian noise sigma=0.5 on A & V
    """
    # Protocol A
    proto_a_per_r = {}
    for r in TEST_RATES:
        ds = LockedEvalDataset(cache.splits["test"], (r, r, r), mask_seed=mask_seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                p = predict_fn(batch)
                preds.append(p.detach().cpu().numpy().reshape(-1))
                trues.append(batch["labels"]["M"].numpy().reshape(-1))
        proto_a_per_r[f"{r:.1f}"] = compute_metrics(dataset_name, np.concatenate(preds), np.concatenate(trues))

    metric_keys = list(next(iter(proto_a_per_r.values())).keys())
    proto_a_avg = {k: round(float(np.mean([proto_a_per_r[f"{r:.1f}"][k] for r in TEST_RATES])), 4) for k in metric_keys}

    # Protocol B: Whole-modality missing
    proto_b_per_case = {}
    for cname, rates in WHOLE_MODALITY_CASES:
        ds = LockedEvalDataset(cache.splits["test"], rates, mask_seed=mask_seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                p = predict_fn(batch)
                preds.append(p.detach().cpu().numpy().reshape(-1))
                trues.append(batch["labels"]["M"].numpy().reshape(-1))
        proto_b_per_case[cname] = compute_metrics(dataset_name, np.concatenate(preds), np.concatenate(trues))
    proto_b_avg = {k: round(float(np.mean([proto_b_per_case[c][k] for c, _ in WHOLE_MODALITY_CASES])), 4) for k in metric_keys}

    # Protocol C: r=0.5 + noise sigma=0.5
    ds_c = LockedEvalDataset(cache.splits["test"], (0.5, 0.5, 0.5), mask_seed=mask_seed, noise_std=0.5)
    loader_c = DataLoader(ds_c, batch_size=batch_size, shuffle=False, num_workers=0)
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader_c:
            p = predict_fn(batch)
            preds.append(p.detach().cpu().numpy().reshape(-1))
            trues.append(batch["labels"]["M"].numpy().reshape(-1))
    proto_c = compute_metrics(dataset_name, np.concatenate(preds), np.concatenate(trues))

    return {
        "proto_A_avg": proto_a_avg,
        "proto_A_per_r": proto_a_per_r,
        "proto_B_avg": proto_b_avg,
        "proto_B_per_case": proto_b_per_case,
        "proto_C_noisy": proto_c,
    }


def evaluate_val_avg(predict_fn, val_loaders, dataset_name: str):
    per_r = {}
    for r, loader in val_loaders.items():
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                p = predict_fn(batch)
                preds.append(p.detach().cpu().numpy().reshape(-1))
                trues.append(batch["labels"]["M"].numpy().reshape(-1))
        per_r[f"{r:.1f}"] = compute_metrics(dataset_name, np.concatenate(preds), np.concatenate(trues))
    metric_keys = list(next(iter(per_r.values())).keys())
    avg = {k: round(float(np.mean([per_r[f"{r:.1f}"][k] for r in VAL_RATES])), 4) for k in metric_keys}
    return avg, per_r
