"""Exact parameter count, inference latency (ms/batch=64), and peak VRAM (MB) on GPU 0."""
import os, sys, time, json, yaml
import torch
import numpy as np

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "exp_code"))

from eval_harness import DATASET_META
from care_msa import CAREMSA
from care_star import CAREStar
from train_care import PRESETS

def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    bert = sum(p.numel() for n, p in model.named_parameters() if "bert" in n.lower())
    return tot, tot - bert

def bench_fn(fn, warmup=10, iters=50):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / iters
    mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return round(dt, 2), round(mem, 1)

def main():
    device = torch.device("cuda")
    results = {}
    for ds in ["mosi", "sims"]:
        meta = DATASET_META[ds]
        # MMSA order is [L, V, A] for input_dims and [L, V, A] for input_length
        L_l, L_v, L_a = meta["input_length"]
        D_l, D_v, D_a = meta["input_dims"]
        B = 64
        v = torch.randn(B, L_v, D_v, device=device)
        a = torch.randn(B, L_a, D_a, device=device)
        t_ids = torch.randint(104, 2000, (B, L_l), device=device)
        t_ids[:, 0] = 101
        t_mask = torch.ones(B, L_l, device=device)
        t_seg = torch.zeros(B, L_l, device=device)
        t = torch.stack([t_ids.float(), t_mask, t_seg], dim=1)
        am = torch.ones(B, L_a, dtype=torch.bool, device=device)
        vm = torch.ones(B, L_v, dtype=torch.bool, device=device)

        results[ds] = {}

        # 1. CARE-MSA
        cfg = {
            "bert_pretrained": meta["bert_pretrained"],
            "input_length": meta["input_length"],
            "input_dims": meta["input_dims"],
            "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.2,
            "rec_depth": 2, "fuse_depth": 2,
        }
        cfg.update(PRESETS["v3_mlm_lnlnsched"])
        m = CAREMSA(cfg).to(device).eval()
        tot, nb = count_params(m)
        def run_care_bf16():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return m((v, a, t), None, am, vm)
        def run_care_fp32():
            return m((v, a, t), None, am, vm)
        ms_bf16, mem_bf16 = bench_fn(run_care_bf16)
        ms_fp32, mem_fp32 = bench_fn(run_care_fp32)
        results[ds]["CARE-MSA"] = {
            "params_total_M": round(tot / 1e6, 2),
            "params_non_bert_M": round(nb / 1e6, 2),
            "infer_ms_bf16": ms_bf16, "infer_ms_fp32": ms_fp32,
            "peak_vram_mb_bf16": mem_bf16, "peak_vram_mb_fp32": mem_fp32,
        }
        del m; torch.cuda.empty_cache()

        # 2. Baseline-MMT
        cfg_mmt = {
            "bert_pretrained": meta["bert_pretrained"],
            "input_length": meta["input_length"],
            "input_dims": meta["input_dims"],
            "hidden_dim": 128, "num_tokens": 8, "heads": 4, "dropout": 0.2,
            "rec_depth": 2, "fuse_depth": 2, "use_cm_mlr": False,
            "use_evidential": False, "use_syn": False, "use_moments": False,
            "use_norm": True, "text_mode": "raw", "use_dlc": False,
        }
        m = CAREStar(cfg_mmt).to(device).eval()
        tot, nb = count_params(m)
        def run_mmt_bf16():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return m((v, a, t), None, am, vm)
        def run_mmt_fp32():
            return m((v, a, t), None, am, vm)
        ms_bf16, mem_bf16 = bench_fn(run_mmt_bf16)
        ms_fp32, mem_fp32 = bench_fn(run_mmt_fp32)
        results[ds]["Baseline-MMT"] = {
            "params_total_M": round(tot / 1e6, 2),
            "params_non_bert_M": round(nb / 1e6, 2),
            "infer_ms_bf16": ms_bf16, "infer_ms_fp32": ms_fp32,
            "peak_vram_mb_bf16": mem_bf16, "peak_vram_mb_fp32": mem_fp32,
        }
        del m; torch.cuda.empty_cache()

        # 3. Official RECAP
        recap_dir = os.path.join(ROOT, "baseline", "RECAP-MSA")
        sys.path.insert(0, recap_dir)
        from models.recap import build_model as build_recap
        with open(os.path.join(recap_dir, "configs", f"train_{ds}.yaml")) as f:
            rcfg = yaml.load(f, Loader=yaml.FullLoader)
        rcfg["model"]["feature_extractor"]["bert_pretrained"] = meta["bert_pretrained"]
        rcfg["dataset"]["datasetName"] = ds
        m = build_recap(rcfg).to(device).eval()
        tot, nb = count_params(m)
        ms_fp32, mem_fp32 = bench_fn(lambda: m((v, a, t), (v, a, t), torch.zeros(B, 1, device=device), mode="fusion_prediction"))
        results[ds]["RECAP (AAAI'26)"] = {
            "params_total_M": round(tot / 1e6, 2),
            "params_non_bert_M": round(nb / 1e6, 2),
            "infer_ms_fp32": ms_fp32, "peak_vram_mb_fp32": mem_fp32,
        }
        del m; torch.cuda.empty_cache()
        sys.path.remove(recap_dir)
        for modk in list(sys.modules.keys()):
            if modk == "models" or modk.startswith("models."):
                del sys.modules[modk]

        # 4. Official LNLN
        lnln_dir = os.path.join(ROOT, "baseline", "LNLN")
        sys.path.insert(0, lnln_dir)
        from models.lnln import build_model as build_lnln
        with open(os.path.join(lnln_dir, "configs", f"train_{ds}.yaml")) as f:
            lcfg = yaml.load(f, Loader=yaml.FullLoader)
        lcfg["model"]["feature_extractor"]["bert_pretrained"] = meta["bert_pretrained"]
        lcfg["dataset"]["datasetName"] = ds
        m = build_lnln(lcfg).to(device).eval()
        tot, nb = count_params(m)
        ms_fp32, mem_fp32 = bench_fn(lambda: m((v, a, t), (v, a, t)))
        results[ds]["LNLN (NeurIPS'24)"] = {
            "params_total_M": round(tot / 1e6, 2),
            "params_non_bert_M": round(nb / 1e6, 2),
            "infer_ms_fp32": ms_fp32, "peak_vram_mb_fp32": mem_fp32,
        }
        del m; torch.cuda.empty_cache()
        sys.path.remove(lnln_dir)
        for modk in list(sys.modules.keys()):
            if modk == "models" or modk.startswith("models."):
                del sys.modules[modk]

    out_p = os.path.join(ROOT, "results", "efficiency_benchmark.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
