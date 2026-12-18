#!/usr/bin/env python3
"""Phase 6 Preflight Verification: G06 zero cross-modal leakage, G02_fixedvar, MOSEI smoke test, G02 reload parity."""
import json, os, sys, torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_code"))

from scripts.eval_harness import RawSplitCache, LockedEvalDataset, DATASET_META, setup_seed, compute_metrics
from exp_code.care_minimal import CAREMSA_Minimal, CARELoss_Minimal
from exp_code.train_care import compute_robust_train_stats

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
report = {}

def prep_cfg(path, ds):
    cfg = json.loads(Path(path).read_text())
    meta = DATASET_META[ds]
    cfg["bert_pretrained"] = meta["bert_pretrained"]
    cfg["input_length"] = list(meta["input_length"])
    cfg["input_dims"] = list(meta["input_dims"])
    return cfg

# 1. Reload parity check on existing Phase 5 G02_mosi_s1111
ck = torch.load(ROOT / "results/convergence/phase5/checkpoints/G02_mosi_s1111.pt", map_location="cpu")
m_g02_ck = CAREMSA_Minimal(ck["full_config"]).to(device)
m_g02_ck.load_state_dict(ck["model_state_dict"], strict=True)
m_g02_ck.eval()
cache_mosi = RawSplitCache("mosi")
cache_mosi.splits.pop("test", None)
ds_r0 = LockedEvalDataset(cache_mosi.splits["valid"], (0.0, 0.0, 0.0), mask_seed=2026)
b_mosi = next(iter(DataLoader(ds_r0, batch_size=16, shuffle=False)))
l, a, v = b_mosi["text_m"].to(device), b_mosi["audio_m"].to(device), b_mosi["vision_m"].to(device)
am, vm = b_mosi["audio_valid_mask"].to(device), b_mosi["vision_valid_mask"].to(device)
y = b_mosi["labels"]["M"].to(device)
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    o_ck = m_g02_ck((v, a, l), None, am, vm)
assert torch.isfinite(o_ck["sentiment_preds"]).all()
report["1_g02_reload_ok"] = True
print("[1/5] G02 Phase 5 checkpoint reload & forward OK")
del m_g02_ck

# 2. G06 vs G02 exact param & shared-layer init parity
c_g02 = prep_cfg(ROOT / "configs/convergence/phase5/G02.json", "mosi")
c_g06 = prep_cfg(ROOT / "configs/convergence/phase6/G06.json", "mosi")
setup_seed(1111); m_g02 = CAREMSA_Minimal(c_g02).to(device)
setup_seed(1111); m_g06 = CAREMSA_Minimal(c_g06).to(device)
pc_g02 = m_g02.count_parameters_phase5()
pc_g06 = m_g06.count_parameters_phase5()
assert pc_g02["active_non_bert_parameters"] == pc_g06["active_non_bert_parameters"]
assert pc_g02["inference_active_non_bert_parameters"] == pc_g06["inference_active_non_bert_parameters"]
max_wdiff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_g02.parameters(), m_g06.parameters()))
assert max_wdiff == 0.0, f"Init parity failed: {max_wdiff}"
report["2_g06_init_and_param_parity"] = {"max_wdiff": max_wdiff, "active_nb": pc_g06["active_non_bert_parameters"]}
print(f"[2/5] G06 vs G02 exact param ({pc_g06['active_non_bert_parameters']}) & init parity (max_diff={max_wdiff}) OK")

# 3. G06 STRICT ZERO CROSS-MODAL LEAKAGE TEST (on L, A, V; both incomplete & complete paths!)
m_g06.eval()
perm = torch.roll(torch.arange(l.size(0), device=device), 1)
with torch.no_grad():
    o_base = m_g06((v, a, l), complete_input=(v, a, l), a_valid_mask=am, v_valid_mask=vm)
    leak_max = {}
    for idx, mod in enumerate(["L", "A", "V"]):
        l2 = l if mod == "L" else l[perm]
        a2 = a if mod == "A" else a[perm]
        am2 = am if mod == "A" else am[perm]
        v2 = v if mod == "V" else v[perm]
        vm2 = vm if mod == "V" else vm[perm]
        o_shuf = m_g06((v2, a2, l2), complete_input=(v2, a2, l2), a_valid_mask=am2, v_valid_mask=vm2)
        d_hat = (o_base["hat_latents"][idx] - o_shuf["hat_latents"][idx]).abs().max().item()
        d_mu = (o_base["uni_mu"][:, idx] - o_shuf["uni_mu"][:, idx]).abs().max().item()
        d_var = (o_base["uni_var"][:, idx] - o_shuf["uni_var"][:, idx]).abs().max().item()
        d_chat = (o_base["comp_out"]["hat_latents"][idx] - o_shuf["comp_out"]["hat_latents"][idx]).abs().max().item()
        leak_max[mod] = {"hat": d_hat, "mu": d_mu, "var": d_var, "comp_hat": d_chat}
        assert max(d_hat, d_mu, d_var, d_chat) == 0.0, f"G06 CROSS-MODAL LEAKAGE on {mod}: {leak_max[mod]}"
report["3_g06_zero_cross_modal_leakage"] = leak_max
print(f"[3/5] G06 STRICT ZERO CROSS-MODAL LEAKAGE VERIFIED (all diffs == 0.0): {leak_max}")

# Also test G06 backward pass finite
m_g06.train()
loss_g06 = CARELoss_Minimal(c_g06, label_std=1.4)
out_tr = m_g06((v, a, l), complete_input=(v, a, l), a_valid_mask=am, v_valid_mask=vm)
tot, diag = loss_g06(out_tr, y)
tot.backward()
assert torch.isfinite(tot)
del m_g02, m_g06

# 4. G02_fixedvar exact loss activation & zero variance-row gradient
c_fv = prep_cfg(ROOT / "configs/convergence/phase6/G02_fixedvar.json", "mosi")
setup_seed(1111); m_fv = CAREMSA_Minimal(c_fv).to(device)
loss_fv = CARELoss_Minimal(c_fv, label_std=1.4)
m_fv.train()
out_fv = m_fv((v, a, l), complete_input=(v, a, l), a_valid_mask=am, v_valid_mask=vm)
tot_fv, diag_fv = loss_fv(out_fv, y)
tot_fv.backward()
assert torch.isfinite(tot_fv)
assert diag_fv["branch_beta_nll_loss"] != "inactive" and diag_fv["branch_sl1_loss"] != "inactive"
assert diag_fv["ranking_loss"] == "inactive"
var_row_grads = [
    m_fv.uni_heads[i][4].weight.grad[1].abs().max().item()
    for i in range(3)
]
assert max(var_row_grads) == 0.0, f"Non-zero var row grad in G02_fixedvar: {var_row_grads}"
report["4_g02_fixedvar_ok"] = {"diag": diag_fv, "var_row_max_grad": max(var_row_grads)}
print(f"[4/5] G02_fixedvar forward/backward & zero var-row grad ({max(var_row_grads)}) OK | diag={diag_fv}")
del m_fv

# 5. MOSEI smoke test for G02_mosei
c_mosei = prep_cfg(ROOT / "configs/convergence/phase6/G02_mosei.json", "mosei")
cache_mosei = RawSplitCache("mosei")
cache_mosei.splits.pop("test", None)
assert "test" not in cache_mosei.splits
ds_m = LockedEvalDataset(cache_mosei.splits["valid"], (0.5, 0.5, 0.5), mask_seed=2026)
bm = next(iter(DataLoader(ds_m, batch_size=16, shuffle=False)))
lm, am_in, vm_in = bm["text_m"].to(device), bm["audio_m"].to(device), bm["vision_m"].to(device)
amm, vmm = bm["audio_valid_mask"].to(device), bm["vision_valid_mask"].to(device)
ym = bm["labels"]["M"].to(device)
setup_seed(1111); m_ms = CAREMSA_Minimal(c_mosei).to(device)
l_ms = CARELoss_Minimal(c_mosei, label_std=float(np.std(cache_mosei.splits["train"]["labels"])))
m_ms.train()
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    om = m_ms((vm_in, am_in, lm), complete_input=(vm_in, am_in, lm), a_valid_mask=amm, v_valid_mask=vmm)
    tm, dm = l_ms(om, ym)
tm.backward()
assert torch.isfinite(tm)
report["5_mosei_smoke_ok"] = {"epochs": c_mosei["epochs"], "diag": dm, "n_train": len(cache_mosei.splits["train"]["labels"]), "n_valid": len(cache_mosei.splits["valid"]["labels"])}
print(f"[5/5] MOSEI smoke test OK (n_train={report['5_mosei_smoke_ok']['n_train']}, n_valid={report['5_mosei_smoke_ok']['n_valid']}, epochs={c_mosei['epochs']})")

out_p = ROOT / "results/convergence/phase6/phase6_preflight.json"
out_p.write_text(json.dumps(report, indent=2))
print(f"\nALL 5 PHASE 6 PREFLIGHT CHECKS PASSED! Saved -> {out_p}")
