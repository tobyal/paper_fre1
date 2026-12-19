#!/usr/bin/env python3
"""Phase 8 4-item single-batch preflight verification (G03 vs G08 on CH-SIMS)."""
import json, sys, torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_fre1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exp_code"))

from scripts.eval_harness import RawSplitCache, DATASET_META, setup_seed
from exp_code.train_care import FastTrainDataset, compute_robust_train_stats
from exp_code.care_minimal import CAREMSA_Minimal, CARELoss_Minimal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = RawSplitCache("sims")
cache.splits.pop("test", None)
assert "test" not in cache.splits
tr = cache.splits["train"]
for k in ("labels", "labels_T", "labels_A", "labels_V"):
    arr = np.asarray(tr[k], dtype=np.float32)
    assert arr.shape == (1368,) and np.isfinite(arr).all() and arr.min() >= -1.0 and arr.max() <= 1.0

a_mean, a_std = compute_robust_train_stats(tr["audio"], tr["audio_lengths"])
v_mean, v_std = compute_robust_train_stats(tr["vision"], tr["vision_lengths"])
label_std = float(np.std(tr["labels"]))

ds = FastTrainDataset(tr, base_seed=1111, train_mode="lnln", whole_drop_prob=0.1)
ds.resample(1)
g = torch.Generator().manual_seed(1111 * 100003 + 1)
b = next(iter(DataLoader(ds, batch_size=64, shuffle=True, num_workers=0, generator=g)))

inc = (b["vision_m"].to(device), b["audio_m"].to(device), b["text_m"].to(device))
comp = (b["vision"].to(device), b["audio"].to(device), b["text"].to(device))
am, vm = b["audio_valid_mask"].to(device), b["vision_valid_mask"].to(device)
y = b["labels"]["M"].to(device)
y_modal = torch.cat([b["labels"]["T"], b["labels"]["A"], b["labels"]["V"]], dim=-1).to(device)
y_modal_as_M = y.view(-1, 1).expand(-1, 3)

def load_cfg(path):
    c = json.loads(Path(path).read_text())
    meta = DATASET_META["sims"]
    c["bert_pretrained"] = meta["bert_pretrained"]
    c["input_length"] = list(meta["input_length"])
    c["input_dims"] = list(meta["input_dims"])
    return c

c_g03 = load_cfg(ROOT / "configs/convergence/phase5/G03.json")
c_g08 = load_cfg(ROOT / "configs/convergence/phase8/G08.json")

# Check config diff is ONLY metadata + branch_target_mode
diff_keys = {k: (c_g03.get(k), c_g08.get(k)) for k in set(c_g03) | set(c_g08) if c_g03.get(k) != c_g08.get(k)}
assert set(diff_keys.keys()) <= {"config_name", "phase", "parent_config", "description", "branch_target_mode"}, f"Unexpected diff: {diff_keys}"

setup_seed(1111); m03 = CAREMSA_Minimal(c_g03).to(device); m03.set_input_stats(a_mean, a_std, v_mean, v_std)
setup_seed(1111); m08 = CAREMSA_Minimal(c_g08).to(device); m08.set_input_stats(a_mean, a_std, v_mean, v_std)
l03 = CARELoss_Minimal(c_g03, label_std=label_std)
l08 = CARELoss_Minimal(c_g08, label_std=label_std)

# 1. Identical forward outputs in eval mode
m03.eval(); m08.eval()
with torch.no_grad():
    o03 = m03(inc, comp, a_valid_mask=am, v_valid_mask=vm)
    o08 = m08(inc, comp, a_valid_mask=am, v_valid_mask=vm)
fwd_pred_diff = (o03["sentiment_preds"] - o08["sentiment_preds"]).abs().max().item()
fwd_mu_diff = (o03["uni_mu"] - o08["uni_mu"]).abs().max().item()
fwd_hat_diff = max((a - b_).abs().max().item() for a, b_ in zip(o03["hat_latents"], o08["hat_latents"]))
assert max(fwd_pred_diff, fwd_mu_diff, fwd_hat_diff) == 0.0, f"Forward diff non-zero: {fwd_pred_diff}, {fwd_mu_diff}, {fwd_hat_diff}"
print(f"[1/4] Identical forward outputs verified (pred={fwd_pred_diff}, mu={fwd_mu_diff}, hat={fwd_hat_diff})")

# 2-3. Same task & reconstruction losses; ONLY branch aux losses differ under y_modal vs y_M
tot03, d03 = l03(o03, y)
tot08, d08 = l08(o08, y, y_modal=y_modal)
task_diff = abs(d03["task_loss"] - d08["task_loss"])
rec_diff = abs(d03["reconstruction_loss"] - d08["reconstruction_loss"])
br_diff = abs(d03["branch_sl1_loss"] - d08["branch_sl1_loss"])
cbr_diff = abs(d03["complete_branch_aux_loss"] - d08["complete_branch_aux_loss"])
assert task_diff == 0.0 and rec_diff == 0.0, f"Task/Rec diff non-zero: {task_diff}, {rec_diff}"
assert br_diff > 1e-5 and cbr_diff > 1e-5, f"Branch aux should differ: {br_diff}, {cbr_diff}"
assert d08["branch_beta_nll_loss"] == "inactive" and d08["ranking_loss"] == "inactive"
print(f"[2-3/4] Task diff={task_diff}, Rec diff={rec_diff} | Branch SL1 diff={br_diff:.6f}, Comp branch diff={cbr_diff:.6f} (ONLY branch aux changed!)")

# 4. Replacing G08's [y_T, y_A, y_V] with [y_M, y_M, y_M] yields EXACT same total loss & gradients as G03
m03.train(); m08.train()
setup_seed(999); o03_tr = m03(inc, comp, a_valid_mask=am, v_valid_mask=vm); loss03, _ = l03(o03_tr, y); loss03.backward()
setup_seed(999); o08_tr = m08(inc, comp, a_valid_mask=am, v_valid_mask=vm); loss08_eq, _ = l08(o08_tr, y, y_modal=y_modal_as_M); loss08_eq.backward()
loss_eq_diff = abs(float(loss03.item()) - float(loss08_eq.item()))
max_grad_diff = 0.0
for (n1, p1), (n2, p2) in zip(m03.named_parameters(), m08.named_parameters()):
    assert n1 == n2
    if p1.grad is None and p2.grad is None:
        continue
    assert p1.grad is not None and p2.grad is not None, f"Grad None mismatch on {n1}"
    gd = (p1.grad - p2.grad).abs().max().item()
    if gd > max_grad_diff:
        max_grad_diff = gd
assert loss_eq_diff < 1e-7 and max_grad_diff < 1e-6, f"Equivalence check failed: loss={loss_eq_diff}, grad={max_grad_diff}"
print(f"[4/4] G08 with y_modal=[y_M,y_M,y_M] matches G03 exactly: loss_diff={loss_eq_diff:.3e}, max_grad_diff={max_grad_diff:.3e}")

# Also verify actual G08 backward with true [y_T, y_A, y_V] is finite and zero var-row grad
m08.zero_grad(set_to_none=True)
o08_real = m08(inc, comp, a_valid_mask=am, v_valid_mask=vm)
loss08_real, d08_real = l08(o08_real, y, y_modal=y_modal)
loss08_real.backward()
assert torch.isfinite(loss08_real)
var_row_max = max(m08.uni_heads[i][4].weight.grad[1].abs().max().item() for i in range(3))
assert var_row_max == 0.0

rep = {
    "config_diff_keys": list(diff_keys.keys()),
    "check1_forward_max_diff": {"pred": fwd_pred_diff, "mu": fwd_mu_diff, "hat": fwd_hat_diff},
    "check2_task_and_rec_diff": {"task": task_diff, "rec": rec_diff},
    "check3_branch_aux_diff": {"inc_branch_sl1": round(br_diff, 6), "comp_branch_sl1": round(cbr_diff, 6)},
    "check4_yM_equivalence": {"loss_diff": loss_eq_diff, "max_grad_diff": max_grad_diff},
    "real_g08_backward_finite": True,
    "real_g08_var_row_max_grad": var_row_max,
    "diag_g03": d03,
    "diag_g08": d08,
}
out_p = ROOT / "results/convergence/phase8/phase8_preflight.json"
out_p.write_text(json.dumps(rep, indent=2))
print(f"\nALL 4 PHASE 8 PREFLIGHT CHECKS PASSED! Saved -> {out_p}")
