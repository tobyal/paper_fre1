"""
Extract affect-aligned FER-ViT-base (trpakov/vit-face-expression) facial features
for all 2,199 CMU-MOSI clips (face-cropped, up to T_V=64 frames @ ~4 fps).
Saves both 768-d CLS embeddings and 7-d expression logits, then runs the exact
unimodal Ridge SNR + 62-way Speaker-ID audit vs MARLIN-ViT-base & Legacy Facet.
"""
import os, time, pickle
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
MOSI_PKL = os.path.join(ROOT, "data/mosi/unaligned_50.pkl")
RAW_DIR = os.path.join(ROOT, "data/mosi_raw/extracted")
OUT_DIR = os.path.join(ROOT, "data/mosi_ssl")

def build_clip_map():
    mp4_map = {}
    for dp, _, fn in os.walk(RAW_DIR):
        for f in fn:
            if f.lower().endswith(".mp4"):
                rel = os.path.relpath(os.path.join(dp, f), RAW_DIR).replace("\\", "/")
                parts = rel.split("/")
                mp4_map[f"{parts[-2]}$_${os.path.splitext(parts[-1])[0]}"] = os.path.join(dp, f)
    return mp4_map

def load_face_frames(mp4_path, max_frames=64, stride=4, img_size=224):
    """Sample ~7.5 fps (stride=4 @ 30fps), capped at 64 frames uniformly if longer."""
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    if not frames:
        return np.zeros((1, img_size, img_size, 3), dtype=np.uint8)

    H, W = frames[0].shape[:2]
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = []
    for idx in np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int):
        gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            boxes.append((x + fw / 2.0, y + fh / 2.0, max(fw, fh)))
    if boxes:
        cx, cy = float(np.median([b[0] for b in boxes])), float(np.median([b[1] for b in boxes]))
        sz = float(np.median([b[2] for b in boxes])) * 1.35
    else:
        cx, cy, sz = W / 2.0, H / 2.0, min(W, H) * 0.80
    half = max(32.0, min(sz / 2.0, min(W, H) / 2.0))
    x1 = int(max(0, min(W - 2 * half, cx - half)))
    y1 = int(max(0, min(H - 2 * half, cy - half)))
    x2, y2 = int(min(W, x1 + 2 * half)), int(min(H, y1 + 2 * half))

    nf = len(frames)
    idxs = np.arange(0, nf, stride)
    if len(idxs) > max_frames:
        idxs = np.linspace(0, nf - 1, max_frames, dtype=int)
    if len(idxs) == 0:
        idxs = np.array([0])

    out = np.empty((len(idxs), img_size, img_size, 3), dtype=np.uint8)
    for j, idx in enumerate(idxs):
        crop = frames[idx][y1:y2, x1:x2]
        if crop.size == 0: crop = frames[idx]
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        out[j] = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return out

def main():
    t0 = time.time()
    device = torch.device("cuda")
    mid = "trpakov/vit-face-expression"
    print(f"[FER-ViT] Downloading/loading {mid}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModelForImageClassification.from_pretrained(mid).to(device).eval()
    mean = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

    orig = pickle.load(open(MOSI_PKL, "rb"))
    all_ids = [sid for sp in ["train", "valid", "test"] for sid in orig[sp]["id"]]
    mp4_map = build_clip_map()

    max_len = 64
    feats_768, feats_7, lens = {}, {}, {}

    chunk_size = 64
    with ThreadPoolExecutor(max_workers=8) as ex:
        for start in range(0, len(all_ids), chunk_size):
            batch_ids = all_ids[start:start + chunk_size]
            decoded = list(ex.map(lambda sid: load_face_frames(mp4_map[sid], max_frames=max_len), batch_ids))
            counts = [x.shape[0] for x in decoded]
            all_imgs = np.concatenate(decoded, axis=0)  # (N_frames, 224, 224, 3)

            cls_chunks, log_chunks = [], []
            with torch.no_grad():
                for i0 in range(0, all_imgs.shape[0], 128):
                    x = torch.from_numpy(all_imgs[i0:i0 + 128]).to(device, non_blocking=True)
                    x = x.permute(0, 3, 1, 2).float() / 255.0
                    x = (x - mean) / std
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(pixel_values=x, output_hidden_states=True)
                        cls_emb = out.hidden_states[-1][:, 0, :].float()  # (B, 768)
                        logits = out.logits.float()                        # (B, 7)
                    cls_chunks.append(cls_emb.cpu().numpy())
                    log_chunks.append(logits.cpu().numpy())
            all_cls = np.concatenate(cls_chunks, axis=0)
            all_log = np.concatenate(log_chunks, axis=0)

            ptr = 0
            for sid, c in zip(batch_ids, counts):
                L = min(max_len, c)
                b768 = np.zeros((max_len, 768), dtype=np.float32)
                b768[:L] = all_cls[ptr:ptr + L]
                b7 = np.zeros((max_len, 7), dtype=np.float32)
                b7[:L] = all_log[ptr:ptr + L]
                feats_768[sid] = b768
                feats_7[sid] = b7
                lens[sid] = int(L)
                ptr += c

            done = min(start + chunk_size, len(all_ids))
            if done % 640 == 0 or done == len(all_ids):
                print(f"[FER-ViT] {done}/{len(all_ids)} done ({time.time()-t0:.1f}s)", flush=True)

    p768 = os.path.join(OUT_DIR, "fer_vit_base_768.pkl")
    p7 = os.path.join(OUT_DIR, "fer_vit_base_logits7.pkl")
    with open(p768, "wb") as f:
        pickle.dump({"feats": feats_768, "lengths": lens, "max_len": max_len}, f)
    with open(p7, "wb") as f:
        pickle.dump({"feats": feats_7, "lengths": lens, "max_len": max_len}, f)
    print(f"[FER-ViT] Saved {p768} & {p7} ({time.time()-t0:.1f}s)", flush=True)

    # Audit SNR + 62-way Speaker-ID separability!
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score

    y_tr = np.array(orig["train"]["regression_labels"], dtype=np.float32)
    y_va = np.array(orig["valid"]["regression_labels"], dtype=np.float32)
    y_te = np.array(orig["test"]["regression_labels"], dtype=np.float32)
    vids_tr = np.array([sid.split("$_$")[0] for sid in orig["train"]["id"]])

    print("\n=== AFFECT-ALIGNED FER-ViT-BASE DIAGNOSTIC AUDIT ===", flush=True)
    for name, fdict in [("FER-ViT CLS (768d)", feats_768), ("FER-ViT Logits (7d)", feats_7)]:
        def pool(sp):
            return np.stack([fdict[sid][:max(1, lens[sid])].mean(axis=0) for sid in orig[sp]["id"]], axis=0)
        Xtr, Xva, Xte = pool("train"), pool("valid"), pool("test")
        sc = StandardScaler().fit(Xtr)
        best_a, best_vm = None, 1e9
        for a in [0.1, 1.0, 10.0, 100.0, 1000.0, 5000.0, 20000.0]:
            reg = Ridge(alpha=a).fit(sc.transform(Xtr), y_tr)
            vm = float(np.mean(np.abs(reg.predict(sc.transform(Xva)) - y_va)))
            if vm < best_vm: best_vm, best_a = vm, a
        reg = Ridge(alpha=best_a).fit(sc.transform(Xtr), y_tr)
        p = reg.predict(sc.transform(Xte))
        sp_acc = cross_val_score(LogisticRegression(C=0.1, max_iter=200), sc.transform(Xtr), vids_tr, cv=3).mean()
        print(f"  {name:22s} (alpha={best_a:7.1f}): Val MAE={best_vm:.4f} | Test MAE={np.mean(np.abs(p-y_te)):.4f}, Corr={np.corrcoef(p,y_te)[0,1]:.4f} | Speaker-ID 3-fold Acc={sp_acc*100:.2f}%", flush=True)

if __name__ == "__main__":
    main()
