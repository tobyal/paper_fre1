"""
Extract authentic frame-level HuBERT-base (audio, 768d, T<=128) and
MARLIN-ViT-base (facial video, 768d, T<=64) features for all 2,199 CMU-MOSI clips,
aligned 1-to-1 with official mosi/unaligned_50.pkl.
"""
import os, sys, glob, time, pickle, argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_fre1"
MOSI_PKL = os.path.join(ROOT, "data/mosi/unaligned_50.pkl")
RAW_DIR = os.path.join(ROOT, "data/mosi_raw/extracted")
OUT_DIR = os.path.join(ROOT, "data/mosi_ssl")
os.makedirs(OUT_DIR, exist_ok=True)

def build_clip_map():
    mp4_map = {}
    for dp, _, fn in os.walk(RAW_DIR):
        for f in fn:
            if f.lower().endswith(".mp4"):
                rel = os.path.relpath(os.path.join(dp, f), RAW_DIR).replace("\\", "/")
                parts = rel.split("/")
                vid = parts[-2]
                clip = os.path.splitext(parts[-1])[0]
                mp4_map[f"{vid}$_${clip}"] = os.path.join(dp, f)
    return mp4_map

def get_all_ids():
    d = pickle.load(open(MOSI_PKL, "rb"))
    ids = []
    for sp in ["train", "valid", "test"]:
        ids.extend(list(d[sp]["id"]))
    return ids

# ---------------- 1. HuBERT-base Audio Extraction ----------------
def decode_audio_16k(mp4_path):
    cmd = [
        "ffmpeg", "-v", "error", "-i", mp4_path,
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wav = np.frombuffer(proc.stdout, dtype=np.float32)
    if wav.size < 400:  # <25ms fallback
        wav = np.zeros(1600, dtype=np.float32)
    return wav

def extract_hubert(max_len=128):
    from transformers import HubertModel
    device = torch.device("cuda")
    t0 = time.time()
    print("[HuBERT] Loading facebook/hubert-base-ls960 + restoring exact pos_conv_embed weights...", flush=True)
    model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
    bin_files = glob.glob(os.path.join(ROOT, "data/hf_cache/hub/models--facebook--hubert-base-ls960/snapshots/*/pytorch_model.bin"))
    sd = torch.load(bin_files[0], map_location="cpu")
    with torch.no_grad():
        model.encoder.pos_conv_embed.conv.parametrizations.weight.original0.copy_(sd["encoder.pos_conv_embed.conv.weight_g"])
        model.encoder.pos_conv_embed.conv.parametrizations.weight.original1.copy_(sd["encoder.pos_conv_embed.conv.weight_v"])
    model = model.to(device).eval()

    mp4_map = build_clip_map()
    all_ids = get_all_ids()
    print(f"[HuBERT] Decoding 16kHz audio for {len(all_ids)} clips with 8 threads...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        wavs = list(ex.map(lambda sid: decode_audio_16k(mp4_map[sid]), all_ids))

    feats_dict = {}
    lens_dict = {}
    with torch.no_grad():
        for i, (sid, wav) in enumerate(zip(all_ids, wavs)):
            # Truncate pathological >45s clips to 45s to keep GPU memory safe
            if wav.size > 45 * 16000:
                wav = wav[:45 * 16000]
            w = torch.from_numpy(wav.copy()).to(device)
            # Standard HuBERT zero-mean unit-variance waveform normalization
            std = torch.sqrt(w.var(unbiased=False) + 1e-7)
            w = (w - w.mean()) / std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(w.unsqueeze(0), output_hidden_states=True)
                # Average last 4 transformer layers (layers 9..12): optimal prosody + semantics
                h = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0).squeeze(0).float()  # (T_50hz, 768)
            # Pool 50Hz -> 12.5Hz (4-frame chunks)
            T = h.size(0)
            if T >= 4:
                n_chunks = T // 4
                h = h[:n_chunks * 4].view(n_chunks, 4, 768).mean(dim=1)
            # If still > max_len, adaptive average pool to max_len so NO utterance tail is dropped
            if h.size(0) > max_len:
                h = F.adaptive_avg_pool1d(h.transpose(0, 1).unsqueeze(0), max_len).squeeze(0).transpose(0, 1)
            L = int(h.size(0))
            buf = np.zeros((max_len, 768), dtype=np.float32)
            buf[:L] = h.cpu().numpy()
            feats_dict[sid] = buf
            lens_dict[sid] = L
            if (i + 1) % 400 == 0 or (i + 1) == len(all_ids):
                print(f"[HuBERT] {i+1}/{len(all_ids)} done ({time.time()-t0:.1f}s), sample_L={L}", flush=True)

    out_path = os.path.join(OUT_DIR, "hubert_base_feats.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"feats": feats_dict, "lengths": lens_dict, "max_len": max_len}, f)
    print(f"[HuBERT] Saved -> {out_path} ({time.time()-t0:.1f}s)", flush=True)

# ---------------- 2. MARLIN-ViT-base Facial Video Extraction ----------------
def load_face_cropped_windows(mp4_path, max_windows=16, img_size=224):
    """
    Decode clip, detect stable utterance-level speaker face bbox via Haar cascade
    across 5 keyframes (1.45x square padding; fallback center-square), and return
    up to `max_windows` 16-frame clips: float32 numpy array (N_win, 3, 16, 224, 224) in [0, 1].
    """
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    if len(frames) == 0:
        return np.zeros((1, 3, 16, img_size, img_size), dtype=np.float32), 1

    H, W = frames[0].shape[:2]
    # Detect stable speaker face bbox across 5 keyframes
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = []
    for idx in np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int):
        gray = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) > 0:
            # Take largest face
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            boxes.append((x + fw / 2.0, y + fh / 2.0, max(fw, fh)))

    if boxes:
        cx = float(np.median([b[0] for b in boxes]))
        cy = float(np.median([b[1] for b in boxes]))
        sz = float(np.median([b[2] for b in boxes])) * 1.45
    else:
        cx, cy = W / 2.0, H / 2.0
        sz = min(W, H) * 0.85

    half = max(32.0, min(sz / 2.0, min(W, H) / 2.0))
    x1 = int(max(0, min(W - 2 * half, cx - half)))
    y1 = int(max(0, min(H - 2 * half, cy - half)))
    x2 = int(min(W, x1 + 2 * half))
    y2 = int(min(H, y1 + 2 * half))

    # Select frame indices: max_windows * 16 = 256 frames max (uniformly sampled if longer)
    max_frames = max_windows * 16
    nf = len(frames)
    if nf > max_frames:
        sel = np.linspace(0, nf - 1, max_frames, dtype=int)
        frames = [frames[j] for j in sel]
        nf = max_frames

    # Pad to multiple of 16 by repeating last frame
    n_win = max(1, (nf + 15) // 16)
    target_nf = n_win * 16
    while len(frames) < target_nf:
        frames.append(frames[-1])

    crops = np.empty((target_nf, img_size, img_size, 3), dtype=np.uint8)
    for j, fr in enumerate(frames):
        crop = fr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = fr
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crops[j] = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    # Reshape to (n_win, 16, H, W, 3) -> (n_win, 3, 16, H, W) in [0, 1]
    arr = crops.reshape(n_win, 16, img_size, img_size, 3).transpose(0, 4, 1, 2, 3).astype(np.float32) / 255.0
    return arr, n_win

def extract_marlin(max_windows=16):
    """
    Each 16-frame window yields 8 temporal tubelets (8 x 196 x 768).
    We group pairs of tubelets (4 tokens per 16-frame window = 133ms/token),
    so max_windows=16 -> max_len = 64 rich facial dynamics tokens per clip!
    """
    from transformers import AutoModel
    device = torch.device("cuda")
    t0 = time.time()
    max_len = max_windows * 4  # 64
    print("[MARLIN] Loading ControlNet/marlin_vit_base_ytf...", flush=True)
    model = AutoModel.from_pretrained("ControlNet/marlin_vit_base_ytf", trust_remote_code=True).to(device).eval()

    mp4_map = build_clip_map()
    all_ids = get_all_ids()
    feats_dict = {}
    lens_dict = {}

    # Process in chunks of 32 clips using 6 CPU worker threads for OpenCV decoding
    chunk_size = 32
    with ThreadPoolExecutor(max_workers=6) as ex:
        for start in range(0, len(all_ids), chunk_size):
            batch_ids = all_ids[start:start + chunk_size]
            decoded = list(ex.map(lambda sid: load_face_cropped_windows(mp4_map[sid], max_windows=max_windows), batch_ids))
            # Concatenate all windows in this chunk and forward in mini-batches of 32 windows
            all_wins = np.concatenate([d[0] for d in decoded], axis=0)
            win_counts = [d[1] for d in decoded]

            out_chunks = []
            with torch.no_grad():
                for w0 in range(0, all_wins.shape[0], 32):
                    x = torch.from_numpy(all_wins[w0:w0 + 32]).to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        # keep_seq=True -> (B, 8*196, 768)
                        seq = model(x, keep_seq=True)
                        # Reshape (B, 4, 2, 196, 768) -> spatial+2-tubelet mean -> (B, 4, 768)
                        tok4 = seq.view(seq.size(0), 4, 2, 196, 768).mean(dim=(2, 3)).float()
                    out_chunks.append(tok4.cpu().numpy())
            all_tok4 = np.concatenate(out_chunks, axis=0)  # (sum_wins, 4, 768)

            ptr = 0
            for sid, nw in zip(batch_ids, win_counts):
                clip_toks = all_tok4[ptr:ptr + nw].reshape(nw * 4, 768)
                ptr += nw
                L = min(max_len, clip_toks.shape[0])
                buf = np.zeros((max_len, 768), dtype=np.float32)
                buf[:L] = clip_toks[:L]
                feats_dict[sid] = buf
                lens_dict[sid] = int(L)

            done = min(start + chunk_size, len(all_ids))
            if done % 320 == 0 or done == len(all_ids):
                print(f"[MARLIN] {done}/{len(all_ids)} done ({time.time()-t0:.1f}s), last_wins={win_counts[-1]}", flush=True)

    out_path = os.path.join(OUT_DIR, "marlin_vit_base_feats.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"feats": feats_dict, "lengths": lens_dict, "max_len": max_len}, f)
    print(f"[MARLIN] Saved -> {out_path} ({time.time()-t0:.1f}s)", flush=True)

def build_combined_pkl():
    print("[BUILD] Merging HuBERT-base + MARLIN-ViT-base into mosi_ssl_hubert_marlin.pkl...", flush=True)
    orig = pickle.load(open(MOSI_PKL, "rb"))
    hub = pickle.load(open(os.path.join(OUT_DIR, "hubert_base_feats.pkl"), "rb"))
    mar = pickle.load(open(os.path.join(OUT_DIR, "marlin_vit_base_feats.pkl"), "rb"))

    out = {}
    for sp in ["train", "valid", "test"]:
        out[sp] = {}
        for k, v in orig[sp].items():
            out[sp][k] = v
        ids = orig[sp]["id"]
        a_arr = np.stack([hub["feats"][sid] for sid in ids], axis=0).astype(np.float32)
        a_len = np.array([hub["lengths"][sid] for sid in ids], dtype=np.int64)
        v_arr = np.stack([mar["feats"][sid] for sid in ids], axis=0).astype(np.float32)
        v_len = np.array([mar["lengths"][sid] for sid in ids], dtype=np.int64)
        assert np.isfinite(a_arr).all(), f"Non-finite audio in {sp}"
        assert np.isfinite(v_arr).all(), f"Non-finite vision in {sp}"
        out[sp]["audio"] = a_arr
        out[sp]["audio_lengths"] = a_len
        out[sp]["vision"] = v_arr
        out[sp]["vision_lengths"] = v_len
        print(f"  {sp:5s}: audio={a_arr.shape} (mean_len={a_len.mean():.1f}) | vision={v_arr.shape} (mean_len={v_len.mean():.1f})", flush=True)

    pkl_path = os.path.join(OUT_DIR, "mosi_ssl_hubert_marlin.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(out, f, protocol=4)
    print(f"[BUILD] DONE -> {pkl_path} ({os.path.getsize(pkl_path)/(1024**2):.1f} MB)", flush=True)

    # Immediate Linear Probe Audit: Legacy (COVAREP/Facet) vs SSL (HuBERT/MARLIN) on Train -> Valid & Test
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    print("\n=== UNIMODAL AFFECTIVE SNR AUDIT (RIDGE LINEAR PROBE ON MEAN-POOLED FEATURES) ===", flush=True)
    def pool_valid(arr, lens):
        res = []
        for x, l in zip(arr, lens):
            l = max(1, min(int(l), x.shape[0]))
            res.append(x[:l].mean(axis=0))
        return np.stack(res, axis=0)

    for tag, data in [("Legacy MOSI (COVAREP 5d / Facet 20d)", orig), ("SSL MOSI (HuBERT 768d / MARLIN 768d)", out)]:
        print(f"\n--- {tag} ---", flush=True)
        y_tr = np.array(data["train"]["regression_labels"], dtype=np.float32)
        y_va = np.array(data["valid"]["regression_labels"], dtype=np.float32)
        y_te = np.array(data["test"]["regression_labels"], dtype=np.float32)
        for mod, lkey in [("audio", "audio_lengths"), ("vision", "vision_lengths")]:
            X_tr = pool_valid(data["train"][mod], data["train"][lkey])
            X_va = pool_valid(data["valid"][mod], data["valid"][lkey])
            X_te = pool_valid(data["test"][mod], data["test"][lkey])
            sc = StandardScaler().fit(X_tr)
            X_tr_s, X_va_s, X_te_s = sc.transform(X_tr), sc.transform(X_va), sc.transform(X_te)
            best_a, best_vm = None, 1e9
            for alpha in [1.0, 10.0, 100.0, 1000.0, 5000.0]:
                reg = Ridge(alpha=alpha).fit(X_tr_s, y_tr)
                vm = float(np.mean(np.abs(reg.predict(X_va_s) - y_va)))
                if vm < best_vm:
                    best_vm, best_a = vm, alpha
            reg = Ridge(alpha=best_a).fit(X_tr_s, y_tr)
            pred_te = reg.predict(X_te_s)
            mae_te = float(np.mean(np.abs(pred_te - y_te)))
            corr_te = float(np.corrcoef(pred_te, y_te)[0, 1])
            print(f"  {mod:6s} (alpha={best_a:6.1f}): Val MAE={best_vm:.4f} | Test MAE={mae_te:.4f}, Corr={corr_te:.4f}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["hubert", "marlin", "build"], required=True)
    args = ap.parse_args()
    if args.stage == "hubert":
        extract_hubert()
    elif args.stage == "marlin":
        extract_marlin()
    elif args.stage == "build":
        build_combined_pkl()
