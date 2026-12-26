#!/usr/bin/env python3
import argparse, json, os, resource, sqlite3, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HOME = os.path.expanduser("~")
CHEM = os.path.join(HOME, "chem")
DB = os.path.join(CHEM, "cartridge/chem_vault.sqlite")
MOL_DIR = os.path.join(CHEM, "molformer-xl")
V4_PATH = os.path.join(CHEM, "causal_fiber_v4.pt")
CACHE_1650 = os.path.join(CHEM, "cache_emb_1650.pt")
CHUNK_DIR = os.path.join(CHEM, "atlas_chunks")
OUT_QCFB = os.path.join(CHEM, "bundle_v4_full.qcfb")
MAGIC = b"QCFB\x01\x00\x00\x00"

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

class IQEHead(nn.Module):
    def __init__(self, in_dim=192, out_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
    def intervals(self, z):
        raw = self.proj(z)
        w = F.softplus(raw[..., 32:])
        return raw[..., :32], raw[..., :32] + w, w

class CausalFiberBundle(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_proj = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128))
        self.fiber_proj = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64))
        self.ehresmann_conn = nn.Bilinear(128, 64, 64)
        self.iqe = IQEHead(192, 64)
    def project(self, x):
        b = F.normalize(self.base_proj(x), dim=-1)
        f = self.fiber_proj(x)
        g = self.ehresmann_conn(b, f)
        z = torch.cat([b, f + 0.1 * g], dim=-1)
        _, _, w = self.iqe.intervals(z)
        return b, f, w.sum(-1)

def pack_qcfb(sd, smi_path, b_path, f_path, p_path, st_path, out_path):
    with open(smi_path, "rt", encoding="utf-8") as fs:
        smiles = [ln.rstrip("\n") for ln in fs]
    N = len(smiles)
    if N == 0:
        return
    B_np = np.fromfile(b_path, dtype=np.float16).reshape(N, 128)
    F_np = np.fromfile(f_path, dtype=np.float16).reshape(N, 64)
    P_np = np.fromfile(p_path, dtype=np.float16)
    st_np = np.fromfile(st_path, dtype=np.uint8)

    smi_buf = bytearray()
    smi_off = np.zeros(N + 1, dtype=np.uint32)
    for i, s in enumerate(smiles):
        b = s.encode("utf-8")
        smi_buf.extend(b)
        smi_off[i + 1] = len(smi_buf)

    w_meta, w_buf = {}, bytearray()
    for k, v in sd.items():
        arr = v.contiguous().numpy().astype(np.float32)
        raw = arr.tobytes()
        pad = (-len(w_buf)) & 63
        w_buf.extend(b"\x00" * pad)
        w_meta[k] = {"offset": len(w_buf), "shape": list(arr.shape), "nbytes": len(raw)}
        w_buf.extend(raw)

    blobs = {
        "B": B_np.tobytes(),
        "F": F_np.tobytes(),
        "Phi": P_np.tobytes(),
        "is_stock": st_np.tobytes(),
        "smi_off": smi_off.tobytes(),
        "smi_data": bytes(smi_buf),
        "weights": bytes(w_buf),
    }
    manifest = {
        "version": 1,
        "model": "causal_fiber_v4",
        "n_mols": N,
        "n_stock": int(st_np.sum()),
        "base_dim": 128,
        "fiber_dim": 64,
        "weights_meta": w_meta,
        "sections": {},
    }
    cur_off, section_data = 0, []
    for name, data in blobs.items():
        pad = (-cur_off) & 63
        cur_off += pad
        manifest["sections"][name] = {"offset": cur_off, "nbytes": len(data)}
        section_data.append((pad, data))
        cur_off += len(data)

    hdr = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(16 + len(hdr))) & 63
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as out:
        out.write(MAGIC)
        out.write(struct.pack("<Q", len(hdr)))
        out.write(hdr)
        out.write(b"\x00" * hdr_pad)
        for pad, data in section_data:
            if pad:
                out.write(b"\x00" * pad)
            out.write(data)
    os.replace(tmp_path, out_path)
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[PACK] {out_path} | N={N} | stock={int(st_np.sum())} | {sz_mb:.1f} MB | RAM={peak_mb():.1f} MB", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--pack-every", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(CHUNK_DIR, exist_ok=True)
    smi_path = os.path.join(CHUNK_DIR, "smiles.txt")
    b_path = os.path.join(CHUNK_DIR, "B.fp16.bin")
    f_path = os.path.join(CHUNK_DIR, "F.fp16.bin")
    p_path = os.path.join(CHUNK_DIR, "Phi.fp16.bin")
    st_path = os.path.join(CHUNK_DIR, "stock.u8.bin")

    done = set()
    if os.path.exists(smi_path):
        with open(smi_path, "rt", encoding="utf-8") as fs:
            done = {ln.rstrip("\n") for ln in fs if ln.strip()}
    print(f"[START] resuming with {len(done)} already encoded molecules", flush=True)

    conn = sqlite3.connect(DB)
    stock_list = [r[0] for r in conn.execute("SELECT canonical_smiles FROM stock") if r[0]]
    stock_set = set(stock_list)
    pr_set = set()
    for p, c in conn.execute("SELECT parent_smiles, child_smiles FROM paroutes_edges"):
        if p: pr_set.add(p)
        if c: pr_set.add(c)
    all_mols = [r[0] for r in conn.execute("SELECT canonical_smiles FROM molecules") if r[0]]
    conn.close()

    queue, seen = [], set(done)
    for src in (stock_list, sorted(pr_set), all_mols):
        for s in src:
            if s and s not in seen and len(s) <= 220:
                seen.add(s)
                queue.append(s)
    if args.limit > 0:
        queue = queue[:args.limit]
    print(f"[QUEUE] stock={len(stock_list)} | paroutes={len(pr_set)} | db_mols={len(all_mols)} | todo={len(queue)}", flush=True)

    model = CausalFiberBundle()
    sd = torch.load(V4_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()

    if os.path.exists(CACHE_1650):
        c1650 = torch.load(CACHE_1650, map_location="cpu", weights_only=False)
        imp_smi = [s for s in sorted(c1650.keys()) if s not in done]
        if imp_smi:
            with torch.no_grad():
                x = torch.stack([c1650[s] for s in imp_smi])
                b, f, phi = model.project(x)
            with open(smi_path, "at", encoding="utf-8") as fs, \
                 open(b_path, "ab") as fb, open(f_path, "ab") as ff, \
                 open(p_path, "ab") as fp, open(st_path, "ab") as fst:
                fs.write("\n".join(imp_smi) + "\n")
                fb.write(b.numpy().astype(np.float16).tobytes())
                ff.write(f.numpy().astype(np.float16).tobytes())
                fp.write(phi.numpy().astype(np.float16).tobytes())
                fst.write(np.array([1 if s in stock_set else 0 for s in imp_smi], dtype=np.uint8).tobytes())
            done.update(imp_smi)
            queue = [s for s in queue if s not in done]
            print(f"[CACHE] imported {len(imp_smi)} molecules from cache_emb_1650.pt", flush=True)
        del c1650

    if not queue:
        pack_qcfb(sd, smi_path, b_path, f_path, p_path, st_path, OUT_QCFB)
        print("[DONE] queue empty, monolith ready.", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(MOL_DIR, trust_remote_code=True)
    enc = AutoModel.from_pretrained(MOL_DIR, trust_remote_code=True)
    enc.eval()

    t0 = time.time()
    n_new = 0
    last_pack = len(done)
    stock_packed = False

    with open(smi_path, "at", encoding="utf-8") as fs, \
         open(b_path, "ab") as fb, open(f_path, "ab") as ff, \
         open(p_path, "ab") as fp, open(st_path, "ab") as fst:
        for ci in range(0, len(queue), args.chunk):
            chunk = queue[ci:ci + args.chunk]
            bs_list, fs_list, ps_list = [], [], []
            with torch.no_grad():
                for bi in range(0, len(chunk), args.batch):
                    sub = chunk[bi:bi + args.batch]
                    inp = tok(sub, padding=True, truncation=True, max_length=128, return_tensors="pt")
                    out = enc(**inp)
                    mask = inp["attention_mask"].unsqueeze(-1).float()
                    pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                    b, f, phi = model.project(pooled)
                    bs_list.append(b.numpy().astype(np.float16))
                    fs_list.append(f.numpy().astype(np.float16))
                    ps_list.append(phi.numpy().astype(np.float16))
            fs.write("\n".join(chunk) + "\n")
            fb.write(np.concatenate(bs_list, axis=0).tobytes())
            ff.write(np.concatenate(fs_list, axis=0).tobytes())
            fp.write(np.concatenate(ps_list, axis=0).tobytes())
            fst.write(np.array([1 if s in stock_set else 0 for s in chunk], dtype=np.uint8).tobytes())
            fs.flush(); fb.flush(); ff.flush(); fp.flush(); fst.flush()

            n_new += len(chunk)
            total = len(done) + n_new
            dt = time.time() - t0
            rate = n_new / max(dt, 1e-3)
            eta_h = (len(queue) - n_new) / max(rate, 1e-3) / 3600.0
            print(f"[PROG] total={total} (+{n_new}/{len(queue)}) | {rate:.2f} mol/s | ETA={eta_h:.2f}h | RAM={peak_mb():.1f} MB", flush=True)

            if (not stock_packed and total >= len(stock_list)) or (total - last_pack >= args.pack_every):
                pack_qcfb(sd, smi_path, b_path, f_path, p_path, st_path, OUT_QCFB)
                last_pack = total
                stock_packed = True

    pack_qcfb(sd, smi_path, b_path, f_path, p_path, st_path, OUT_QCFB)
    print(f"[ALL DONE] total={len(done)+n_new} in {(time.time()-t0)/3600:.2f}h | Peak RAM={peak_mb():.1f} MB", flush=True)

if __name__ == "__main__":
    main()
