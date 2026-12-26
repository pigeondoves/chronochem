import io, json, mmap, os, sqlite3, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import Chem
    def canon(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, canonical=True) if m is not None else s
except Exception:
    def canon(s):
        return s

HOME = os.path.expanduser("~")
CHEM = os.path.join(HOME, "chem")
DB = os.path.join(CHEM, "cartridge/chem_vault.sqlite")
CACHE = os.path.join(CHEM, "cache_emb_1650.pt")
V4_PATH = os.path.join(CHEM, "causal_fiber_v4.pt")
OUT_PATH = os.path.join(CHEM, "bundle_v4.qcfb")

class IQEHead(nn.Module):
    def __init__(self, in_dim=192, out_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
    def intervals(self, z):
        raw = self.proj(z)
        a = raw[..., :32]
        w = F.softplus(raw[..., 32:])
        return a, a + w, w

class CausalFiberBundle(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_proj = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128))
        self.fiber_proj = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64))
        self.ehresmann_conn = nn.Bilinear(128, 64, 64)
        self.iqe = IQEHead(192, 64)
    def split_encode(self, x):
        b = F.normalize(self.base_proj(x), dim=-1)
        f = self.fiber_proj(x)
        f_corr = f + 0.1 * self.ehresmann_conn(b, f)
        return b, f, f_corr, torch.cat([b, f_corr], dim=-1)

t0 = time.time()
emb_map = torch.load(CACHE, map_location="cpu", weights_only=False)
smiles = sorted(emb_map.keys())
X = torch.stack([emb_map[s] for s in smiles])
N = len(smiles)

# Один раз тянем маску is_stock из SQLite (после упаковки БД больше не нужна!)
stock_set = set()
conn = sqlite3.connect(DB)
for (s,) in conn.execute("SELECT canonical_smiles FROM stock"):
    stock_set.add(s)
conn.close()
is_stock = np.array([1 if s in stock_set else 0 for s in smiles], dtype=np.uint8)

# Предпросчитываем B, F, Phi через v4
m = CausalFiberBundle()
sd = torch.load(V4_PATH, map_location="cpu", weights_only=True)
m.load_state_dict(sd, strict=True)
m.eval()
with torch.no_grad():
    B, Fr, _, Z = m.split_encode(X)
    _, _, W = m.iqe.intervals(Z)
    Phi = W.sum(-1)

B_np = B.numpy().astype(np.float16)
F_np = Fr.numpy().astype(np.float16)
P_np = Phi.numpy().astype(np.float16)

# Таблица строк SMILES + uint32 смещения
smi_buf = bytearray()
smi_off = np.zeros(N + 1, dtype=np.uint32)
for i, s in enumerate(smiles):
    b = s.encode("utf-8")
    smi_buf.extend(b)
    smi_off[i + 1] = len(smi_buf)
smi_bytes = bytes(smi_buf)

# Упаковываем веса v4 в бинарный буфер (без pickle!)
blobs = {
    "B": B_np.tobytes(),
    "F": F_np.tobytes(),
    "Phi": P_np.tobytes(),
    "is_stock": is_stock.tobytes(),
    "smi_off": smi_off.tobytes(),
    "smi_data": smi_bytes,
}
weights_meta = {}
w_offset = 0
w_buf = bytearray()
for k, v in sd.items():
    arr = v.contiguous().numpy().astype(np.float32)
    raw = arr.tobytes()
    pad = (-len(w_buf)) & 63
    w_buf.extend(b"\x00" * pad)
    weights_meta[k] = {"offset": len(w_buf), "shape": list(arr.shape), "nbytes": len(raw)}
    w_buf.extend(raw)
blobs["weights"] = bytes(w_buf)

# Собираем единый файл: MAGIC(8) + HDR_LEN(8) + JSON_MANIFEST + PAD(64) + PAYLOAD
MAGIC = b"QCFB\x01\x00\x00\x00"
manifest = {
    "version": 1,
    "model": "causal_fiber_v4",
    "n_mols": N,
    "n_stock": int(is_stock.sum()),
    "base_dim": 128,
    "fiber_dim": 64,
    "weights_meta": weights_meta,
    "sections": {},
}
# Предварительный расчёт выровненных смещений секций
cur_off = 0
section_data = []
for name, data in blobs.items():
    pad = (-cur_off) & 63
    cur_off += pad
    manifest["sections"][name] = {"offset": cur_off, "nbytes": len(data)}
    section_data.append((pad, data))
    cur_off += len(data)

hdr_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
hdr_pad = (-(16 + len(hdr_bytes))) & 63
with open(OUT_PATH, "wb") as out:
    out.write(MAGIC)
    out.write(struct.pack("<Q", len(hdr_bytes)))
    out.write(hdr_bytes)
    out.write(b"\x00" * hdr_pad)
    for pad, data in section_data:
        if pad:
            out.write(b"\x00" * pad)
        out.write(data)

sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
print(f"=== MONOLITH PACKED ===")
print(f"  path: {OUT_PATH} ({sz_mb:.2f} MB) | N={N} | stock_hits={int(is_stock.sum())}")
for k, v in manifest["sections"].items():
    print(f"  section {k:10s}: {v['nbytes']/1024:7.1f} KB")

# === ЧИСТОЕ MMAP-ЧТЕНИЕ БЕЗ SQLITE ===
t_q = time.time()
with open(OUT_PATH, "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:8] == MAGIC, "bad magic"
    hlen = struct.unpack("<Q", mm[8:16])[0]
    m2 = json.loads(mm[16:16 + hlen].decode("utf-8"))
    base = 16 + hlen + ((-(16 + hlen)) & 63)

    def view(name, dtype, shape=None):
        s = m2["sections"][name]
        arr = np.frombuffer(mm, dtype=dtype, count=s["nbytes"] // np.dtype(dtype).itemsize, offset=base + s["offset"])
        return arr.reshape(shape) if shape else arr

    B_mm = view("B", np.float16, (m2["n_mols"], m2["base_dim"]))
    F_mm = view("F", np.float16, (m2["n_mols"], m2["fiber_dim"]))
    P_mm = view("Phi", np.float16)
    st_mm = view("is_stock", np.uint8)
    off_mm = view("smi_off", np.uint32)
    smi_sec = base + m2["sections"]["smi_data"]["offset"]

    def get_smi(i):
        return mm[smi_sec + int(off_mm[i]):smi_sec + int(off_mm[i + 1])].decode("utf-8")

    # Контрольный запрос: 3 ближайших стоковых прекурсора к случайной нестоковой молекуле
    non_stock = np.where(st_mm == 0)[0]
    qi = int(non_stock[0])
    qb = B_mm[qi].astype(np.float32)
    dists = np.linalg.norm(B_mm.astype(np.float32) - qb, axis=1)
    dists[st_mm == 0] = 1e9
    top3 = np.argsort(dists)[:3]
    q_ms = (time.time() - t_q) * 1000.0
    print(f"\n=== MMAP VERIFY (NO SQLITE) in {q_ms:.2f} ms ===")
    print(f"  query mol [{qi}] Phi={float(P_mm[qi]):.2f} | {get_smi(qi)[:70]}")
    for j in top3:
        print(f"    -> stock [{int(j)}] dB={dists[j]:.3f} Phi={float(P_mm[j]):.2f} | {get_smi(int(j))[:65]}")
    del B_mm, F_mm, P_mm, st_mm, off_mm
    mm.close()
print(f"[Done] {time.time()-t0:.2f}s")
