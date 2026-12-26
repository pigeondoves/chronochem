import os, sqlite3, time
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
        self.base_proj = nn.Sequential(
            nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 128)
        )
        self.fiber_proj = nn.Sequential(
            nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 64)
        )
        self.ehresmann_conn = nn.Bilinear(128, 64, 64)
        self.iqe = IQEHead(192, 64)

    def split_encode(self, x):
        b = F.normalize(self.base_proj(x), dim=-1)
        f = self.fiber_proj(x)
        f_corr = f + 0.1 * self.ehresmann_conn(b, f)
        z = torch.cat([b, f_corr], dim=-1)
        return b, f, f_corr, z

t0 = time.time()
emb_map = torch.load(CACHE, map_location="cpu", weights_only=False)
smiles_list = sorted(emb_map.keys())
s2i = {s: i for i, s in enumerate(smiles_list)}
X = torch.stack([emb_map[s] for s in smiles_list])
N = len(smiles_list)

conn = sqlite3.connect(DB)
cur = conn.cursor()
cur.execute("""
    SELECT e1.parent_smiles, e1.child_smiles, e2.child_smiles
    FROM paroutes_edges e1
    JOIN paroutes_edges e2
      ON e1.route_id = e2.route_id AND e1.child_smiles = e2.parent_smiles
    LIMIT 2000
""")
chains = []
for a, b, c in cur.fetchall():
    ca, cb, cc = canon(a), canon(b), canon(c)
    if ca in s2i and cb in s2i and cc in s2i and len({ca, cb, cc}) == 3:
        chains.append((s2i[ca], s2i[cb], s2i[cc]))
    if len(chains) >= 120:
        break
conn.close()

def d_from(A, B_hi, W, u):
    return ((torch.maximum(B_hi[u].unsqueeze(0), B_hi) - torch.minimum(A[u].unsqueeze(0), A)) - W).sum(-1)

def d_to(A, B_hi, W, t):
    return ((torch.maximum(B_hi, B_hi[t].unsqueeze(0)) - torch.minimum(A, A[t].unsqueeze(0))) - W[t].unsqueeze(0)).sum(-1)

def ablate(label, path):
    m = CausalFiberBundle()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    m.eval()
    keys = ["base_only", "fiber_only", "ehresmann_only", "bvp_no_gamma", "bvp_full", "bvp_cone_hinge", "hybrid_v3_geo"]
    ranks = {k: [] for k in keys}
    with torch.no_grad():
        B, Fr, Fc, Z = m.split_encode(X)
        A, B_hi, W = m.iqe.intervals(Z)
        Phi = W.sum(-1)
        for ia, ib, ic in chains:
            d_iqe = d_from(A, B_hi, W, ic) + d_to(A, B_hi, W, ia)
            db = (B - B[ic]).norm(dim=-1) + (B[ia] - B).norm(dim=-1)
            df = (Fr - Fr[ic]).norm(dim=-1) + (Fr[ia] - Fr).norm(dim=-1)
            g_cx = m.ehresmann_conn(B - B[ic], Fr[ic].unsqueeze(0).expand(N, -1))
            g_xa = m.ehresmann_conn(B[ia] - B, Fr)
            ddef = (Fr - Fr[ic] - 0.1 * g_cx).norm(dim=-1) + (Fr[ia] - Fr - 0.1 * g_xa).norm(dim=-1)
            hinge = F.relu(Phi[ic] - Phi) + F.relu(Phi - Phi[ia])

            scores = {
                "base_only": db,
                "fiber_only": df,
                "ehresmann_only": ddef,
                "bvp_no_gamma": d_iqe + 0.5 * db + 0.25 * df,
                "bvp_full": d_iqe + 0.5 * db + 0.25 * df + 0.25 * ddef,
                "bvp_cone_hinge": d_iqe + 0.5 * db + 0.25 * df + 0.25 * ddef + 0.5 * hinge,
                "hybrid_v3_geo": 2.0 * db + 0.5 * ddef + 0.25 * hinge,
            }
            for k, sc in scores.items():
                sc = sc.clone()
                sc[ia] = 1e9
                sc[ic] = 1e9
                tv = sc[ib].item()
                ranks[k].append(int((sc < tv).sum().item()) + 1)

    print(f"\n=== {label} (N={N}, chains={len(chains)}) ===")
    for k in keys:
        r = torch.tensor(ranks[k], dtype=torch.float32)
        print(
            f"  {k:15s} | R@1={(r<=1).float().mean()*100:5.1f}% | "
            f"R@5={(r<=5).float().mean()*100:5.1f}% | R@10={(r<=10).float().mean()*100:5.1f}% | "
            f"MRR={(1/r).mean():.4f} | med={int(r.median().item())}"
        )

ablate("v2 (baseline)", os.path.join(CHEM, "causal_fiber_v2.pt"))
ablate("v3 (Lean + anti-hub)", os.path.join(CHEM, "causal_fiber_v3.pt"))
print(f"\n[Done] {time.time()-t0:.2f}s")
