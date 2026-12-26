import os, random, sqlite3, time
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

torch.manual_seed(42)
random.seed(42)

HOME = os.path.expanduser("~")
CHEM = os.path.join(HOME, "chem")
DB = os.path.join(CHEM, "cartridge/chem_vault.sqlite")
CACHE = os.path.join(CHEM, "cache_emb_1650.pt")
V2_PATH = os.path.join(CHEM, "causal_fiber_v2.pt")
V3_PATH = os.path.join(CHEM, "causal_fiber_v3.pt")
V4_PATH = os.path.join(CHEM, "causal_fiber_v4.pt")

class IQEHead(nn.Module):
    def __init__(self, in_dim=192, out_dim=64):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def intervals(self, z):
        raw = self.proj(z)
        a = raw[..., :32]
        w = F.softplus(raw[..., 32:])
        return a, a + w, w

    def decompose(self, zu, zv):
        au, bu, wu = self.intervals(zu)
        av, bv, wv = self.intervals(zv)
        d_uv = ((torch.maximum(bu, bv) - torch.minimum(au, av)) - wv).sum(-1)
        d_vu = ((torch.maximum(bv, bu) - torch.minimum(av, au)) - wu).sum(-1)
        return d_uv, d_vu, 0.5 * (d_uv + d_vu), wu.sum(-1), wv.sum(-1), wu, wv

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

uspto = torch.load(os.path.join(CHEM, "uspto_clean.pt"), map_location="cpu", weights_only=False)
def main_frag(rxn_side):
    parts = [p for p in rxn_side.split(".") if p]
    return canon(max(parts, key=len)) if parts else ""

def sample_pairs(lst, n):
    out = []
    for r, p in random.sample(lst, min(len(lst), n * 2)):
        rm, pm = main_frag(r), main_frag(p)
        if rm in s2i and pm in s2i and rm != pm:
            out.append((s2i[rm], s2i[pm]))
        if len(out) >= n:
            break
    return out

tr_pairs = sample_pairs(uspto["train"], 512)
te_pairs = sample_pairs(uspto["test"], 256)
xr_tr = X[[r for r, _ in tr_pairs]]
xp_tr = X[[p for _, p in tr_pairs]]
xr_te = X[[r for r, _ in te_pairs]]
xp_te = X[[p for _, p in te_pairs]]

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
print(f"[Data] Pool={N} | train={len(tr_pairs)} | test={len(te_pairs)} | chains={len(chains)}")

# Train v4: freeze base_proj from v2, sharpen fiber_proj + ehresmann_conn + iqe
m_v4 = CausalFiberBundle()
m_v4.load_state_dict(torch.load(V2_PATH, map_location="cpu", weights_only=True), strict=True)
for p in m_v4.base_proj.parameters():
    p.requires_grad = False

opt = torch.optim.AdamW([p for p in m_v4.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4)
m_v4.train()
for step in range(100):
    opt.zero_grad()
    br, fr, _, zr = m_v4.split_encode(xr_tr)
    bp, fp, _, zp = m_v4.split_encode(xp_tr)
    _, _, d_sym, phi_r, phi_p, wr, wp = m_v4.iqe.decompose(zr, zp)
    perm = torch.randperm(zp.size(0))
    _, _, d_sym_rnd, _, _, _, _ = m_v4.iqe.decompose(zr, zp[perm])

    # Ehresmann parallel-transport contrast on real vs random pairs
    g_rp = m_v4.ehresmann_conn(bp - br, fr)
    def_rp = (fp - fr - 0.1 * g_rp).norm(dim=-1)
    g_rn = m_v4.ehresmann_conn(bp[perm] - br, fr)
    def_rn = (fp[perm] - fr - 0.1 * g_rn).norm(dim=-1)

    l_pull = d_sym.mean()
    l_neg = F.relu(3.0 - d_sym_rnd).mean()
    l_arrow = F.relu(0.6 - (phi_p - phi_r)).mean()
    l_antihub = 5e-4 * (wr.pow(2).sum(-1).mean() + wp.pow(2).sum(-1).mean())
    l_conn = 0.5 * def_rp.mean() + 0.5 * F.relu(1.5 - def_rn).mean()

    loss = l_pull + 1.5 * l_neg + 1.5 * l_arrow + l_antihub + l_conn
    loss.backward()
    opt.step()

torch.save(m_v4.state_dict(), V4_PATH)

def roc_auc_simple(pos_d, neg_d):
    scores = torch.cat([-pos_d, -neg_d])
    labels = torch.cat([torch.ones_like(pos_d), torch.zeros_like(neg_d)])
    y = labels[torch.argsort(scores, descending=True)]
    tps = torch.cumsum(y, dim=0)
    fps = torch.cumsum(1 - y, dim=0)
    return torch.trapz(tps / max(y.sum().item(), 1.0), fps / max((1 - y).sum().item(), 1.0)).item()

def full_eval(label, path):
    m = CausalFiberBundle()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    m.eval()
    with torch.no_grad():
        _, _, _, zr = m.split_encode(xr_te)
        _, _, _, zp = m.split_encode(xp_te)
        d_fwd, d_rev, _, phi_r, phi_p, _, _ = m.iqe.decompose(zr, zp)
        perm = torch.randperm(zp.size(0))
        d_rnd, _, _, _, _, _, _ = m.iqe.decompose(zr, zp[perm])
        l2_err = ((d_fwd - d_rev) - (phi_r - phi_p)).abs().max().item()

        B, Fr, _, Z = m.split_encode(X)
        A, B_hi, W = m.iqe.intervals(Z)
        Phi = W.sum(-1)

        # PaRoutes monotonic arrow & 3-cycle Lean Lemma 4 check
        ia_t = torch.tensor([c[0] for c in chains])
        ib_t = torch.tensor([c[1] for c in chains])
        ic_t = torch.tensor([c[2] for c in chains])
        pa, pb, pc = Phi[ia_t], Phi[ib_t], Phi[ic_t]
        mono_ok = ((pa > pb) & (pb > pc)).float().mean().item() * 100
        mono_bad = ((pc > pb) & (pb > pa)).float().mean().item() * 100
        d_ab, d_ba, _, _, _, _, _ = m.iqe.decompose(Z[ia_t], Z[ib_t])
        d_bc, d_cb, _, _, _, _, _ = m.iqe.decompose(Z[ib_t], Z[ic_t])
        d_ca, d_ac, _, _, _, _, _ = m.iqe.decompose(Z[ic_t], Z[ia_t])
        l4_err = ((d_ab - d_ba) + (d_bc - d_cb) + (d_ca - d_ac)).abs().max().item()

        keys = ["base_only", "fiber_only", "ehresmann_only", "hybrid_v3_geo"]
        ranks = {k: [] for k in keys}
        for ia, ib, ic in chains:
            db = (B - B[ic]).norm(dim=-1) + (B[ia] - B).norm(dim=-1)
            df = (Fr - Fr[ic]).norm(dim=-1) + (Fr[ia] - Fr).norm(dim=-1)
            g_cx = m.ehresmann_conn(B - B[ic], Fr[ic].unsqueeze(0).expand(N, -1))
            g_xa = m.ehresmann_conn(B[ia] - B, Fr)
            ddef = (Fr - Fr[ic] - 0.1 * g_cx).norm(dim=-1) + (Fr[ia] - Fr - 0.1 * g_xa).norm(dim=-1)
            hinge = F.relu(Phi[ic] - Phi) + F.relu(Phi - Phi[ia])
            sc_map = {
                "base_only": db,
                "fiber_only": df,
                "ehresmann_only": ddef,
                "hybrid_v3_geo": 2.0 * db + 0.5 * ddef + 0.25 * hinge,
            }
            for k, sc in sc_map.items():
                sc = sc.clone()
                sc[ia] = 1e9
                sc[ic] = 1e9
                tv = sc[ib].item()
                ranks[k].append(int((sc < tv).sum().item()) + 1)

        print(f"\n=== {label} ===")
        print(f"  USPTO K=1 | fwd={d_fwd.mean():.3f} rev={d_rev.mean():.3f} rnd={d_rnd.mean():.3f} | fwd<rev={(d_fwd<d_rev).float().mean()*100:.1f}% | AUC={roc_auc_simple(d_fwd, d_rnd):.4f} | mean_Phi={(0.5*(phi_r+phi_p)).mean():.2f}")
        print(f"  Arrow/L4  | Phi(a>b>c)={mono_ok:.1f}% vs rev={mono_bad:.1f}% | L2_err={l2_err:.2e} | L4_drift={l4_err:.2e}")
        for k in keys:
            r = torch.tensor(ranks[k], dtype=torch.float32)
            print(f"  {k:15s} | R@1={(r<=1).float().mean()*100:5.1f}% | R@5={(r<=5).float().mean()*100:5.1f}% | R@10={(r<=10).float().mean()*100:5.1f}% | MRR={(1/r).mean():.4f} | med={int(r.median().item())}")

full_eval("v2 (baseline)", V2_PATH)
full_eval("v3 (unfrozen)", V3_PATH)
full_eval("v4 (frozen B + sharpened Γ/Φ)", V4_PATH)
print(f"\nSaved: {V4_PATH} | Elapsed: {time.time()-t0:.2f}s")
