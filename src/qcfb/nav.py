#!/usr/bin/env python3
import argparse, json, mmap, os, struct, time
import numpy as np

try:
    from rdkit import Chem
    def canon(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, canonical=True) if m is not None else s.strip()
    HAS_RDKIT = True
except Exception:
    def canon(s):
        return s.strip()
    HAS_RDKIT = False

HOME = os.path.expanduser("~")
DEFAULT_BUNDLE = os.environ.get("QCFB_BUNDLE") or (
    os.path.join(HOME, "chem/bundle_v4_full.qcfb")
    if os.path.exists(os.path.join(HOME, "chem/bundle_v4_full.qcfb"))
    else os.path.join(HOME, "chem/bundle_v4.qcfb")
)
SIDECAR_PATH = os.environ.get("QCFB_SIDECAR", os.path.join(HOME, "chem/user_atlas.jsonl"))
MOL_DIR = os.environ.get("QCFB_MOLFORMER", os.path.join(HOME, "chem/molformer-xl"))
MAGIC = b"QCFB\x01\x00\x00\x00"

I18N = {
    "en": {
        "title": "QCFB Navigator",
        "stock_lbl": "stock",
        "examples": "Examples:",
        "target": "Target",
        "start": "Start ",
        "search_stock": "Stock precursor search",
        "bridge": "Bridge c->b->a",
        "time": "time",
        "ms": "ms",
        "mode_exact": "exact",
        "mode_fast": "prefilter",
        "ext_encode": "not in atlas — encoding via MoLFormer-XL + v4 weights from .qcfb...",
        "add_exists": "Already in main monolith",
        "add_ok": "Saved to sidecar",
        "missing_bundle": "Bundle not found. Pass --bundle PATH or set QCFB_BUNDLE.",
        "repl_hint": "Interactive mode. Type '<SMILES>' (stock search), '<SRC> -> <DST>' (bridge), or /help",
        "repl_help": "Commands: /fast [K] (2-stage top-K by dB, default 2048) | /exact (full scan) | /lang en|ru|zh | /top N | /help | /q",
    },
    "ru": {
        "title": "QCFB Штурман",
        "stock_lbl": "сток",
        "examples": "Примеры:",
        "target": "Цель ",
        "start": "Старт",
        "search_stock": "Поиск стока",
        "bridge": "Мост c->b->a",
        "time": "время",
        "ms": "мс",
        "mode_exact": "точный",
        "mode_fast": "предфильтр",
        "ext_encode": "не найден в атласе — кодирую через MoLFormer-XL + веса v4 из .qcfb...",
        "add_exists": "Уже есть в основном монолите",
        "add_ok": "Сохранено в sidecar",
        "missing_bundle": "Монолит не найден. Укажите --bundle PATH или QCFB_BUNDLE.",
        "repl_hint": "Интерактивный режим. Введите '<SMILES>' (поиск стока), '<SRC> -> <DST>' (мост) или /help",
        "repl_help": "Команды: /fast [K] (2-ступенчатый топ-K по dB, дефолт 2048) | /exact (полный проход) | /lang en|ru|zh | /top N | /help | /q",
    },
    "zh": {
        "title": "QCFB 导航器",
        "stock_lbl": "原料库",
        "examples": "示例:",
        "target": "目标",
        "start": "起点",
        "search_stock": "原料前体检索",
        "bridge": "桥接路径 c->b->a",
        "time": "耗时",
        "ms": "毫秒",
        "mode_exact": "精确全扫",
        "mode_fast": "预筛",
        "ext_encode": "未在图谱中找到 — 正通过 MoLFormer-XL 与 .qcfb 内置 v4 权重编码...",
        "add_exists": "已存在于主图谱中",
        "add_ok": "已写入侧边索引",
        "missing_bundle": "未找到图谱文件。请使用 --bundle PATH 或设置 QCFB_BUNDLE。",
        "repl_hint": "交互模式。输入 '<SMILES>' (查原料)，'<SRC> -> <DST>' (查桥接路径)，或 /help",
        "repl_help": "命令: /fast [K] (按 dB 预筛前 K 个，默认 2048) | /exact (精确全扫) | /lang en|ru|zh | /top N | /help | /q",
    },
}

def detect_lang():
    loc = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "en").lower()
    if loc.startswith("ru"):
        return "ru"
    if loc.startswith("zh"):
        return "zh"
    return "en"

class Monolith:
    def __init__(self, path, tr):
        self.path = path
        self.tr = tr
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        if self.mm[:8] != MAGIC:
            raise ValueError(f"Bad QCFB magic in {path}")
        hlen = struct.unpack("<Q", self.mm[8:16])[0]
        self.meta = json.loads(self.mm[16:16 + hlen].decode("utf-8"))
        self.base = 16 + hlen + ((-(16 + hlen)) & 63)

        self.N = self.meta["n_mols"]
        self.bdim = self.meta["base_dim"]
        self.fdim = self.meta["fiber_dim"]
        self.B = self._view("B", np.float16, (self.N, self.bdim))
        self.F = self._view("F", np.float16, (self.N, self.fdim))
        self.Phi = self._view("Phi", np.float16)
        self.is_stock = self._view("is_stock", np.uint8)
        self.smi_off = self._view("smi_off", np.uint32)
        self.smi_sec = self.base + self.meta["sections"]["smi_data"]["offset"]
        self.w_sec = self.base + self.meta["sections"]["weights"]["offset"]

        self._s2i = None
        self._B32 = None
        self._F32 = None
        self._P32 = None

    def _view(self, name, dtype, shape=None):
        s = self.meta["sections"][name]
        arr = np.frombuffer(
            self.mm, dtype=dtype,
            count=s["nbytes"] // np.dtype(dtype).itemsize,
            offset=self.base + s["offset"],
        )
        return arr.reshape(shape) if shape else arr

    def get_smi(self, i):
        a = int(self.smi_off[i])
        b = int(self.smi_off[i + 1])
        return self.mm[self.smi_sec + a:self.smi_sec + b].decode("utf-8")

    def get_weight(self, key):
        wm = self.meta["weights_meta"][key]
        cnt = wm["nbytes"] // 4
        return np.frombuffer(
            self.mm, dtype=np.float32, count=cnt, offset=self.w_sec + wm["offset"]
        ).reshape(wm["shape"])

    def index_smiles(self):
        if self._s2i is None:
            self._s2i = {self.get_smi(i): i for i in range(self.N)}
        return self._s2i

    def ensure_f32(self):
        if self._B32 is None:
            self._B32 = self.B.astype(np.float32)
            self._F32 = self.F.astype(np.float32)
            self._P32 = self.Phi.astype(np.float32)

    def encode_external(self, smi):
        print(f"[INFO] '{smi[:48]}' {self.tr['ext_encode']}")
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MOL_DIR, trust_remote_code=True)
        enc = AutoModel.from_pretrained(MOL_DIR, trust_remote_code=True)
        enc.eval()
        with torch.no_grad():
            inp = tok([smi], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = enc(**inp)
            mask = inp["attention_mask"].unsqueeze(-1).float()
            x = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)

            def t(k):
                return torch.from_numpy(self.get_weight(k).copy())

            h = F.linear(x, t("base_proj.0.weight"), t("base_proj.0.bias"))
            h = F.layer_norm(h, (256,), t("base_proj.1.weight"), t("base_proj.1.bias"))
            b = F.normalize(F.linear(F.gelu(h), t("base_proj.3.weight"), t("base_proj.3.bias")), dim=-1)

            hf = F.linear(x, t("fiber_proj.0.weight"), t("fiber_proj.0.bias"))
            hf = F.layer_norm(hf, (128,), t("fiber_proj.1.weight"), t("fiber_proj.1.bias"))
            f = F.linear(F.gelu(hf), t("fiber_proj.3.weight"), t("fiber_proj.3.bias"))

            g = F.bilinear(b, f, t("ehresmann_conn.weight"), t("ehresmann_conn.bias"))
            z = torch.cat([b, f + 0.1 * g], dim=-1)
            raw = F.linear(z, t("iqe.proj.weight"), t("iqe.proj.bias"))
            phi = F.softplus(raw[..., 32:]).sum(-1)
        return b[0].numpy().astype(np.float32), f[0].numpy().astype(np.float32), float(phi[0].item()), -1

    def resolve(self, smi):
        cs = canon(smi)
        s2i = self.index_smiles()
        if cs in s2i:
            i = s2i[cs]
            return self.B[i].astype(np.float32), self.F[i].astype(np.float32), float(self.Phi[i]), i
        return self.encode_external(cs)

    def ehresmann_defect(self, b_src, f_src, b_dst, f_dst, chunk=1024):
        Wg = self.get_weight("ehresmann_conn.weight")
        bg = self.get_weight("ehresmann_conn.bias")
        n = b_src.shape[0] if b_src.ndim == 2 else b_dst.shape[0]
        if f_src.ndim == 1:
            tmp = np.einsum("oij,j->oi", Wg, f_src)
            db = b_dst - b_src
            g = db @ tmp.T + bg
            return np.linalg.norm((f_dst - f_src) - 0.1 * g, axis=-1)
        out = np.empty(n, dtype=np.float32)
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            bs = b_src[i:j] if b_src.ndim == 2 else b_src
            fs = f_src[i:j]
            bd = b_dst[i:j] if b_dst.ndim == 2 else b_dst
            fd = f_dst[i:j] if f_dst.ndim == 2 else f_dst
            db = bd - bs
            tmp = np.einsum("oij,nj->noi", Wg, fs)
            g = np.einsum("noi,ni->no", tmp, db) + bg
            out[i:j] = np.linalg.norm((fd - fs) - 0.1 * g, axis=-1)
        return out

    def load_sidecar(self):
        if not os.path.exists(SIDECAR_PATH):
            return
        extra_s, extra_b, extra_f, extra_p, extra_st = [], [], [], [], []
        with open(SIDECAR_PATH, "rt", encoding="utf-8") as sf:
            for ln in sf:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                extra_s.append(r["smiles"])
                extra_b.append(r["B"])
                extra_f.append(r["F"])
                extra_p.append(r["Phi"])
                extra_st.append(r.get("is_stock", 0))
        if extra_s:
            self._B32 = np.vstack([self._B32, np.array(extra_b, dtype=np.float32)])
            self._F32 = np.vstack([self._F32, np.array(extra_f, dtype=np.float32)])
            self._P32 = np.concatenate([self._P32, np.array(extra_p, dtype=np.float32)])
            self.is_stock = np.concatenate([self.is_stock, np.array(extra_st, dtype=np.uint8)])
            orig_get = self.get_smi
            base_n = self.N
            self.get_smi = lambda i, og=orig_get, bn=base_n, es=extra_s: og(i) if i < bn else es[i - bn]
            self.N = base_n + len(extra_s)
            self._s2i = None

    def close(self):
        self.B = self.F = self.Phi = self.is_stock = self.smi_off = None
        self._B32 = self._F32 = self._P32 = None
        self.mm.close()
        self.f.close()

def run_stock_search(m, tr, dst, sb, sg, sh, top_k, prefilter):
    t0 = time.time()
    bt, ft, pt, it = m.resolve(dst)
    cand = np.where(m.is_stock == 1)[0]
    if it >= 0:
        cand = cand[cand != it]
    dB_all = np.linalg.norm(m._B32[cand] - bt, axis=1)
    if prefilter > 0 and len(cand) > prefilter:
        sel = np.argpartition(dB_all, prefilter)[:prefilter]
        cand = cand[sel]
        dB = dB_all[sel]
        mode = f"{tr['mode_fast']}={prefilter}"
    else:
        dB = dB_all
        mode = tr["mode_exact"]
    dG = m.ehresmann_defect(m._B32[cand], m._F32[cand], bt, ft)
    hinge = np.maximum(0.0, m._P32[cand] - pt)
    score = sb * dB + sg * dG + sh * hinge
    order = np.argsort(score)[:top_k]
    print(f"\n[{tr['target']}] Φ={pt:.2f} | {canon(dst)}")
    print(f"[{tr['search_stock']}] {mode} | sb={sb} sg={sg} sh={sh} | {tr['time']}={(time.time()-t0)*1000:.1f} {tr['ms']}")
    for r, idx in enumerate(order, 1):
        j = int(cand[idx])
        pj = float(m._P32[j])
        mark = "✓" if pj <= pt else "⚠"
        print(f"  {r}. score={score[idx]:.3f} | dB={dB[idx]:.3f} dΓ={dG[idx]:.3f} | Φ={pj:.2f} ({pj-pt:+.2f}) {mark} | {m.get_smi(j)}")

def run_bridge_search(m, tr, src, dst, sb, sg, sh, top_k, stock_only, prefilter):
    t0 = time.time()
    bs, fs, ps, isrc = m.resolve(src)
    bt, ft, pt, idst = m.resolve(dst)
    mask = (m.is_stock == 1) if stock_only else np.ones(m.N, dtype=bool)
    if isrc >= 0:
        mask[isrc] = False
    if idst >= 0:
        mask[idst] = False
    cand = np.where(mask)[0]
    dB_all = np.linalg.norm(m._B32[cand] - bs, axis=1) + np.linalg.norm(bt - m._B32[cand], axis=1)
    if prefilter > 0 and len(cand) > prefilter:
        sel = np.argpartition(dB_all, prefilter)[:prefilter]
        cand = cand[sel]
        dB = dB_all[sel]
        mode = f"{tr['mode_fast']}={prefilter}"
    else:
        dB = dB_all
        mode = tr["mode_exact"]
    dG = m.ehresmann_defect(bs, fs, m._B32[cand], m._F32[cand]) + m.ehresmann_defect(m._B32[cand], m._F32[cand], bt, ft)
    hinge = np.maximum(0.0, ps - m._P32[cand]) + np.maximum(0.0, m._P32[cand] - pt)
    score = sb * dB + sg * dG + sh * hinge
    order = np.argsort(score)[:top_k]
    print(f"\n[{tr['start']}] Φ={ps:.2f} | {canon(src)}")
    print(f"[{tr['target']}] Φ={pt:.2f} | {canon(dst)}")
    print(f"[{tr['bridge']}] {mode} | sb={sb} sg={sg} sh={sh} | {tr['time']}={(time.time()-t0)*1000:.1f} {tr['ms']}")
    for r, idx in enumerate(order, 1):
        j = int(cand[idx])
        pj = float(m._P32[j])
        mark = "✓" if (ps <= pj <= pt) else "⚠"
        st = " [STOCK]" if m.is_stock[j] else ""
        print(f"  {r}. score={score[idx]:.3f} | dB={dB[idx]:.3f} dΓ={dG[idx]:.3f} h={hinge[idx]:.2f} | Φ: {ps:.2f}→{pj:.2f}→{pt:.2f} {mark}{st} | {m.get_smi(j)}")

def main():
    ap = argparse.ArgumentParser(description="QCFB CLI navigator (mmap, SQLite-free)")
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE, help="Path to .qcfb monolith")
    ap.add_argument("--lang", choices=["en", "ru", "zh"], default=detect_lang(), help="UI language (en/ru/zh)")
    ap.add_argument("--from", dest="src", help="Starting precursor SMILES")
    ap.add_argument("--to", dest="dst", help="Target SMILES")
    ap.add_argument("--sb", type=float, default=2.0, help="Base manifold weight (default: 2.0)")
    ap.add_argument("--sg", type=float, default=0.5, help="Ehresmann connection weight (default: 0.5)")
    ap.add_argument("--sh", type=float, default=0.25, help="Causal cone hinge weight (default: 0.25)")
    ap.add_argument("--top", type=int, default=5, help="Number of results (default: 5)")
    ap.add_argument("--prefilter", type=int, default=0, help="Optional 2-stage top-K prefilter by dB (0 = exact full scan)")
    ap.add_argument("--stock-only", action="store_true", help="Restrict bridge candidates to stock")
    ap.add_argument("--add", dest="add_smi", help="Append a new molecule to user sidecar index")
    ap.add_argument("--stock", action="store_true", help="Flag molecule added via --add as stock")
    ap.add_argument("--repl", action="store_true", help="Interactive shell with /fast, /exact, /lang, /top")
    ap.add_argument("--demo", action="store_true", help="Run quick demo on first non-stock target")
    args = ap.parse_args()

    tr = I18N[args.lang]
    if not os.path.exists(args.bundle):
        raise SystemExit(tr["missing_bundle"])

    m = Monolith(args.bundle, tr)
    m.ensure_f32()
    sz_mb = os.path.getsize(args.bundle) / (1024 * 1024)

    if args.add_smi:
        cs = canon(args.add_smi)
        s2i = m.index_smiles()
        if cs in s2i:
            print(f"[ADD] {tr['add_exists']} [{s2i[cs]}]: {cs}")
            m.close()
            return
        b, f, phi, _ = m.encode_external(cs)
        rec = {"smiles": cs, "is_stock": 1 if args.stock else 0, "Phi": phi, "B": b.tolist(), "F": f.tolist()}
        with open(SIDECAR_PATH, "at", encoding="utf-8") as sf:
            sf.write(json.dumps(rec, separators=(",", ":")) + "\n")
        print(f"[ADD OK] {tr['add_ok']} -> {SIDECAR_PATH} | {tr['stock_lbl']}={rec['is_stock']} | Φ={phi:.2f} | {cs}")
        m.close()
        return

    m.load_sidecar()

    if args.repl:
        lang = args.lang
        pf = args.prefilter
        top_k = args.top
        print(f"{I18N[lang]['title']} | N={m.N} | {I18N[lang]['stock_lbl']}={int(m.is_stock.sum())} | {I18N[lang]['repl_hint']}")
        print(I18N[lang]["repl_help"])
        while True:
            try:
                line = input("qcfb> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line in ("/q", "/quit", "/exit"):
                break
            if line == "/help":
                print(I18N[lang]["repl_help"])
            elif line.startswith("/fast"):
                parts = line.split()
                pf = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 2048
                print(f"[mode] {I18N[lang]['mode_fast']}={pf}")
            elif line == "/exact":
                pf = 0
                print(f"[mode] {I18N[lang]['mode_exact']}")
            elif line.startswith("/lang"):
                parts = line.split()
                if len(parts) > 1 and parts[1] in I18N:
                    lang = parts[1]
                    m.tr = I18N[lang]
                    print(f"[lang] {lang}")
            elif line.startswith("/top"):
                parts = line.split()
                if len(parts) > 1 and parts[1].isdigit():
                    top_k = int(parts[1])
                    print(f"[top] {top_k}")
            elif "->" in line:
                s, d = [p.strip() for p in line.split("->", 1)]
                run_bridge_search(m, I18N[lang], s, d, args.sb, args.sg, args.sh, top_k, args.stock_only, pf)
            else:
                run_stock_search(m, I18N[lang], line, args.sb, args.sg, args.sh, top_k, pf)
        m.close()
        return

    if not args.src and not args.dst and not args.demo:
        print(f"{tr['title']} | {os.path.basename(args.bundle)} ({sz_mb:.2f} MB) | N={m.N} | {tr['stock_lbl']}={int(m.is_stock.sum())} | RDKit={HAS_RDKIT}")
        print(f"\n{tr['examples']}")
        print(f"  chronochem --lang {args.lang} --demo")
        print(f"  chronochem --lang {args.lang} --prefilter 2048 --to 'BrCCCCCCOCCCCC#Cc1cnccn1'")
        print(f"  chronochem --lang {args.lang} --from 'OCCCCO' --to 'BrCCCCCCOCCCCC#Cc1cnccn1'")
        print(f"  chronochem --lang {args.lang} --repl")
        print(f"  chronochem --lang {args.lang} --add 'CC(=O)Oc1ccccc1C(=O)O' --stock")
        m.close()
        return

    if args.demo:
        non_stock = np.where(m.is_stock == 0)[0]
        args.dst = m.get_smi(int(non_stock[0]))

    if args.dst and not args.src:
        run_stock_search(m, tr, args.dst, args.sb, args.sg, args.sh, args.top, args.prefilter)
    else:
        run_bridge_search(m, tr, args.src, args.dst, args.sb, args.sg, args.sh, args.top, args.stock_only, args.prefilter)
    m.close()

if __name__ == "__main__":
    main()
