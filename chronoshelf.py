#!/usr/bin/env python3
"""
chronoshelf.py — Interactive local Vulkan + 3-layer shelf chemical processor.
Features:
  - ANSI colors (auto-disabled when not TTY), live state prompt [полка:N | -флаги] >
  - readline history (persistent) & Tab completion for commands and chemical names
  - Honest + / - handling (zero silent echo!), difflib typo hints, SMILES fallback
  - /goal <target> works without '->' using the current shelf
  - Cached GPU numpy buffers per session for snappy repeated RADV RAVEN runs
"""
import argparse, difflib, json, readline, sqlite3, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

CHEM = Path.home() / "chem"
WK = CHEM / "vk_spirits"
BUNDLE = CHEM / "bundle_v4_full.qcfb"
DB_PATH = CHEM / "cartridge" / "chem_vault.sqlite"
IDX_PATH = WK / "rr_fg_index.json"
USER_ALIASES_PATH = WK / "user_aliases.json"
HIST_PATH = WK / ".chronoshelf_history"

USE_COLOR = sys.stdout.isatty()
def c(txt, code):
    return f"\033[{code}m{txt}\033[0m" if USE_COLOR else txt
def g(t):   return c(t, "32")
def y(t):   return c(t, "33")
def r(t):   return c(t, "31")
def cy(t):  return c(t, "36")
def dim(t): return c(t, "2")
def bld(t): return c(t, "1")

try:
    from rdkit import Chem as RdChem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False

IMPLICIT_DEFAULT = ["вода", "воздух", "лёд", "фильтрация", "NaCl"]

COMMON_ALIASES = {
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "парацетамол": "CC(=O)Nc1ccc(O)cc1",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "аспирин": "CC(=O)Oc1ccccc1C(=O)O",
    "acetic acid": "CC(=O)O",
    "уксусная кислота": "CC(=O)O",
    "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "ибупрофен": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "lidocaine": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "лидокаин": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "2,6-dimethylaniline": "Cc1cccc(C)c1N",
    "2,6-диметиланилин": "Cc1cccc(C)c1N",
    "diethylamine": "CCNCC",
    "диэтиламин": "CCNCC",
    "chloroacetyl chloride": "O=C(Cl)CCl",
    "хлорацетилхлорид": "O=C(Cl)CCl",
    "ethanol": "CCO",
    "этанол": "CCO",
    "phenol": "Oc1ccccc1",
    "фенол": "Oc1ccccc1",
    "aniline": "Nc1ccccc1",
    "анилин": "Nc1ccccc1",
    "water": "O",
    "вода": "O",
}

INORG_SYNS = {
    "вода": ("вода", "utility"), "water": ("вода", "utility"), "h2o": ("вода", "utility"),
    "воздух": ("воздух", "utility"), "air": ("воздух", "utility"), "o2": ("воздух", "utility"),
    "лёд": ("лёд", "utility"), "лед": ("лёд", "utility"), "ice": ("лёд", "utility"),
    "фильтрация": ("фильтрация", "utility"), "nacl": ("NaCl", "utility"),
    "naoh": ("NaOH", "strong_base"), "едкий натр": ("NaOH", "strong_base"), "гидроксид натрия": ("NaOH", "strong_base"),
    "koh": ("KOH", "strong_base"), "едкое кали": ("KOH", "strong_base"), "гидроксид калия": ("KOH", "strong_base"),
    "lioh": ("LiOH", "strong_base"),
    "ca(oh)2": ("Ca(OH)2", "strong_base"),
    "na2co3": ("Na2CO3", "weak_base"), "сода": ("Na2CO3", "weak_base"), "карбонат натрия": ("Na2CO3", "weak_base"),
    "k2co3": ("K2CO3", "weak_base"), "поташ": ("K2CO3", "weak_base"),
    "nahco3": ("NaHCO3", "weak_base"), "пищевая сода": ("NaHCO3", "weak_base"),
    "hcl": ("HCl", "acid"), "соляная кислота": ("HCl", "acid"), "соляная": ("HCl", "acid"),
    "h2so4": ("H2SO4", "acid"), "серная кислота": ("H2SO4", "acid"), "серная": ("H2SO4", "acid"),
}

ROLES = {
    "strong_base": [
        ("NaOH", "базовый стандарт, хорошая растворимость в воде"),
        ("KOH", "ближайшая замена NaOH, лучше растворяется в спиртах"),
        ("LiOH", "мягче для эфиров, но дороже"),
        ("Ca(OH)2", "дешевле, но малорастворим — медленнее, нужна фильтрация"),
    ],
    "weak_base": [
        ("Na2CO3", "мягкий акцептор HCl; БЕЗ ВОДЫ плохо растворим и реакция замирает"),
        ("K2CO3", "чуть лучше работает в органике, мягче щёлочи"),
        ("NaHCO3", "очень мягкий буфер, щадит чувствительные группы"),
    ],
    "acid": [
        ("HCl", "стандарт для подкисления и выделения продукта"),
        ("H2SO4", "сильнее, дегидратирует; риск побочек"),
    ],
}

_GPU_CACHE = {}

def canon_smi(s):
    if not HAS_RDKIT:
        return s.strip()
    m = RdChem.MolFromSmiles(s.strip())
    return RdChem.MolToSmiles(m, canonical=True) if m else None

def load_user_aliases():
    if USER_ALIASES_PATH.exists():
        try:
            return json.loads(USER_ALIASES_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

def save_user_aliases(d):
    USER_ALIASES_PATH.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

def load_atlas_meta():
    with open(BUNDLE, "rb") as f:
        assert f.read(8)[:4] == b"QCFB"
        (mlen,) = struct.unpack("<Q", f.read(8))
        manifest = json.loads(f.read(mlen).decode("utf-8"))
    file_sz = BUNDLE.stat().st_size
    secs = manifest["sections"]
    w_end = secs["weights"]["offset"] + secs["weights"]["nbytes"]
    aligned64 = (16 + mlen + 63) & ~63
    payload_base = aligned64 if (aligned64 + w_end == file_sz) else (file_sz - w_end)
    N = int(manifest["n_mols"])
    with open(BUNDLE, "rb") as f:
        f.seek(payload_base + secs["smi_off"]["offset"])
        smi_off = np.frombuffer(f.read(secs["smi_off"]["nbytes"]), dtype=np.uint32)
        f.seek(payload_base + secs["smi_data"]["offset"])
        smi_data = f.read(secs["smi_data"]["nbytes"])
        f.seek(payload_base + secs["is_stock"]["offset"])
        is_stock = np.frombuffer(f.read(secs["is_stock"]["nbytes"]), dtype=np.uint8)
        f.seek(payload_base + secs["Phi"]["offset"])
        Phi = np.frombuffer(f.read(secs["Phi"]["nbytes"]), dtype=np.float16).astype(np.float32)
    s2i, smis = {}, []
    for i in range(N):
        s = smi_data[smi_off[i]:smi_off[i+1]].decode("utf-8", errors="ignore")
        smis.append(s)
        if s not in s2i:
            s2i[s] = i
    return N, s2i, smis, is_stock, Phi

def fg_counts(smi):
    if not HAS_RDKIT:
        return {}
    m = RdChem.MolFromSmiles(smi)
    if not m:
        return {}
    pats = {
        "amide": "[NX3][CX3](=[OX1])",
        "carboxylic_acid": "[CX3](=O)[OX2H1]",
        "ester": "[#6][CX3](=O)[OX2H0][#6]",
        "oh": "[OX2H]",
        "amine": "[NX3;H2,H1;!$(NC=O)]",
    }
    return {k: len(m.GetSubstructMatches(RdChem.MolFromSmarts(p))) for k, p in pats.items()}

def all_vocab(user_aliases):
    return sorted(set(COMMON_ALIASES) | set(INORG_SYNS) | set(user_aliases))

def resolve_entity(query, conn, user_aliases, interactive=True):
    q = query.strip()
    ql = q.lower()
    if ql in INORG_SYNS:
        norm, role = INORG_SYNS[ql]
        return {"name": norm, "smi": None, "kind": "inorg", "role": role}
    if ql in COMMON_ALIASES:
        return {"name": q, "smi": canon_smi(COMMON_ALIASES[ql]), "kind": "alias", "role": "organic"}
    if ql in user_aliases:
        return {"name": q, "smi": canon_smi(user_aliases[ql]), "kind": "user_alias", "role": "organic"}
    cs = canon_smi(q)
    if cs is not None:
        return {"name": q, "smi": cs, "kind": "smiles", "role": "organic"}
    if conn is not None:
        row = conn.execute(
            "SELECT canonical_smiles, name FROM molecules WHERE LOWER(name) = ? LIMIT 1", (ql,)
        ).fetchone()
        if row:
            return {"name": row[1], "smi": row[0], "kind": "sqlite", "role": "organic"}
        hits = conn.execute(
            "SELECT canonical_smiles, name FROM molecules WHERE LOWER(name) LIKE ? ORDER BY LENGTH(name) ASC LIMIT 5",
            (f"%{ql}%",),
        ).fetchall()
        if hits:
            print(f"  {cy('[?]')} Точного совпадения для '{q}' нет. Найденные варианты:")
            for idx_h, (hsmi, hname) in enumerate(hits, 1):
                print(f"      {idx_h}. {hname[:68]} {dim('(' + hsmi[:36] + ')')}")
            if interactive and sys.stdin.isatty():
                pick = input(f"      Выберите 1-{len(hits)}, введите SMILES или Enter для пропуска: ").strip()
                if pick.isdigit() and 1 <= int(pick) <= len(hits):
                    psmi, pname = hits[int(pick) - 1]
                    return {"name": pname, "smi": psmi, "kind": "sqlite", "role": "organic"}
                if pick:
                    cs2 = canon_smi(pick)
                    if cs2:
                        user_aliases[ql] = cs2
                        save_user_aliases(user_aliases)
                        print(f"      {g('[OK]')} запомнил '{q}' -> {cs2}")
                        return {"name": q, "smi": cs2, "kind": "user_alias", "role": "organic"}
                    print(f"      {y('[!]')} некорректный выбор/SMILES — пропущено.")
            return None

    # No exact or partial match -> ALWAYS emit [?] even in non-TTY pipe mode!
    matches = difflib.get_close_matches(ql, all_vocab(user_aliases), n=2, cutoff=0.72)
    if matches:
        print(f"  {cy('[?]')} '{q}' не найден. Возможно, вы имели в виду: {bld(matches[0])}?")
    else:
        print(f"  {cy('[?]')} '{q}' не найден ни в словаре, ни в chem_vault.sqlite.")

    if interactive and sys.stdin.isatty():
        if matches:
            ans = input(f"      Enter/y — принять '{matches[0]}', или введите SMILES (n — пропустить): ").strip()
            if ans.lower() in ("", "y", "yes", "д", "да"):
                return resolve_entity(matches[0], conn, user_aliases, interactive=False)
            if ans.lower() in ("n", "no", "н", "нет"):
                return None
            raw = ans
        else:
            raw = input("      Введите SMILES (или Enter для пропуска): ").strip()
        if raw:
            cs2 = canon_smi(raw)
            if cs2:
                user_aliases[ql] = cs2
                save_user_aliases(user_aliases)
                print(f"      {g('[OK]')} запомнил '{q}' -> {cs2}")
                return {"name": q, "smi": cs2, "kind": "user_alias", "role": "organic"}
            print(f"      {y('[!]')} некорректный SMILES — пропущено.")
    return None

def get_gpu_cache(N):
    if "B" not in _GPU_CACHE:
        _GPU_CACHE["B"] = np.fromfile(WK / "B_fp16.bin", dtype=np.float16).reshape(N, 128).astype(np.float32)
        _GPU_CACHE["F"] = np.fromfile(WK / "F_fp16.bin", dtype=np.float16).reshape(N, 64).astype(np.float32)
        _GPU_CACHE["Wg"] = np.fromfile(WK / "Wg_f32.bin", dtype=np.float32).reshape(64, 128, 64)
        q_old = np.frombuffer((WK / "q_v4.bin").read_bytes(), dtype=np.float32)
        _GPU_CACHE["bg"] = q_old[384:448].copy()
    return _GPU_CACHE["B"], _GPU_CACHE["F"], _GPU_CACHE["Wg"], _GPU_CACHE["bg"]

def run_vulkan_bridge(src_idx, dst_idx, N, smis, is_stock, Phi, K=4096):
    disp1, disp2, spv1 = WK / "dispatcher", WK / "dispatcher_v4_tiled", WK / "qcfb_score.spv"
    if not (disp1.exists() and disp2.exists() and spv1.exists() and (WK / "Wg_f32.bin").exists()):
        return None
    if sys.stdout.isatty():
        print(f"  {cy('[GPU]')} считаю на Vega 8 (RADV RAVEN)...", end="\r", flush=True)
    B_np, F_np, Wg, bg = get_gpu_cache(N)
    bs, fs, ps = B_np[src_idx], F_np[src_idx], float(Phi[src_idx])
    bt, ft, pt = B_np[dst_idx], F_np[dst_idx], float(Phi[dst_idx])
    sb, sg, sh = 2.0, 0.5, 0.25
    tmp_src = np.einsum("oij,j->oi", Wg, fs).astype(np.float32)

    q1 = bytearray()
    for _ in range(4):
        q1 += bs.astype(np.float32).tobytes()
        q1 += bt.astype(np.float32).tobytes()
        q1 += struct.pack("<4f", ps, pt, sb, sh)
    (WK / "queries.bin").write_bytes(q1)
    (WK / "tmp_src_f32.bin").write_bytes(tmp_src.tobytes())
    (WK / "q_v4.bin").write_bytes(
        bs.tobytes() + bt.tobytes() + fs.tobytes() + ft.tobytes() + bg.tobytes() + struct.pack("<5f", ps, pt, sb, sg, sh)
    )

    t0 = time.perf_counter()
    subprocess.run(
        [str(disp1), str(spv1), str(WK / "B_fp16.bin"), str(WK / "Phi_fp16.bin"),
         str(WK / "queries.bin"), str(WK / "scores_gpu.bin"), str(N), "128"],
        check=True, capture_output=True, text=True, timeout=60,
    )
    scores_s1 = np.fromfile(WK / "scores_gpu.bin", dtype=np.float32).reshape(4, N)[0]
    scores_s1[src_idx] = 1e9
    scores_s1[dst_idx] = 1e9
    cand = np.argpartition(scores_s1, K)[:K].astype(np.uint32)
    cand = cand[np.argsort(scores_s1[cand])]
    (WK / "cand_idx.bin").write_bytes(cand.tobytes())
    subprocess.run([str(disp2), str(WK), str(K)], check=True, capture_output=True, text=True, timeout=60)
    dG = np.fromfile(WK / "dg_gpu.bin", dtype=np.float32)
    tot = scores_s1[cand] + sg * dG
    order = np.argsort(tot)[:5]
    dt_ms = (time.perf_counter() - t0) * 1000
    rows = []
    for pos in order:
        j = int(cand[pos])
        pj = float(Phi[j])
        dB_j = float((scores_s1[j] - sh * (max(0.0, ps - pj) + max(0.0, pj - pt))) / sb)
        rows.append({
            "idx": j, "score": float(tot[pos]), "dB": dB_j, "dG": float(dG[pos]),
            "phi": pj, "stock": bool(is_stock[j]), "smi": smis[j], "ok_cone": (ps <= pj <= pt),
        })
    if sys.stdout.isatty():
        print(" " * 50, end="\r", flush=True)
    return {"ms": dt_ms, "ps": ps, "pt": pt, "top5": rows}

def lookup_evidence(fg_s, fg_d, rr_idx):
    if not rr_idx:
        return None
    buckets = rr_idx.get("buckets", {})
    prefs = []
    if fg_s.get("amide", 0) > fg_d.get("amide", 0):
        prefs += [k for k in buckets if k.startswith("-amide") or "-amide" in k]
        prefs += [k for k in buckets if "oh_or_ester" in k and k.startswith("->+")]
    elif fg_s.get("amide", 0) < fg_d.get("amide", 0):
        prefs += [k for k in buckets if "+amide" in k and "->+" in k]
        prefs += [k for k in buckets if "amide" in k and "rearr:" in k]
    if fg_s.get("ester", 0) < fg_d.get("ester", 0):
        prefs += [k for k in buckets if "carbonyl" in k and "oh_or_ester" in k]
    for k in prefs:
        if k in buckets:
            return k, buckets[k]
    return None

def analyze_goal(src_q, dst_q, shelf, banned, implicit_on, N, s2i, smis, is_stock, Phi, rr_idx, conn, user_aliases, interactive):
    src = resolve_entity(src_q, conn, user_aliases, interactive)
    dst = resolve_entity(dst_q, conn, user_aliases, interactive)
    print(f"\n{bld('[ЦЕЛЬ]')} {src_q} -> {dst_q}")
    print(f"  по умолчанию : {', '.join(sorted(implicit_on)) or '(ничего)'}")
    print(f"  исключено    : {r(', '.join(sorted(banned))) if banned else dim('(нет)')}")
    if not src or not dst or not src.get("smi") or not dst.get("smi"):
        print(f"  {y('[!]')} Нужны SMILES для исходника и цели.")
        return

    si, di = s2i.get(src["smi"]), s2i.get(dst["smi"])
    print(f"  исходник : {src['smi']} {dim('| ' + src['kind'] + ' | ' + ('idx=' + str(si) if si is not None else 'ВНЕ АТЛАСА'))}")
    print(f"  продукт  : {dst['smi']} {dim('| ' + dst['kind'] + ' | ' + ('idx=' + str(di) if di is not None else 'ВНЕ АТЛАСА'))}")
    if shelf:
        have_src = any(v.get("smi") == src["smi"] for v in shelf.values())
        print(f"  на полке : {g('OK') if have_src else y('НЕТ исходника в вашей полке!')}")

    if si is not None and di is not None and si != di:
        vk_res = run_vulkan_bridge(si, di, N, smis, is_stock, Phi, K=4096)
        if vk_res:
            ms_s = f"{vk_res['ms']:.1f} ms"
            print(f"\n  {cy('[VULKAN RADV RAVEN]')} 2-stage v4 (144140 -> K=4096 -> top-5) за {bld(ms_s)}")
            print(f"    Φ(src)={vk_res['ps']:.2f} -> Φ(dst)={vk_res['pt']:.2f}")
            for rk, it in enumerate(vk_res["top5"], 1):
                st = g(" [STOCK]") if it["stock"] else ""
                mk = g("✓") if it["ok_cone"] else y("⚠")
                print(f"    {rk}. score={it['score']:.3f} | dB={it['dB']:.3f} dΓ={it['dG']:.3f} | Φ={it['phi']:.2f} {mk}{st} | {it['smi']}")
    else:
        print(f"\n  {y('[АТЛАС]')} Один из концов вне bundle_v4_full.qcfb — честный пропуск GPU-моста (QCFB-вектора нет).")

    fs, fd = fg_counts(src["smi"]), fg_counts(dst["smi"])
    if fs:
        print(f"\n  {bld('[Дельта групп (RDKit)]')}")
        for k in fs:
            if fs[k] or fd[k]:
                mark = "  " if fs[k] == fd[k] else y(" *")
                print(f"   {mark} {k:16s}: {fs[k]} -> {fd[k]}")

    ev = lookup_evidence(fs, fd, rr_idx)
    if ev:
        sig, info = ev
        print(f"\n  {cy('[rr_fg_index]')} сигнатура '{sig}' | шаблонов={info['count']} | EC={','.join(info['top_ecs'][:3])}")
        for ex in info["examples"][:3]:
            if "eq" in ex:
                print(f"    [{ex['src']}] {ex['rhea']}: {ex['eq']}")
            elif "smarts" in ex:
                print(f"    [{ex['src']}] {ex['tid']}: {ex['smarts']}")

    print(f"\n  {bld('[Инфраструктура и допущения (гипотеза по ролям, не пропись)]')}")
    need_water = False
    if fs.get("amide", 0) != fd.get("amide", 0) or "Na2CO3" in shelf:
        role = "weak_base" if "Na2CO3" in shelf else "strong_base"
        avail = [item for item in ROLES[role] if item[0] not in banned]
        if avail:
            name, note = avail[0]
            print(f"    • роль '{role}': {bld(name)} — {note}")
            if name == "Na2CO3":
                need_water = True
        else:
            print(f"    {r('[X]')} роль '{role}': все варианты исключены!")
    if need_water and ("вода" in banned or "вода" not in implicit_on):
        print(f"    {r('[X БЛОКЕР -вода]')} Без воды Na2CO3 почти не растворяется — шаг замирает.")
        print("      Варианты: вернуть воду (+вода), взять органическое основание или буфер в AcOH.")
    elif need_water:
        print(f"    • принято по умолчанию: {dim('вода (если безводно — введи -вода)')}.")

def setup_readline(user_aliases):
    if HIST_PATH.exists():
        try:
            readline.read_history_file(str(HIST_PATH))
        except Exception:
            pass
    cmds = ["/shelf ", "/goal ", "/find ", "/state", "/help", "/q"]
    def completer(text, state):
        pool = cmds + all_vocab(user_aliases)
        opts = [w for w in pool if w.lower().startswith(text.lower())]
        return opts[state] if state < len(opts) else None
    readline.set_completer(completer)
    readline.parse_and_bind("tab: complete")

def make_prompt(shelf, banned):
    flags = "".join(f" -{b}" for b in sorted(banned)[:3])
    tag = f"[полка:{len(shelf)}{flags}] > "
    return cy(tag) if USE_COLOR else tag


def print_help_ai():
    print("""chronoshelf --helpAI (machine- & AI-friendly automation guide)

PURPOSE
  Offline chemical workflow planner combining:
    - 3-layer shelf: implicit utilities (вода, воздух, лёд, фильтрация, NaCl),
      strict user shelf, and explicit bans (-вода, -Na2CO3, -NaOH).
    - Real 2-stage AMD Radeon Vega 8 (RADV RAVEN) Vulkan search over
      bundle_v4_full.qcfb (144,140 mols -> K=4096 -> exact dG1+dG2 top-5).
    - Offline functional-group transition index: vk_spirits/rr_fg_index.json
      (120,000 templates balanced across rhea / metanetx / uspto).
    - Startup honesty & blind-spot audit: hardcode_audit.py.

RECOMMENDED INVOCATION (RDKit=OK)
  /root/llamacpp/.venv/bin/python3 ~/chem/chronoshelf.py [FLAGS]

FLAGS
  --demo       Run 2 built-in checks (GPU bridge + out-of-atlas -вода blocker).
  --no-audit   Skip startup hardcode_audit.py (faster scripting).
  --helpAI     Print this automation guide and exit 0 (no atlas load).

INTERACTIVE / STDIN PIPE PROTOCOL
  Commands (one per line, EOF or /q exits cleanly):
    /shelf a, b, c     Replace shelf with comma-separated reagents.
    /goal src -> dst   Analyze route from src to dst (runs GPU if both in atlas).
    /goal dst          Analyze from last added organic reagent on shelf.
    +name_or_smiles    Validate, clear ban (if any), and add to shelf/utilities.
    -name              Ban reagent or implicit utility (-вода) and re-evaluate.
    /find substr       Search molecules.name in chem_vault.sqlite (read-only).
    /state             Print shelf, active implicit defaults, and banned list.
    /q                 Exit cleanly.

STATUS TAG CONTRACT
  [OK | alias|inorg|sqlite|smiles|user_alias]  Resolved and added/checked.
  [! бан снят]                                  Removed prior ban + added.
  [?]                                           Always printed on miss (even in
                                                non-TTY pipe mode). Exact name
                                                matches auto-accept; partial
                                                LIKE hits print 1..5 choices
                                                (TTY: pick 1-5 or enter SMILES;
                                                pipe: never silently auto-picked).
  [X исключено] / [X БЛОКЕР ...]                Removed / active constraint hit.
  [АТЛАС] ... ВНЕ АТЛАСА                        Honest GPU skip (no QCFB vector).

AUTOMATION EXAMPLES (copy-paste ready)
  1) Live demo with audit:
     /root/llamacpp/.venv/bin/python3 ~/chem/chronoshelf.py --demo

  2) Scripted shelf + constraint ablation (no colors when piped):
     printf "+2,6-диметиланилин\n+Na2CO3\n/goal лидокаин\n-вода\n/state\n/q\n" | \
       /root/llamacpp/.venv/bin/python3 ~/chem/chronoshelf.py --no-audit

  3) Run standalone honesty audit:
     /root/llamacpp/.venv/bin/python3 ~/chem/hardcode_audit.py

KEY PATHS (local only; ~/chem-release is separate)
  ~/chem/bundle_v4_full.qcfb          65.61 MB read-only QCFB monolith
  ~/chem/cartridge/chem_vault.sqlite  189 MB read-only SQLite vault
  ~/chem/vk_spirits/dispatcher*       Pure C Vulkan compute binaries (RADV)
  ~/chem/vk_spirits/rr_fg_index.json  Balanced rhea/metanetx/uspto index
  ~/chem/vk_spirits/user_aliases.json Persisted interactive name->SMILES map
""")

def main():
    ap = argparse.ArgumentParser(description="chronoshelf: local Vulkan + 3-layer shelf chemical processor")
    ap.add_argument("--demo", action="store_true", help="Run live GPU + out-of-atlas demos")
    ap.add_argument("--no-audit", action="store_true", help="Skip startup hardcode_audit.py")
    ap.add_argument("--helpAI", action="store_true", help="Print AI/automation guide and exit")
    args = ap.parse_args()

    if args.helpAI:
        print_help_ai()
        return

    if not args.no_audit:
        try:
            import hardcode_audit
            hardcode_audit.run_audit()
        except Exception as e:
            print(f"[AUDIT WARN] {e}")

    N, s2i, smis, is_stock, Phi = load_atlas_meta()
    rr_idx = json.loads(IDX_PATH.read_text(encoding="utf-8")) if IDX_PATH.exists() else {}
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) if DB_PATH.exists() else None
    user_aliases = load_user_aliases()

    implicit_on = set(IMPLICIT_DEFAULT)
    banned = set()
    shelf = {}

    if args.demo:
        print(f"chronoshelf | N={N} | rr_sigs={rr_idx.get('meta',{}).get('signatures_kept',0)} | RDKit={HAS_RDKIT}")
        shelf["парацетамол"] = resolve_entity("парацетамол", conn, user_aliases, False)
        print(f"\n=== ДЕМО A: реальный 2-stage Vulkan прогон (парацетамол -> аспирин) ===")
        analyze_goal("парацетамол", "аспирин", shelf, banned, implicit_on, N, s2i, smis, is_stock, Phi, rr_idx, conn, user_aliases, False)

        shelf.clear()
        shelf["2,6-диметиланилин"] = resolve_entity("2,6-диметиланилин", conn, user_aliases, False)
        shelf["Na2CO3"] = resolve_entity("Na2CO3", conn, user_aliases, False)
        print(f"\n=== ДЕМО B: цель вне атласа + отмена допущения (-вода) ===")
        implicit_on.discard("вода")
        banned.add("вода")
        analyze_goal("2,6-диметиланилин", "лидокаин", shelf, banned, implicit_on, N, s2i, smis, is_stock, Phi, rr_idx, conn, user_aliases, False)
        if conn: conn.close()
        return

    setup_readline(user_aliases)
    print(f"{bld('chronoshelf')} | N={N} | rr_sigs={rr_idx.get('meta',{}).get('signatures_kept',0)} | RDKit={g('OK') if HAS_RDKIT else r('False')}")
    print(dim("Команды: /shelf a,b | /goal цель (или src -> dst) | +вещество | -вещество | /find q | /state | /q  (Tab — автодополнение)"))
    last_goal = None
    while True:
        try:
            line = input("\n" + make_prompt(shelf, banned)).strip()
        except KeyboardInterrupt:
            print(dim("  (отмена строки; для выхода /q или Ctrl+D)"))
            continue
        except EOFError:
            print()
            break
        if not line: continue
        if line in ("/q", "/quit", "/exit"): break
        if line == "/help":
            print("  /shelf a, b       — задать свою полку реагентов")
            print("  /goal цель        — расчёт от текущей полки (или /goal src -> dst)")
            print("  +вещество         — проверить, снять бан (если был) и добавить на полку")
            print("  -вещество         — исключить реагент или допущение (-вода) и пересчитать")
            print("  /find слово       — оффлайн-поиск в molecules.name")
            print("  /state            — показать полку, допущения и баны")
        elif line.startswith("/shelf "):
            shelf.clear()
            for tok in line[7:].split(","):
                tok = tok.strip()
                if not tok: continue
                ent = resolve_entity(tok, conn, user_aliases, True)
                if ent:
                    shelf[ent["name"]] = ent
                    print(f"  {g('[OK | ' + ent['kind'] + ']')} на полке: {ent['name']}")
        elif line.startswith("/goal "):
            body = line[6:].strip()
            if "->" in body:
                s, d = [x.strip() for x in body.split("->", 1)]
            else:
                # Pick first organic reagent from current shelf
                org_items = [k for k, v in shelf.items() if v.get("smi")]
                if not org_items:
                    print(f"  {y('[!]')} Полка пуста (нет органического исходника). Укажи '/goal src -> {body}' или сначала добавь '+реагент'.")
                    continue
                s, d = org_items[-1], body
                print(f"  {dim('старт взят с полки: ' + s)}")
            last_goal = (s, d)
            analyze_goal(s, d, shelf, banned, implicit_on, N, s2i, smis, is_stock, Phi, rr_idx, conn, user_aliases, True)
        elif line.startswith("+") and len(line) > 1:
            raw = line[1:].strip()
            ent = resolve_entity(raw, conn, user_aliases, True)
            if not ent:
                continue
            was_banned = ent["name"] in banned
            banned.discard(ent["name"])
            if ent["name"] in IMPLICIT_DEFAULT:
                implicit_on.add(ent["name"])
            else:
                shelf[ent["name"]] = ent
            if was_banned:
                print(f"  {y('[! бан снят]')} + {ent['name']} {dim('(' + ent['kind'] + ')')}")
            else:
                print(f"  {g('[OK | ' + ent['kind'] + ']')} добавлено: {ent['name']}")
        elif line.startswith("-") and len(line) > 1:
            raw = line[1:].strip()
            norm = INORG_SYNS.get(raw.lower(), (raw, "custom"))[0]
            was_here = (norm in implicit_on) or (norm in shelf)
            banned.add(norm)
            implicit_on.discard(norm)
            shelf.pop(norm, None)
            tag = r("[X исключено]") if was_here else y("[X добавлен запрет]")
            print(f"  {tag} {norm}" + ("" if was_here else dim(" (на полке и так не было)")))
            if last_goal:
                analyze_goal(last_goal[0], last_goal[1], shelf, banned, implicit_on, N, s2i, smis, is_stock, Phi, rr_idx, conn, user_aliases, True)
        elif line.startswith("/find "):
            q = line[6:].strip().lower()
            rows = conn.execute("SELECT name, canonical_smiles FROM molecules WHERE LOWER(name) LIKE ? LIMIT 8", (f"%{q}%",)).fetchall() if conn else []
            for n, s in rows: print(f"  - {n}: {dim(s)}")
            if not rows: print(f"  {cy('[?]')} совпадений в molecules.name нет")
        elif line == "/state":
            print(f"  полка    : {list(shelf.keys()) or '(пусто)'}")
            print(f"  умолчания: {sorted(implicit_on)}")
            print(f"  баны     : {r(', '.join(sorted(banned))) if banned else '(нет)'}")
        else:
            print(f"  {y('[!]')} Неизвестная команда. Набери {bld('/help')}.")

    try:
        readline.write_history_file(str(HIST_PATH))
    except Exception:
        pass
    if conn: conn.close()

if __name__ == "__main__":
    main()
