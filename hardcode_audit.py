#!/usr/bin/env python3
"""
hardcode_audit.py — Startup honesty & blind-spot audit for chronoshelf.
Prints:
  1. Verified runtime & live artifacts (RDKit, Vulkan binaries, bundle, sqlite, rr_fg_index)
  2. Static / heuristic table sizes found via AST inspection of chronoshelf.py
  3. Data source balance inside rr_fg_index.json
  4. Explicit BLIND SPOTS that this audit CANNOT verify automatically
"""
import ast, json
from collections import Counter
from pathlib import Path

CHEM = Path.home() / "chem"
WK = CHEM / "vk_spirits"
TARGET = CHEM / "chronoshelf.py"

def run_audit(quiet_ok=False):
    print("=== HARDCODE & BLIND-SPOT AUDIT ===")

    # 1. Runtime & live artifacts
    try:
        import rdkit  # noqa: F401
        rdkit_ok = True
    except Exception:
        rdkit_ok = False
    print(f"  [ENV] RDKit={'OK' if rdkit_ok else 'MISSING (run via /root/llamacpp/.venv/bin/python3!)'}")

    req_files = [
        CHEM / "bundle_v4_full.qcfb",
        CHEM / "cartridge" / "chem_vault.sqlite",
        WK / "dispatcher",
        WK / "dispatcher_v4_tiled",
        WK / "qcfb_score.spv",
        WK / "qcfb_v4_tiled.spv",
        WK / "rr_fg_index.json",
    ]
    missing = []
    for p in req_files:
        if not p.exists():
            missing.append(str(p.relative_to(CHEM)))
    print(f"  [ART] checked {len(req_files)} live artifacts | missing={missing if missing else 'NONE'}")

    # 2. AST audit of static / heuristic structures in chronoshelf.py
    static_counts = {}
    hard_if_hits = []
    if TARGET.exists():
        src = TARGET.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(TARGET))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in ("IMPLICIT_DEFAULT", "COMMON_ALIASES", "INORG_SYNS", "ROLES"):
                        if isinstance(node.value, (ast.Dict, ast.List, ast.Tuple, ast.Set)):
                            static_counts[tgt.id] = len(node.value.keys) if isinstance(node.value, ast.Dict) else len(node.value.elts)
        for lineno, ln in enumerate(src.splitlines(), 1):
            if ('"Na2CO3"' in ln or "'Na2CO3'" in ln) and "if " in ln:
                hard_if_hits.append(f"L{lineno}")
    print(f"  [STATIC TABLES] {static_counts} | rule-based Na2CO3 branches={hard_if_hits}")

    # 3. Source balance inside rr_fg_index.json
    idx_p = WK / "rr_fg_index.json"
    src_totals = Counter()
    if idx_p.exists():
        data = json.loads(idx_p.read_text(encoding="utf-8"))
        for info in data.get("buckets", {}).values():
            for sk, sv in info.get("sources", {}).items():
                src_totals[sk] += int(sv)
    print(f"  [RR INDEX SOURCES] {dict(src_totals) if src_totals else 'EMPTY'}")
    missing_srcs = [s for s in ("rhea", "metanetx", "uspto") if src_totals.get(s, 0) == 0]
    if missing_srcs:
        print(f"  [WARN] rr_fg_index lacks source(s): {missing_srcs}")

    # 4. Explicit BLIND SPOTS (never pretend green!)
    print("  [СЛЕПЫЕ ПЯТНА — аудит НЕ может проверить это автоматически]")
    print("    • Бинарники и SPIR-V (dispatcher*, *.spv): проверен факт наличия, НЕ машинный код внутри.")
    print("    • Полный SHA256 bundle_v4_full.qcfb / chem_vault.sqlite: пропускается ради скорости старта.")
    print("    • Химическая селективность и ТБ ролей (ROLES, замены щелочей, -вода): эвристика v0 до дистилляции ORD.")
    print("    • Вещества вне атласа (lidocaine, ibuprofen): GPU-мост честно пропускается, вектора QCFB нет.")
    if not rdkit_ok:
        print("    • Дельта функциональных групп отключена из-за отсутствия RDKit в текущем python!")
    print("=== END AUDIT ===\n")
    return {"rdkit": rdkit_ok, "missing": missing, "static_counts": static_counts, "rr_sources": dict(src_totals)}

if __name__ == "__main__":
    run_audit()
