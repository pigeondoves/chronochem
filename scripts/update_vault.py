import csv, gzip, json, os, re, resource, sqlite3, sys, time

HOME = os.path.expanduser("~")
DB_PATH = os.path.join(HOME, "chem/cartridge/chem_vault.sqlite")
RHEA_DIR = os.path.join(HOME, "chem/cartridge/rhea")
PAROUTES_JSON = os.path.join(HOME, "chem/cartridge/paroutes/n1-routes.json")

t0 = time.time()
csv.field_size_limit(min(sys.maxsize, 1 << 24))

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def extract_num_id(uri):
    m = re.search(r"(\d+)\s*$", uri or "")
    return int(m.group(1)) if m else None

COFACTOR_RE = re.compile(
    r"\b(ATP|ADP|AMP|GTP|GDP|NADPH|NADP\(\+\)|NADH|NAD\(\+\)|FADH2|FAD|diphosphate|PPi|CO2|O2|H2O2)\b",
    re.I,
)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
cur.execute("PRAGMA journal_mode=WAL")
cur.execute("PRAGMA synchronous=OFF")
cur.execute("PRAGMA temp_store=MEMORY")

# 1. rhea_meta из rhea_sparql_ok.tsv
cur.executescript("""
DROP TABLE IF EXISTS rhea_meta;
CREATE TABLE rhea_meta (
    rhea_id INTEGER PRIMARY KEY,
    equation TEXT,
    balanced INTEGER,
    has_bidir INTEGER,
    bidir_id INTEGER,
    dir_count INTEGER,
    has_cofactor INTEGER
);

DROP TABLE IF EXISTS rr_templates;
CREATE TABLE rr_templates (
    template_id TEXT PRIMARY KEY,
    source TEXT,
    score REAL,
    template_smarts TEXT,
    reactions_count INTEGER,
    ecs TEXT,
    radius_min INTEGER,
    radius_max INTEGER,
    rhea_ids TEXT
);
CREATE INDEX IF NOT EXISTS idx_rr_source ON rr_templates(source);

DROP TABLE IF EXISTS paroutes_edges;
CREATE TABLE paroutes_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id INTEGER,
    depth INTEGER,
    parent_smiles TEXT,
    child_smiles TEXT
);
CREATE INDEX IF NOT EXISTS idx_pe_route ON paroutes_edges(route_id);
""")

sparql_path = os.path.join(RHEA_DIR, "rhea_sparql_ok.tsv")
rhea_agg = {}
if os.path.exists(sparql_path):
    with open(sparql_path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rid = extract_num_id(row.get("?rhea", ""))
            if rid is None:
                continue
            eq = (row.get("?eq") or "").strip().strip('"')
            bal = 1 if "true" in (row.get("?balanced") or "").lower() else 0
            bid = extract_num_id(row.get("?bidir", ""))
            did = extract_num_id(row.get("?dir", ""))
            if rid not in rhea_agg:
                rhea_agg[rid] = [eq, bal, bid, set(), 1 if COFACTOR_RE.search(eq) else 0]
            if did is not None:
                rhea_agg[rid][3].add(did)
    cur.executemany(
        "INSERT OR REPLACE INTO rhea_meta VALUES (?,?,?,?,?,?,?)",
        [
            (rid, v[0], v[1], 1 if v[2] is not None else 0, v[2], len(v[3]), v[4])
            for rid, v in rhea_agg.items()
        ],
    )
    conn.commit()
    print(f"[rhea_meta] loaded={len(rhea_agg)} | RAM={peak_mb():.1f} MB")
del rhea_agg

# 2. RetroRules v3.1.0 (потоково, батчами)
def load_rr(filename, source, limit=None):
    path = os.path.join(RHEA_DIR, filename)
    if not os.path.exists(path):
        print(f"[rr:{source}] missing {path}")
        return 0
    batch, n = [], 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tid = (row.get("TEMPLATE_ID") or "").strip()
            tpl = (row.get("TEMPLATE") or "").strip()
            valid = (row.get("VALID") or "1").strip()
            if not tid or not tpl or valid in ("0", "false", "False"):
                continue
            try:
                sc = float(row.get("SCORE") or 0.0)
            except ValueError:
                sc = 0.0
            try:
                rc = int(row.get("REACTIONS_COUNT") or 0)
            except ValueError:
                rc = 0
            try:
                rmin = int(row.get("RADIUS_MIN") or 0)
            except ValueError:
                rmin = 0
            try:
                rmax = int(row.get("RADIUS_MAX") or 0)
            except ValueError:
                rmax = 0
            rxns = row.get("REACTIONS") or ""
            rhea_ids = ",".join(re.findall(r"RHEA:\d+", rxns))[:256]
            ecs = (row.get("ECS") or "")[:128]
            batch.append((tid, source, sc, tpl, rc, ecs, rmin, rmax, rhea_ids))
            n += 1
            if len(batch) >= 5000:
                cur.executemany("INSERT OR IGNORE INTO rr_templates VALUES (?,?,?,?,?,?,?,?,?)", batch)
                batch.clear()
            if limit and n >= limit:
                break
    if batch:
        cur.executemany("INSERT OR IGNORE INTO rr_templates VALUES (?,?,?,?,?,?,?,?,?)", batch)
    conn.commit()
    print(f"[rr:{source}] streamed={n} | RAM={peak_mb():.1f} MB")
    return n

load_rr("rr_v310_rhea.tsv.gz", "rhea", limit=None)
load_rr("rr_v310_metanetx.tsv.gz", "metanetx", limit=100000)
load_rr("rr_v310_uspto.tsv.gz", "uspto", limit=100000)

# 3. PaRoutes n1 trees -> paroutes_edges
if os.path.exists(PAROUTES_JSON):
    with open(PAROUTES_JSON, "r", encoding="utf-8") as f:
        routes = json.load(f)
    if isinstance(routes, dict):
        print(f"[paroutes] top keys={list(routes.keys())[:8]}")
        routes = list(routes.values())[0] if routes else []
    edge_batch, n_edges = [], 0
    def walk(node, rid, depth):
        global n_edges
        if not isinstance(node, dict):
            return
        psmi = node.get("smiles")
        for ch in node.get("children", []) or []:
            if not isinstance(ch, dict):
                continue
            csmi = ch.get("smiles")
            if psmi and csmi and ch.get("type", "mol") != "reaction":
                edge_batch.append((rid, depth, psmi, csmi))
                n_edges += 1
                walk(ch, rid, depth + 1)
            else:
                # reaction node: спускаемся к его детям-молекулам
                for sub in ch.get("children", []) or []:
                    if isinstance(sub, dict) and psmi and sub.get("smiles"):
                        edge_batch.append((rid, depth, psmi, sub["smiles"]))
                        n_edges += 1
                        walk(sub, rid, depth + 1)
            if len(edge_batch) >= 5000:
                cur.executemany(
                    "INSERT INTO paroutes_edges(route_id,depth,parent_smiles,child_smiles) VALUES (?,?,?,?)",
                    edge_batch,
                )
                edge_batch.clear()
    for rid, root in enumerate(routes):
        walk(root, rid, 0)
    if edge_batch:
        cur.executemany(
            "INSERT INTO paroutes_edges(route_id,depth,parent_smiles,child_smiles) VALUES (?,?,?,?)",
            edge_batch,
        )
    conn.commit()
    print(f"[paroutes] routes={len(routes)} | edges={n_edges} | RAM={peak_mb():.1f} MB")

# Итоговая сводка по всем таблицам
print("\n=== CHEM_VAULT SUMMARY ===")
cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
for (tbl,) in cur.fetchall():
    cnt = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    print(f"  {tbl}: {cnt}")
cur.execute("SELECT balanced, has_bidir, has_cofactor, COUNT(*) FROM rhea_meta GROUP BY 1,2,3")
print("  rhea_meta breakdown (balanced, has_bidir, has_cofactor, count):", cur.fetchall())
conn.close()
sz_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
print(f"DB size: {sz_mb:.1f} MB | Elapsed: {time.time()-t0:.1f}s | Peak RAM: {peak_mb():.1f} MB")
