import csv, io, json, os, re, resource, sqlite3, zipfile

try:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False

def mem_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def canon(smi: str):
    s = re.sub(r":\d+\]", "]", smi.strip())
    if not s:
        return None, None
    if HAS_RDKIT:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None, None
        return Chem.MolToSmiles(mol, canonical=True), Chem.MolToInchiKey(mol)
    return s, None

def canon_multicomponent(smi: str):
    parts = [p for p in smi.split(".") if p.strip()]
    out = []
    for p in parts:
        cs, _ = canon(p)
        if cs:
            out.append(cs)
    return ".".join(sorted(out)) if out else None

BASE = os.path.expanduser("~/chem/cartridge")
DB_PATH = os.path.join(BASE, "chem_vault.sqlite")
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

con = sqlite3.connect(DB_PATH)
cur = con.cursor()
cur.executescript("""
PRAGMA synchronous = OFF;
PRAGMA journal_mode = MEMORY;
PRAGMA temp_store = MEMORY;

CREATE TABLE molecules (
    cell_id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_smiles TEXT UNIQUE,
    inchikey TEXT,
    name TEXT,
    source TEXT
);
CREATE TABLE stock (
    canonical_smiles TEXT PRIMARY KEY,
    inchikey TEXT,
    source TEXT
);
CREATE TABLE reactions (
    rxn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_smiles TEXT,
    dst_smiles TEXT,
    is_reversible INTEGER,
    route_id INTEGER,
    depth INTEGER,
    source TEXT
);
""")

print(f"[Vault] RDKit active: {HAS_RDKIT}", flush=True)

# --- A. PaRoutes n1: stock + многошаговые деревья ---
stock_path = os.path.join(BASE, "paroutes", "n1-stock.txt")
if os.path.exists(stock_path):
    rows_s, rows_m = [], []
    with open(stock_path, "r", encoding="utf-8") as f:
        for line in f:
            cs, ik = canon(line)
            if cs:
                rows_s.append((cs, ik, "paroutes_n1"))
                rows_m.append((cs, ik, "", "paroutes_stock"))
    cur.executemany("INSERT OR IGNORE INTO stock VALUES (?,?,?)", rows_s)
    cur.executemany("INSERT OR IGNORE INTO molecules(canonical_smiles,inchikey,name,source) VALUES (?,?,?,?)", rows_m)
    con.commit()
    print(f"[Vault] PaRoutes stock loaded: {len(rows_s)} | RAM: {mem_mb():.1f} MB", flush=True)

routes_path = os.path.join(BASE, "paroutes", "n1-routes.json")
if os.path.exists(routes_path):
    with open(routes_path, "r", encoding="utf-8") as f:
        routes = json.load(f)
    mol_batch, rxn_batch = [], []

    def walk(node, route_id, depth):
        if not isinstance(node, dict):
            return
        ntype = node.get("type", "")
        smi = node.get("smiles", "")
        if ntype == "mol" and smi:
            cs, ik = canon(smi)
            if cs:
                mol_batch.append((cs, ik, "", "paroutes_n1"))
            for ch in node.get("children", []):
                if isinstance(ch, dict) and ch.get("type") == "reaction":
                    rxn_smi = ch.get("smiles", "")
                    if ">>" in rxn_smi:
                        r_src, r_dst = rxn_smi.split(">>", 1)[0], rxn_smi.split(">>")[-1]
                        c_src = canon_multicomponent(r_src)
                        c_dst = canon_multicomponent(r_dst)
                        if c_src and c_dst:
                            rxn_batch.append((c_src, c_dst, 0, route_id, depth, "paroutes_n1"))
                    for gch in ch.get("children", []):
                        walk(gch, route_id, depth + 1)
        else:
            for ch in node.get("children", []):
                walk(ch, route_id, depth)

    for rid, root in enumerate(routes):
        walk(root, rid, 0)
        if len(rxn_batch) >= 5000:
            cur.executemany("INSERT OR IGNORE INTO molecules(canonical_smiles,inchikey,name,source) VALUES (?,?,?,?)", mol_batch)
            cur.executemany("INSERT INTO reactions(src_smiles,dst_smiles,is_reversible,route_id,depth,source) VALUES (?,?,?,?,?,?)", rxn_batch)
            mol_batch.clear()
            rxn_batch.clear()
    if mol_batch:
        cur.executemany("INSERT OR IGNORE INTO molecules(canonical_smiles,inchikey,name,source) VALUES (?,?,?,?)", mol_batch)
    if rxn_batch:
        cur.executemany("INSERT INTO reactions(src_smiles,dst_smiles,is_reversible,route_id,depth,source) VALUES (?,?,?,?,?,?)", rxn_batch)
    con.commit()
    del routes
    print(f"[Vault] PaRoutes n1 trees indexed | RAM: {mem_mb():.1f} MB", flush=True)

# --- B. COCONUT lite CSV (стриминг прямо из zip, лимит 100k уникальных структур для старта) ---
coco_zip = os.path.join(BASE, "coconut", "coconut_csv_lite-12-2026.zip")
COCO_LIMIT = 100000
if os.path.exists(coco_zip):
    added = 0
    batch = []
    with zipfile.ZipFile(coco_zip, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name, "r") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="ignore"))
            fields = reader.fieldnames or []
            smi_col = next((c for c in ("canonical_smiles", "smiles", "standard_smiles", "SMILES") if c in fields), fields[0])
            ik_col = next((c for c in ("standard_inchi_key", "inchikey", "inchi_key", "INCHIKEY") if c in fields), None)
            name_col = next((c for c in ("name", "iupac_name", "identifier") if c in fields), None)
            for row in reader:
                if added >= COCO_LIMIT:
                    break
                raw_smi = row.get(smi_col) or ""
                if not raw_smi or len(raw_smi) > 160:
                    continue
                cs = re.sub(r":\d+\]", "]", raw_smi.strip())
                ik = (row.get(ik_col) or "").strip() if ik_col else None
                nm = (row.get(name_col) or "").strip()[:120] if name_col else ""
                batch.append((cs, ik, nm, "coconut_12_2026"))
                added += 1
                if len(batch) >= 5000:
                    cur.executemany("INSERT OR IGNORE INTO molecules(canonical_smiles,inchikey,name,source) VALUES (?,?,?,?)", batch)
                    batch.clear()
            if batch:
                cur.executemany("INSERT OR IGNORE INTO molecules(canonical_smiles,inchikey,name,source) VALUES (?,?,?,?)", batch)
    con.commit()
    print(f"[Vault] COCONUT streamed: {added} rows (col={smi_col}) | RAM: {mem_mb():.1f} MB", flush=True)

cur.execute("CREATE INDEX IF NOT EXISTS idx_mol_ik ON molecules(inchikey)")
cur.execute("CREATE INDEX IF NOT EXISTS idx_rxn_route ON reactions(route_id, depth)")
cur.execute("CREATE INDEX IF NOT EXISTS idx_rxn_dst ON reactions(dst_smiles)")
con.commit()

n_mol = cur.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
n_stk = cur.execute("SELECT COUNT(*) FROM stock").fetchone()[0]
n_rxn = cur.execute("SELECT COUNT(*) FROM reactions").fetchone()[0]
n_routes = cur.execute("SELECT COUNT(DISTINCT route_id) FROM reactions").fetchone()[0]
con.close()

sz_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
print(f"=== CHEM_VAULT READY ===")
print(f"Path: {DB_PATH} ({sz_mb:.1f} MB)")
print(f"molecules={n_mol} | stock={n_stk} | reactions={n_rxn} | routes={n_routes} | Peak RAM={mem_mb():.1f} MB")
