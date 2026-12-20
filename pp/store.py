import json, pathlib, sqlite3, time

SCHEMA = """CREATE TABLE IF NOT EXISTS runs (
 id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, task TEXT, split TEXT,
 model TEXT, structure TEXT, n_shots INTEGER, use_schema INTEGER,
 n INTEGER, accuracy REAL, ci_lo REAL, ci_hi REAL, valid_json REAL,
 latency_median_s REAL, tokens_per_s REAL, output_tokens REAL,
 mem_mb REAL, vram_mb REAL, config TEXT, tag TEXT)"""

TRIALS = """CREATE TABLE IF NOT EXISTS trials (
 id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, experiment TEXT, sampler TEXT, seed INTEGER,
 number INTEGER, config TEXT, accuracy REAL, latency_median_s REAL, mem_mb REAL)"""

CAND_SCHEMA = """CREATE TABLE IF NOT EXISTS candidates (
 id INTEGER PRIMARY KEY AUTOINCREMENT, search_id INTEGER, method TEXT, gen INTEGER, ts REAL,
 key TEXT, config TEXT, n INTEGER, accuracy REAL, latency_s REAL, mem_mb REAL, pruned INTEGER, task TEXT)"""

class ResultsStore:
    def __init__(self, path=None):
        if path is None:
            # Anchor the default DB to the repo root, not the process cwd.
            path = str(pathlib.Path(__file__).resolve().parent.parent / "results" / "results.sqlite")
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: registry/store objects are used across
        # request/worker threads; ModelRegistry serializes updates with its lock.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)
        self.db.execute(CAND_SCHEMA)
        try:                                  # upgrade databases created by M2
            self.db.execute("ALTER TABLE runs ADD COLUMN tag TEXT")
        except sqlite3.OperationalError:
            pass
        try:                                  # upgrade databases created before multi-task support
            self.db.execute("ALTER TABLE candidates ADD COLUMN task TEXT")
        except sqlite3.OperationalError:
            pass
        self.db.commit()

    def insert(self, task, split, res, mem=None, tag=None):
        p = res["pipeline"]
        self.db.execute(
            "INSERT INTO runs (ts,task,split,model,structure,n_shots,use_schema,n,accuracy,ci_lo,ci_hi,"
            "valid_json,latency_median_s,tokens_per_s,output_tokens,mem_mb,vram_mb,config,tag) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), task, split, p["model"], p["structure"], p["n_shots"], int(p["use_schema"]),
             res["n"], res["accuracy"], res["ci95"][0], res["ci95"][1], res["valid_json_rate"],
             res["latency_median_s"], res["tokens_per_s_mean"], res["output_tokens_mean"],
             (mem or {}).get("size_mb"), (mem or {}).get("vram_mb"), json.dumps(p), tag))
        self.db.commit()

    def fetch(self, task=None, split=None, tag=None, dedupe=True):
        q, a = "SELECT * FROM runs WHERE 1=1", []
        if task: q += " AND task=?"; a.append(task)
        if split: q += " AND split=?"; a.append(split)
        if tag: q += " AND tag=?"; a.append(tag)
        rows = [dict(r) for r in self.db.execute(q + " ORDER BY ts DESC", a)]
        if dedupe:                            # keep only the latest run of an identical config
            seen, out = set(), []
            for r in rows:
                k = (r["config"], r["n"], r["split"], r["tag"])
                if k not in seen:
                    seen.add(k); out.append(r)
            rows = out
        return sorted(rows, key=lambda r: (-r["accuracy"], r["latency_median_s"]))

    def insert_trial(self, experiment, sampler, seed, number, config, accuracy, latency, mem_mb=None):
        self.db.execute("INSERT INTO trials (ts,experiment,sampler,seed,number,config,accuracy,latency_median_s,mem_mb) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (time.time(), experiment, sampler, seed, number, json.dumps(config), accuracy, latency, mem_mb))
        self.db.commit()

    def fetch_trials(self, experiment):
        rows = [dict(r) for r in self.db.execute("SELECT * FROM trials WHERE experiment=? ORDER BY id", (experiment,))]
        for r in rows: r["config"] = json.loads(r["config"])
        return rows

    def insert_candidate(self, search_id, method, gen, genome, res, task=None):
        self.db.execute("INSERT INTO candidates (search_id,method,gen,ts,key,config,n,accuracy,latency_s,mem_mb,pruned,task) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (search_id, method, gen, time.time(), genome.key(), json.dumps(genome.to_dict()),
                         res.get("n"), res["accuracy"], res["latency"], res.get("mem_mb"), int(res.get("pruned", False)), task))
        self.db.commit()

    def fetch_candidates(self, search_id=None):
        if search_id is None:
            search_id = self.db.execute("SELECT MAX(search_id) m FROM candidates").fetchone()["m"]
        return [dict(r) for r in self.db.execute("SELECT * FROM candidates WHERE search_id=? ORDER BY id", (search_id,))]
