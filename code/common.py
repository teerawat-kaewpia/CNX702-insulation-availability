import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "..", "work"); R = os.path.join(HERE, "..", "results"); F = os.path.join(HERE, "..", "figures")
OUTDIR = os.environ.get("CNX_OUT", "manuscript")   # build output folder (editor revision: manuscript_editor_r1)
LAT, LON = 18.92, 98.93
KWP_ARRAY, KWP_FULL = 78.0, 702.0

def data_path(var):
    """Location of a raw input directory: environment variable `var` (CNX702_RAW, CNX702_ERA5, CNX702_STATION), else the same key in
    code/paths_local.json (machine-specific, not distributed). No machine-specific default: a clear error is raised if neither is set."""
    v = os.environ.get(var)
    if not v:
        pl = os.path.join(HERE, "paths_local.json")
        if os.path.exists(pl): v = json.load(open(pl, encoding="utf-8")).get(var)
    if not v or not os.path.isdir(v):
        raise SystemExit(f"Input directory for {var} not found ({v!r}). Set it, e.g.\n"
                         f"  Windows PowerShell:  $env:{var} = 'D:\\path\\to\\data'\n  Linux/macOS:         export {var}=/path/to/data\n"
                         "Raw plant, station and ERA5 data are not distributed; the steps that need them are listed in README.md.")
    return v

def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if not np.isfinite(o) else float(o)
        if isinstance(o, (pd.Timestamp,)): return str(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    json.dump(obj, open(os.path.join(R, name), "w"), indent=1, default=conv)

def load_json(name):
    return json.load(open(os.path.join(R, name)))

def load_inv5():
    d = pd.read_csv(os.path.join(W, "inv5c.csv.gz"), parse_dates=["t"])
    d = d.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    d["Gleak"] = 1000.0 / d.Riso  # microsiemens (Riso in kOhm)
    return d

def load_capacity():
    c = pd.read_csv(os.path.join(W, "capacity_monthly.csv"), parse_dates=["month"])
    return c

def attach_capacity(d):
    c = load_capacity()[["month", "kWp_log"]]
    d = d.copy(); d["month"] = d.t.dt.to_period("M").dt.to_timestamp()
    d = d.merge(c, on="month", how="left")
    # Dec 2023 / Jan 2024: data show one array (k_daily ~ 53 kW) until 2024-01-24
    m = (d.t >= "2023-12-01") & (d.t < "2024-01-24")
    d.loc[m, "kWp_log"] = 78.0
    return d

def load_G5():
    rc = pd.read_csv(os.path.join(W, "rc1.csv.gz"), parse_dates=["t"], index_col="t").G
    rc = rc.where((rc > -20) & (rc < 1600))
    return rc.resample("5min", label="right", closed="right").mean().rename("G")

def growth_boot(s, col, nb=2000, seed=11):
    """Log-linear growth per year with a calendar-month block bootstrap. A fresh generator with a fixed seed is used on every call,
    so the same data always give the same confidence interval (s06, s11 and s13 report identical CIs for identical specifications)."""
    rg = np.random.default_rng(seed)
    x = s.yr.values.astype(float); y = np.log(s[col].values); sl = np.polyfit(x, y, 1)[0]
    blocks = s.groupby("month").indices; keys = list(blocks); b = []
    for _ in range(nb):
        ii = np.concatenate([blocks[keys[k]] for k in rg.integers(0, len(keys), len(keys))])
        if np.ptp(x[ii]) > 0: b.append(np.polyfit(x[ii], y[ii], 1)[0])
    f = lambda q: float(100 * (np.exp(np.percentile(b, q)) - 1))
    return dict(pct_per_yr=float(100 * (np.exp(sl) - 1)), ci=[f(2.5), f(97.5)], ci95=[f(2.5), f(97.5)], ci90=[f(5), f(95)], n=int(len(s)))

def load_era5():
    return pd.read_csv(os.path.join(W, "era5_site.csv"), parse_dates=["t"], index_col="t")


# ---------------------------------------------------------------- house style: no semicolons in prose, captions or table cells
_CONJ = ("and ", "but ", "whereas ", "so ", "while ", "yet ", "i.e.", "e.g.", "or ", "which ", "that ")
_GREEK = "αβγδεζηθικλμνξοπρστυφχψωΔΣ"
DESEMI_LOG = []
def _symbolic(word):
    w = word.strip(".,:()[]'\"")
    if w in ("a", "I"): return False   # article / pronoun, not a symbol
    if any(c.isdigit() for c in w): return True   # b2, M1, 3601, ...
    return (not w or len(w) == 1 or w[0].isdigit() or w[0] in _GREEK or w[0] in "{−-+±≈<>≥≤%|" or "_" in w or "/" in w
            or w in ("log", "exp", "max", "min", "ln", "vs"))
def desemi(text, cell=False):
    """Replace semicolons: inside ( ) or [ ] by a comma; in a table cell by a line break; in prose by a comma before a conjunction,
    otherwise by a full stop with the next word capitalised. Sentences that would start with a symbol or number are logged as FLAG
    so that the source wording can be revised."""
    if ";" not in text: return text
    out = []; depth = 0; i = 0
    while i < len(text):
        ch = text[i]
        if ch in "([": depth += 1
        elif ch in ")]": depth = max(0, depth - 1)
        if ch != ";":
            out.append(ch); i += 1; continue
        rest = text[i + 1:]; after = rest.lstrip(" "); skip = len(rest) - len(after)
        ctx = text[max(0, i - 60):i] + " ¦ " + after[:50]
        if depth > 0:
            out.append(","); kind = "paren"
        elif cell:
            out.append("\n"); i += 1 + skip; DESEMI_LOG.append(("cell", ctx)); continue
        elif after.startswith(_CONJ) or after == "":
            out.append(","); kind = "conj"
        else:
            out.append(".")
            w = after.split(" ")[0]
            if w[0].islower() and not _symbolic(w):
                j = i + 1 + skip; text = text[:j] + text[j].upper() + text[j + 1:]; kind = "sentence"
            elif _symbolic(w):
                kind = "FLAG"
            else:
                kind = "sentence"
        DESEMI_LOG.append((kind, ctx)); i += 1
    return "".join(out)
def write_desemi_log(tag):
    p = os.environ.get("DESEMI_LOG")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            for k, c in DESEMI_LOG: f.write(f"{tag}\t{k}\t{c}\n")