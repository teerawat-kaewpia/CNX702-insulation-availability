"""s01 - Ingest SMA Sunny Central (SN 180802142) logs of the adiCET 702 kWp plant.

Sources (read-only):
  * 5-min daily CSV exports 2017-11 .. 2023-09, preferably from the monthly zip
    (falls back to loose CSV files when a day is missing from the zip);
  * 1-min SC*.LOG files 2024-01 .. 2024-12 (aggregated here to 5-min means so both
    eras share one table; the 1-min table is also saved for 2024-only analyses).
Output: work/inv5.csv.gz  (one row per 5-min stamp, local time UTC+7)
        work/inv1_2024.csv.gz
"""
import os, re, glob, io, zipfile, sys
import numpy as np, pandas as pd

from common import data_path
ROOT = data_path("CNX702_RAW")
SF = os.path.join(ROOT, "702 kWp Solar Farm")
OUT = os.path.join(os.path.dirname(__file__), "..", "work")
KEEP = ["Pac", "Ppv", "Vpv", "Ipv", "Vac", "Iac", "Fac", "Riso", "ExtSolIrr", "E-Total", "E-heute",
        "h-On", "ErrNo", "Error", "Mode", "Msg", "GriSwStt", "Qac", "Sac", "PF"]

def file_date(name):
    b = os.path.basename(name)
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", b)
    if m: return pd.Timestamp(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"(\d{2})-(\d{2})-(\d{4})", b)
    if m: return pd.Timestamp(int(m[3]), int(m[2]), int(m[1]))
    return None

LABELS = {}

def parse_csv(raw, day):
    txt = raw.decode("latin-1")
    lines = txt.splitlines()
    sep = ";" if "Semicolon" in lines[0] else (":" if "Colon" in lines[0] else ",")
    hdr_i = next(i for i, l in enumerate(lines[:10]) if l.replace('"', '').startswith("TimeStamp"))
    df = pd.read_csv(io.StringIO("\n".join([lines[hdr_i]] + lines[hdr_i + 2:])), sep=sep, dtype=str, quotechar='"')
    out = pd.DataFrame({"t": [day + pd.Timedelta(hours=int(s[:2]), minutes=int(s[3:5])) for s in df["TimeStamp"]]})
    for c in KEEP:
        if c in df:
            s = df[c].astype(str)
            if c in ("Mode", "Msg", "Error", "GriSwStt"):
                for lab in s[s.str.contains(":", regex=False)].unique():
                    LABELS.setdefault(c, set()).add(lab)
            v = s.str.split(":").str[0].str.strip()
            out[c] = pd.to_numeric(v, errors="coerce")
    return out

frames, seen = [], set()
months = sorted(d for d in os.listdir(SF) if re.match(r"\d{4}-\d{2}$", d))
for m in months:
    p = os.path.join(SF, m)
    for z in glob.glob(os.path.join(p, "*.zip")):
        try:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.lower().endswith(".csv"):
                        d = file_date(n)
                        if d is None or d in seen: continue
                        try:
                            frames.append(parse_csv(zf.read(n), d)); seen.add(d)
                        except Exception as e:
                            print("bad", z, n, e)
        except zipfile.BadZipFile:
            print("badzip", z)
    for f in glob.glob(os.path.join(p, "*.csv")):
        d = file_date(f)
        if d is None or d in seen: continue
        try:
            frames.append(parse_csv(open(f, "rb").read(), d)); seen.add(d)
        except Exception as e:
            print("bad", f, e)
csv5 = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t")
csv5["src"] = "csv5"
print("CSV era days:", len(seen), csv5.t.min(), csv5.t.max())
import json
json.dump({k: sorted(v) for k, v in LABELS.items()}, open(os.path.join(OUT, "code_labels.json"), "w"), indent=1)

# ---- 2024 1-min LOG files
LOGCOLS = {"E-Total": "E-Total", "Pac (Avg)": "Pac", "PpvSma (Avg)": "Ppv", "Vpv (Avg)": "Vpv", "IpvSma (Avg)": "Ipv",
           "VacL1 (Avg)": "Vac", "IacL1 (Avg)": "Iac", "Fac (Avg)": "Fac", "Riso (Avg)": "Riso", "ErrNo": "ErrNo",
           "OpSttDsp": "Mode", "GriSwStt": "GriSwStt", "h-On": "h-On", "Qac (Avg)": "Qac",
           "VpvPosToPE (Avg)": "VposPE", "VpvNegToPE (Avg)": "VnegPE", "VpvPosToPE (Min)": "VposPE_min",
           "VpvPosToPE (Max)": "VposPE_max", "VpvNegToPE (Min)": "VnegPE_min", "VpvNegToPE (Max)": "VnegPE_max",
           "TmpCab1 (Max)": "Tcab1", "TmpHs (Max)": "Ths", "TmpExl1 (Max)": "Text", "PwrDif (Avg)": "PwrDif",
           "DcSwStt": "DcSwStt", "OpSttBfr": "OpSttBfr"}
lf = []
for f in sorted(glob.glob(os.path.join(SF, "2024-*", "*", "SC*.LOG"))):
    lines = open(f, "rb").read().decode("latin-1").splitlines()
    try:
        hi = next(i for i, l in enumerate(lines[:40]) if l.startswith("TimeStamp"))
    except StopIteration:
        print("nohdr", f); continue
    df = pd.read_csv(io.StringIO("\n".join([lines[hi]] + lines[hi + 2:])), sep=";", dtype=str, on_bad_lines="skip")
    o = pd.DataFrame({"t": pd.to_datetime(df["TimeStamp"], format="%d.%m.%Y %H:%M:%S", errors="coerce")})
    for k, v in LOGCOLS.items():
        if k in df: o[v] = pd.to_numeric(df[k].str.strip(), errors="coerce")
    lf.append(o)
log1 = pd.concat(lf, ignore_index=True).dropna(subset=["t"]).drop_duplicates("t").sort_values("t")
log1.to_csv(os.path.join(OUT, "inv1_2024.csv.gz"), index=False)
print("LOG rows", len(log1), log1.t.min(), log1.t.max())
g = log1.set_index("t")
agg = g.drop(columns=["E-Total", "h-On", "ErrNo", "Mode", "GriSwStt", "DcSwStt", "OpSttBfr"]).resample("5min", label="right", closed="right").mean()
for c in ["E-Total", "h-On"]:
    agg[c] = g[c].resample("5min", label="right", closed="right").last()
for c in ["ErrNo", "Mode", "GriSwStt"]:
    agg[c] = g[c].resample("5min", label="right", closed="right").max()
agg = agg.dropna(subset=["Pac"]).reset_index(); agg["src"] = "log1"
# where both eras cover a stamp (some 2024-folder LOG files also hold 2022 days), keep the CSV record
agg = agg[~agg.t.dt.normalize().isin(set(csv5.t.dt.normalize()))]
inv5 = pd.concat([csv5, agg], ignore_index=True).drop_duplicates("t").sort_values("t")
inv5.to_csv(os.path.join(OUT, "inv5.csv.gz"), index=False)
print("inv5", inv5.shape)
print(inv5.describe().T.to_string())
