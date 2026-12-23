"""s17a - Parse the downloaded open benchmark data sets with the standard library only (run with `python -I`).

Inputs (downloaded once, each in its own folder under ../external_raw):
  plos_flood/s002.xlsx  - Supporting data S2 of Ketjoy, Mensin and Chamsa-ard (PLOS ONE 2022, 10.1371/journal.pone.0274839): dry and wet insulation
                          resistance (MOhm) of 14 thin-film modules from a flooded PV plant in Thailand (data for Fig 9 of that paper)
  romania/x/PV-Generation-Dataset-main - Two-Site Solar PV Inverter & Weather Dataset (Romania), CC-BY-4.0,
                          https://github.com/upb-nlp/PV-Generation-Dataset : 5-min Huawei SUN2000 exports and hourly Open-Meteo weather
Outputs (../work): ext_plos_flood.csv, ext_romania_5min.csv, ext_romania_hourly.csv
"""
import csv, os, re, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "external_raw"); W = os.path.join(HERE, "..", "work")
import glob
_ro = sorted(glob.glob(os.path.join(RAW, "romania", "x", "PV-Generation-Dataset-*")))   # "-main" (branch) or "-<commit>" (pinned download)
RO = _ro[0] if _ro else os.path.join(RAW, "romania", "x", "PV-Generation-Dataset-main")


def xlsx_rows(path):
    z = zipfile.ZipFile(path); ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        x = z.read("xl/sharedStrings.xml").decode("utf8")
        for si in re.findall(r"<si>(.*?)</si>", x, re.S):
            ss.append("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S)))
    x = z.read("xl/worksheets/sheet1.xml").decode("utf8")
    for row in re.findall(r"<row[^>]*>(.*?)</row>", x, re.S):
        out = {}
        for attrs, body in re.findall(r"<c([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
            ref = re.search(r'r="([A-Z]+)\d+"', attrs); t = re.search(r't="(\w+)"', attrs)
            v = re.search(r"<v>(.*?)</v>", body or ""); isv = re.search(r"<is>.*?<t[^>]*>(.*?)</t>", body or "", re.S)
            val = v.group(1) if v else (isv.group(1) if isv else "")
            if t and t.group(1) == "s" and val != "": val = ss[int(val)]
            if ref: out[ref.group(1)] = val.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        yield out


# PLOS ONE flood data
rows = list(xlsx_rows(os.path.join(RAW, "plos_flood", "s002.xlsx")))
with open(os.path.join(W, "ext_plos_flood.csv"), "w", newline="", encoding="utf8") as f:
    wr = csv.writer(f); wr.writerow(["module", "R_dry_MOhm", "R_wet_MOhm"]); n = 0
    for r in rows:
        try:
            m, d_, w_ = int(float(r.get("B", ""))), float(r.get("C", "")), float(r.get("D", ""))
        except ValueError:
            continue
        wr.writerow([m, d_, w_]); n += 1
print("plos modules", n)

# Romania 5-min exports
COLS = {"Start Date/Time": "t_local", "Active Power (kW)": "P_ac_kW", "Total Input Power (kW)": "P_dc_kW", "Inverter Status": "status"}
with open(os.path.join(W, "ext_romania_5min.csv"), "w", newline="", encoding="utf8") as f:
    wr = csv.writer(f); wr.writerow(["site", "t_local", "P_ac_kW", "P_dc_kW", "status"]); n = 0
    for site in ("site_a", "site_b"):
        for fn in sorted(os.listdir(os.path.join(RO, site, "raw"))):
            if not re.fullmatch(r"site_[ab]_\d{4}-\d{2}\.xlsx", fn): continue
            hdr = None
            for r in xlsx_rows(os.path.join(RO, site, "raw", fn)):
                if hdr is None:
                    if "Start Date/Time" in r.values(): hdr = {k: COLS[v] for k, v in r.items() if v in COLS}
                    continue
                rec = {hdr[k]: v for k, v in r.items() if k in hdr}
                if not rec.get("t_local"): continue
                t = re.sub(r"\s*(DST|EEST|EET)$", "", rec["t_local"].strip())
                wr.writerow([site, t, rec.get("P_ac_kW", ""), rec.get("P_dc_kW", ""), rec.get("status", "")]); n += 1
print("romania 5-min rows", n)

# Romania hourly weather (Open-Meteo) - keep the columns used
KEEP = ["datetime_utc", "datetime_local", "active_power_kw", "inverter_status", "temp_c", "humidity_pct", "cloud_cover_pct", "ghi_wm2", "precip_mm",
        "solar_elevation_deg"]
with open(os.path.join(W, "ext_romania_hourly.csv"), "w", newline="", encoding="utf8") as f:
    wr = csv.writer(f); wr.writerow(["site"] + KEEP); n = 0
    for site in ("site_a", "site_b"):
        with open(os.path.join(RO, site, f"{site}_hourly_weather.csv"), encoding="utf8") as g:
            for r in csv.DictReader(g):
                wr.writerow([site] + [r.get(k, "") for k in KEEP]); n += 1
print("romania hourly rows", n)
sys.exit(0)
