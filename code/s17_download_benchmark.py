"""s17_download_benchmark - download the open benchmark data (PLOS ONE S1/S2; Romanian data set pinned to a git commit) into
../external_raw, extract the Romanian archive, and verify checksums against external_data_manifest.json. Standard library only.
Run once:  python s17_download_benchmark.py      then  python -I s17a_sanitize_benchmark.py  and  python s17_benchmark.py
Add --verify to only check files that are already present (no download)."""
import hashlib, json, os, sys, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "..", "external_raw")
MAN = json.load(open(os.path.join(HERE, "external_data_manifest.json"), encoding="utf-8"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main(verify_only=False):
    ok = True
    for e in MAN["files"]:
        if not (e["path"].startswith("plos_flood") or e["path"].startswith("romania")): continue
        p = os.path.join(RAW, *e["path"].split("/")); os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p) and not verify_only:
            print("downloading", e["url"]); urllib.request.urlretrieve(e["url"], p)
        if not os.path.exists(p): print("MISSING", p); ok = False; continue
        if "git_commit" in e:
            c = zipfile.ZipFile(p).comment.decode("ascii", "ignore").strip()
            good = c == e["git_commit"]; print(("OK  " if good else "DIFF") + f" {e['path']} commit {c}")
            x = os.path.join(os.path.dirname(p), "x")
            if good and not os.path.isdir(x):
                zipfile.ZipFile(p).extractall(x)
        else:
            s = sha256(p); good = s == e["sha256"]; print(("OK  " if good else "DIFF") + f" {e['path']} sha256 {s}")
        ok &= good
    print("all verified" if ok else "verification differences: see above"); return ok


if __name__ == "__main__":
    sys.exit(0 if main("--verify" in sys.argv) else 1)
