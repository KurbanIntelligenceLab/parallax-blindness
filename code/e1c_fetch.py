"""E1c: fetch single files from the PlanarTrack benchmark zip (Liu et al., ICCV 2023) by HTTP range reads, without the 107 GB download.

The benchmark is one OneDrive file, PlanarTrack-Data.zip (107,476,639,386 bytes, ZIP64, 988,184 entries: sequences/Seq_XXXXX/NNNNN.jpg,
annos/, training-test-splits/). The public share link resolves anonymously (OneDrive "badger" guest token, the same call the share
page makes for a visitor; no account, no form) to a download URL that answers HTTP range requests. So the central directory (139 MB)
is read once, and each member is fetched as [local header offset, + header + compressed size] and inflated.
Untrusted data: run with `python -I`; paths are arguments; member names are checked against the central directory before writing.

  python -I e1c_fetch.py url   --out url.txt                                  resolve the share link to a (temporary) download URL
  python -I e1c_fetch.py cd    --url url.txt --out cd.json                    read the central directory -> name: [method, csize, usize, offset, crc]
  python -I e1c_fetch.py get   --url url.txt --cd cd.json --names list.txt --out DIR [--workers 8]
                                                                              fetch members (one name per line) to DIR/<name inside the zip>
"""
import argparse, base64, json, os, struct, sys, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

SHARE = "https://1drv.ms/u/s!AiNXDMvtaw5Jjg8Yjusmnybv3Slo?e=Fi0HS5"       # README link "Benchmark-OneDrive (~107G)"
SIZE = 107476639386
BADGER_APP = "5cbed6ac-a083-4e14-b191-b4ba07653de2"                      # OneDrive web client's public app id for guest tokens


def http(url, headers=None, data=None, rng=None, timeout=120):
    h = dict(headers or {})
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read()
        if rng and r.status != 206:
            raise RuntimeError(f"range not honoured (HTTP {r.status})")
        return b


def cmd_url(a):
    tok = json.loads(http("https://api-badgerp.svc.ms/v1.0/token", {"Content-Type": "application/json"},
                          json.dumps({"appId": BADGER_APP}).encode()))["token"]
    enc = base64.b64encode(SHARE.encode()).decode().replace("/", "_").replace("+", "-").rstrip("=")
    it = json.loads(http(f"https://my.microsoftpersonalcontent.com/_api/v2.0/shares/u!{enc}/driveitem",
                         {"Authorization": f"Badger {tok}", "Prefer": "autoredeem"}))
    assert it["name"] == "PlanarTrack-Data.zip" and int(it["size"]) == SIZE, (it["name"], it["size"])
    open(a.out, "w").write(it["@content.downloadUrl"] + "\n")
    print(f"[url] {it['name']} {it['size']} bytes, modified {it['lastModifiedDateTime']} -> {a.out}")


def read_cd(url):
    tail = http(url, rng=(SIZE - 65536, SIZE - 1))
    j = tail.rfind(b"PK\x06\x06")
    _, _, _, _, _, _, _, n, cd_size, cd_off = struct.unpack("<IQHHIIQQQQ", tail[j:j + 56])
    b = http(url, rng=(cd_off, cd_off + cd_size - 1), timeout=1200)
    out, p = {}, 0
    while p < len(b) and b[p:p + 4] == b"PK\x01\x02":
        (_, _, _, _, cm, _, _, crc, cs, us, nl, el, cl, _, _, _, lo) = struct.unpack("<IHHHHHHIIIHHHHHII", b[p:p + 46])
        name = b[p + 46:p + 46 + nl].decode("utf8", "replace")
        ex, q = b[p + 46 + nl:p + 46 + nl + el], 0
        while q + 4 <= len(ex):                                              # ZIP64 extra field: sizes / offset that overflow 32 bit
            hid, hl = struct.unpack("<HH", ex[q:q + 4]); d, k = ex[q + 4:q + 4 + hl], 0
            if hid == 1:
                if us == 0xFFFFFFFF: us = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
                if cs == 0xFFFFFFFF: cs = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
                if lo == 0xFFFFFFFF: lo = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
            q += 4 + hl
        if not name.startswith("__MACOSX") and not name.endswith("/"):
            out[name] = [cm, cs, us, lo, crc]
        p += 46 + nl + el + cl
    assert len(out) > 0 and p == len(b), (len(out), p, len(b))
    return out, n


def cmd_cd(a):
    url = open(a.url).read().strip()
    cd, n = read_cd(url)
    json.dump(cd, open(a.out, "w"))
    print(f"[cd] {n} entries in the zip, {len(cd)} files kept (no __MACOSX, no folders) -> {a.out}")


def fetch_one(url, cd, name, out):
    cm, cs, us, lo, crc = cd[name]
    dst = os.path.join(out, name)
    if os.path.exists(dst) and os.path.getsize(dst) == us:
        return name, "skip"
    b = http(url, rng=(lo, lo + 30 + 1024 + cs - 1))                         # local header + name/extra (<= 1 KB assumed) + data
    assert b[:4] == b"PK\x03\x04", name
    nl, el = struct.unpack("<HH", b[26:30])
    raw = b[30 + nl + el:30 + nl + el + cs]
    assert len(raw) == cs, (name, len(raw), cs)
    data = zlib.decompress(raw, -15) if cm == 8 else raw
    assert len(data) == us and (zlib.crc32(data) & 0xFFFFFFFF) == crc, f"{name}: size / crc mismatch"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    open(tmp, "wb").write(data); os.replace(tmp, dst)
    return name, "ok"


def cmd_get(a):
    url = open(a.url).read().strip()
    cd = json.load(open(a.cd))
    names = [x.strip() for x in open(a.names) if x.strip()]
    bad = [x for x in names if x not in cd or ".." in x or x.startswith("/")]
    assert not bad, f"not in the zip: {bad[:5]}"
    nb = sum(cd[x][1] for x in names)
    print(f"[get] {len(names)} files, {nb / 1e6:.1f} MB compressed -> {a.out}")
    errs = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch_one, url, cd, x, a.out) for x in names]
        for i, f in enumerate(futs):
            try:
                f.result()
            except Exception as e:                                           # report and continue; rerun fetches only the missing ones
                errs.append(f"{names[i]}: {e}")
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(names)}", flush=True)
    print(f"[get] done, {len(errs)} errors" + ("".join("\n  " + e for e in errs[:10]) if errs else ""))
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("url"); p.add_argument("--out", required=True)
    p = sub.add_parser("cd"); p.add_argument("--url", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("get"); p.add_argument("--url", required=True); p.add_argument("--cd", required=True); p.add_argument("--names", required=True)
    p.add_argument("--out", required=True); p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"url": cmd_url, "cd": cmd_cd, "get": cmd_get}[a.cmd](a)
