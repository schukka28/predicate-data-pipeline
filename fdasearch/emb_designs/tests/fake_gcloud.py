#!/usr/bin/env python3
"""Stand-in for the few gcloud commands vm/startup.sh uses, backed by a local directory (FAKE_GCS/<bucket>/...).
Used by tests/sim_startup.sh to run the real startup script end to end without a cloud project."""
import glob, os, re, shutil, sys, time

ROOT = os.environ["FAKE_GCS"]
CALLS = os.path.join(ROOT, "_calls.log")


def loc(url):
    return os.path.join(ROOT, url[5:]) if url.startswith("gs://") else url


def expand(src):
    p = loc(src)
    hits = sorted(glob.glob(p)) if "*" in p else ([p] if os.path.exists(p) else [])
    return hits


def cp(args):
    rec = "-r" in args; noclob = "--no-clobber" in args
    paths = [a for a in args if not a.startswith("-")]
    srcs, dest = paths[:-1], paths[-1]
    d = loc(dest); n = 0
    # as the real gcloud: several sources (or a wildcard) into a local folder need that folder to exist already
    many = len(srcs) > 1 or any("*" in s for s in srcs)
    if not dest.startswith("gs://") and (dest.endswith("/") or many) and not os.path.isdir(d):
        print(f"ERROR: (gcloud.storage.cp) Destination URL must name an existing directory. Provided: {dest}.", file=sys.stderr)
        return 1
    for s in srcs:
        hits = expand(s)
        if not hits:
            print(f"ERROR: no match for {s}", file=sys.stderr); return 1
        for h in hits:
            if os.path.isdir(h):
                if not rec:
                    print("ERROR: directory without -r", file=sys.stderr); return 1
                for dp, _, fs in os.walk(h):
                    for f in fs:
                        rel = os.path.relpath(os.path.join(dp, f), os.path.dirname(h))
                        t = os.path.join(d, rel)
                        if noclob and os.path.exists(t):
                            continue
                        os.makedirs(os.path.dirname(t), exist_ok=True); shutil.copy(os.path.join(dp, f), t); n += 1
            else:
                t = os.path.join(d, os.path.basename(h)) if dest.endswith("/") or os.path.isdir(d) else d
                if noclob and os.path.exists(t):
                    continue
                os.makedirs(os.path.dirname(t), exist_ok=True); shutil.copy(h, t); n += 1
    return 0


def rsync(args):
    ex = None
    if "-x" in args:
        i = args.index("-x"); ex = re.compile(args[i + 1]); args = args[:i] + args[i + 2:]
    paths = [a for a in args if not a.startswith("-")]
    s, d = loc(paths[0]), loc(paths[1])
    for dp, _, fs in os.walk(s):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), s)
            if ex and ex.search(rel):
                continue
            t = os.path.join(d, rel); os.makedirs(os.path.dirname(t), exist_ok=True); shutil.copy(os.path.join(dp, f), t)
    return 0


def ls(args):
    long = "-l" in args
    url = [a for a in args if not a.startswith("-")][0]
    p = loc(url)
    if p.endswith("/**"):
        base = p[:-3]; hits = [os.path.join(dp, f) for dp, _, fs in os.walk(base) for f in fs]
    else:
        hits = expand(url.rstrip("/")) if "*" in url else ([p] if os.path.exists(p.rstrip("/")) else [])
        if hits and os.path.isdir(hits[0]):
            hits = [os.path.join(hits[0], x) for x in os.listdir(hits[0])]
    if not hits:
        print(f"ERROR: One or more URLs matched no objects: {url}", file=sys.stderr); return 1
    for h in hits:
        u = "gs://" + os.path.relpath(h, ROOT)
        if os.path.isdir(h):   # a folder lists as its prefix, with a trailing slash (as the real gcloud)
            print(u + "/"); continue
        print(f"{os.path.getsize(h):>12}  2026-12-05T00:00:00Z  {u}" if long else u)
    return 0


def main():
    a = [x for x in sys.argv[1:] if x not in ("-q", "--quiet")]
    open(CALLS, "a").write(time.strftime("%H:%M:%S ") + " ".join(sys.argv[1:]) + "\n")
    if a[:2] == ["storage", "cp"]: return cp(a[2:])
    if a[:2] == ["storage", "rsync"]: return rsync(a[2:])
    if a[:2] == ["storage", "ls"]: return ls(a[2:])
    if a[:3] == ["compute", "instances", "create"]:   # recorded; FAKE_CREATE_FAIL=N fails the first N attempts
        f = os.path.join(ROOT, "_create_attempts"); n = int(open(f).read()) + 1 if os.path.exists(f) else 1
        open(f, "w").write(str(n))
        if n <= int(os.environ.get("FAKE_CREATE_FAIL", "0")):
            print("ERROR: ZONE_RESOURCE_POOL_EXHAUSTED", file=sys.stderr); return 1
        open(os.path.join(ROOT, "_created"), "w").write("\n".join(a)); return 0
    if a[:3] == ["compute", "instances", "delete"]:
        open(os.path.join(ROOT, "_deleted"), "w").write(" ".join(a)); return 0
    print("fake gcloud: unsupported", a, file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
