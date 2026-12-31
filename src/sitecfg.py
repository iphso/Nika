"""Site settings: every machine-specific path comes from ../site.env (gitignored; template: ../site.env.example).

Run specs stay portable: dumps() writes a path under one of the PORTABLE directories as "${NIKA_SCRATCH}/...", and
expand() / spec_args() put this site's path back when a job reads the spec."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORTABLE = ("NIKA_SCRATCH", "NIKA_WORK", "NIKA_BENCH")


def _load(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: copy site.env.example to site.env and fill it in")
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                k, v = line.split("=", 1)
                out[k] = os.path.expanduser(v)
    return out


SITE = _load(os.path.join(ROOT, "site.env"))
SCRATCH, WORK, BENCH = (SITE[k] for k in PORTABLE)
RUNS = f"{SCRATCH}/runs"
UVG, UVG_RESTAGED = f"{BENCH}/uvg", f"{WORK}/data/uvg"
ON_CLUSTER = os.path.isdir(SCRATCH)


def dumps(row):
    """json.dumps for spec lines, with this site's directories written as variables"""
    s = json.dumps(row)
    for k in sorted(PORTABLE, key=lambda k: -len(SITE[k])):
        s = re.sub(re.escape(SITE[k]) + r'(?=[/"])', lambda m: "$" + "{" + k + "}", s)
    return s


def expand(s):
    return re.sub(r"\$\{(%s)\}" % "|".join(PORTABLE), lambda m: SITE[m[1]], s)


def spec_args(line):
    """argument list of one spec line, paths expanded"""
    return json.loads(expand(line))["args"]
