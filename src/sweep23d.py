"""§23D spec generator: the one missing size of the float size sweep (~4M). 3M and 12M are §24's cells, 5.75M is §21c's, 8.4M is §23B's f5.
Same recipe as §24 (grid24.row); only the Tucker ranks change.
  python sweep23d.py count                       parameter counts of candidate ranks (CPU)
  python sweep23d.py > ../runs/specs23d.jsonl    lines for cluster/array.sbatch"""
import json
import sys

import grid24 as g

R, C = 78, 63                                    # real / spectral, ratio as §21c's 91 / 73
OUT = "/scratch/USER/nika_bitnodes/runs/sweep23d"

if __name__ == "__main__":
    if sys.argv[1:] == ["count"]:
        for r, c in ((66, 54), (77, 62), (R, C), (91, 73), (119, 95)):
            print(r, c, g.count("xs2", "uvg", g.ov(r, c, False)), flush=True)
    else:
        for v in ("ready", "jockey", "bosphorus"):
            print(json.dumps(g.row("uvg", "4", v, g.VIDS[v], 1, {"r": R, "c": C}, 16, 30, OUT)))
