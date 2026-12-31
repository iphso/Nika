"""§22 smoke specs: each arm for 3 minutes on bosphorus.  python smoke22.py > ../runs/smoke22.jsonl"""
from explore22 import ARMS, B, row
import sitecfg
for a, sp in ARMS.items():
    print(sitecfg.dumps(row("bosphorus", a, sp, 1, 3, B.replace("explore22", "smoke22"))))
