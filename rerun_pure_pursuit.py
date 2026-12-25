"""Reruns only the pure pursuit deliveries after the safety field deadlock fix, keeping the DWA and RL
results, which the fix does not touch."""
import json
from pathlib import Path

from ddnav import experiments as ex

OUT = Path(__file__).parent / "results"

if __name__ == "__main__":
    for name, fn in (("navigation.json", ex.navigation), ("crowd.json", ex.crowd)):
        rows = json.loads((OUT / name).read_text())
        kept = [r for r in rows if r["controller"] != "pure pursuit"]
        new = fn(60, controllers=["pure pursuit"], workers=4)
        ex.save(kept + new, OUT / name)
        print(f"{name}: replaced {len(rows) - len(kept)} pure pursuit deliveries with {len(new)}")
