"""Add the December 18 flights to the verified 74-flight dataset, preserving both sources."""
import argparse
import json
from pathlib import Path

from prepare_combined74 import ROOT, verify_and_link


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "data/combined74")
    parser.add_argument("--dec18", type=Path, default=ROOT / "data/dec18",
                        help="Extracted folder containing trial_69 through trial_91")
    parser.add_argument("--out", type=Path, default=ROOT / "data/combined97")
    args = parser.parse_args()
    manifests = ROOT / "manifests/combined97"
    sources = json.loads((manifests / "sources.json").read_bytes())["sources"]
    trials = {}
    for key, source in sources.items():
        number = int(key)
        if source["source"] == "dec18":
            trials[number] = args.dec18 / source["original"]
        else:
            trials[number] = args.base / f"trial_{number:02d}"
    verify_and_link(trials, args.out, manifests)
    print(f"Verified all {len(trials)} flights in {args.out}")


if __name__ == "__main__":
    main()
