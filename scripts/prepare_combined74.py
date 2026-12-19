"""Restore the three recorded batches as one verified, read-only-by-convention dataset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests/combined74"


def prepare(sources, out):
    split = json.loads((MANIFESTS / "split.json").read_bytes())
    trials = {int(i): sources[s["source"]] / s["original"] for i, s in split["sources"].items()}
    verify_and_link(trials, out, MANIFESTS)


def verify_and_link(trials, out, manifests):
    """Check logs, metadata and retained JPEGs before exposing the combined directory."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new destination for the combined flights: {out}")
    quality = (manifests / "quality.json").read_bytes()
    audit = json.loads(quality)
    integrity = json.loads((manifests / "integrity.json").read_bytes())
    expected = integrity.get("quality_manifest_sha256")
    if expected and hashlib.sha256(quality).hexdigest() != expected:
        raise ValueError("The frame audit differs from the training run")
    if set(trials) != set(range(1, len(audit["trials"]) + 1)):
        raise ValueError("Flight IDs do not match the frame audit")
    fingerprint = hashlib.sha256()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "flights"
        staging.mkdir()
        for number, path in sorted(trials.items()):
            trial = path.resolve(strict=True)
            name = f"trial_{number:02d}"
            record = audit["trials"][name]
            for filename, field in [("data_log.json", "log_sha256"), ("metadata.json", "metadata_sha256")]:
                if hashlib.sha256((trial / filename).read_bytes()).hexdigest() != record[field]:
                    raise ValueError(f"{trial / filename} differs from the recorded audit")
            excluded = {i for ranges in record["excluded_ranges_inclusive"].values()
                        for low, high in ranges for i in range(low, high + 1)}
            for index, row in enumerate(json.loads((trial / "data_log.json").read_bytes())):
                if index not in excluded:
                    image = (trial / row["image_path"]).read_bytes()
                    fingerprint.update(f"{name}/{index}:".encode() + hashlib.sha256(image).digest())
            (staging / name).symlink_to(os.path.relpath(trial, out.resolve()), target_is_directory=True)
        if fingerprint.hexdigest() != integrity["retained_frame_sha256"]:
            raise ValueError("The retained images differ from the combined training data")
        staging.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("staff", "personal", "new"):
        parser.add_argument("--" + source, type=Path, default=ROOT / "data" / source)
    parser.add_argument("--out", type=Path, default=ROOT / "data/combined74")
    args = parser.parse_args()
    prepare({"staff": args.staff, "personal": args.personal, "new": args.new}, args.out)
    print(f"Verified all 74 flights in {args.out}")


if __name__ == "__main__":
    main()
