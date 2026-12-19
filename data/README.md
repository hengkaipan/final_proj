# Recordings

The Git checkout includes a 24-frame replay example. Store full recordings under `data/`. The trainer accepts a directory of `trial_XX` folders from either the team recorder or the course dataset.

## Format of one demonstration

```text
trial_11/
  metadata.json
  data_log.json
  images/frame_000090.jpg
  ...
```

Each element of `data_log.json` represents one successful camera capture. At a target 20 Hz the recorder snapshots the current command and latest state before reading the receiver. A failed read or a read taking at least one second is skipped. Use the recorded timestamps when computing elapsed time. [Example log](../examples/replay/data_log.json) · [Example metadata](../examples/replay/metadata.json)

| Field | Meaning |
|---|---|
| `timestep`, `timestamp` | Frame number and seconds since recording began. Edited flights can have gaps in frame numbers. |
| `image_path` | Path to the corresponding JPEG relative to the trial directory. The team’s recorded setup removes 110 rows from the top of the raw 640 × 480 receiver frame, producing a 640 × 370 JPEG. |
| `state` | Estimated position `x, y, z` in metres, velocity `vx, vy, vz` in m/s, and attitude `roll, pitch, yaw` in degrees. Used for analysis and detecting stationary intervals. |
| `action` | Pilot command `[vx, vy, vz, yaw_rate]` in body axes. Positive linear components are forward, left and up in m/s. Yaw rate is in deg/s. For example, `[0.2, 0.2, 0, 0]` commands diagonal forward-left motion. |
| `metadata.json` | Trial ID, number of rows, duration, target collection rate, top crop, stored image shape, and field order. |

## Frame cleaning

1. Validate the trial's row count, strictly increasing timestamps and timesteps, relative image paths, four command components, and finite telemetry. A structural error stops the audit so the input can be corrected.
2. Check JPEG readability, dimensions, consecutive identical images, and signs of a lost analog picture. A thumbnail heuristic uses brightness, color and contrast. A manual review can mark severe tearing by image path and SHA-256. The optional contact sheet ranks frames for inspection.
3. Trim zero-command rows before the first and after the last active command. During an interior zero-command interval lasting at least 0.50 s, exclude a row only after the first 0.25 s and when measured 3D speed is below 0.05 m/s. Slow movement under an active command is retained. Timing gaps and near-frozen intervals are reported for review.
4. Write inclusive **zero-based log row** ranges grouped by exclusion reason. The original recordings stay intact. The loader checks the log and metadata fingerprints, applies the mask, and splits by whole flight so adjacent images from one flight stay together.

The reviewed team audit retained **5,853 of 6,525 frames**. It excluded 598 endpoint hovers, 55 stationary-pause frames, 12 lost pictures and seven manually confirmed torn frames. The staff audit retained 12,776 of 13,733. [Audit implementation](../crazyflie_il/audit_demos.py) · [Team audit](../manifests/personal/quality.json) · [Staff audit](../manifests/staff/quality.json)

## Personal demonstrations

Obtain `crazyflie-personal-demos.tar.gz` from the project team to reproduce the personal-flight runs. It contains all 21 flights with the original JPEGs, logs, and metadata. Place it beside the repository and run these commands from the repository root.

```sh
audit_file="$PWD/manifests/personal/archive.sha256"
(cd .. && shasum -a 256 -c "$audit_file")
tar -xkzf ../crazyflie-personal-demos.tar.gz
```

The first trial will be at `data/personal/trial_01`. Each trial has `metadata.json`, `data_log.json`, and `images/`. Image paths in the log are relative to the trial. The recorded JPEGs already have the receiver overlay cropped. New collections go in `data/recordings/`, so the original audits keep matching their trial IDs.

## Staff demonstrations

Download and unzip the 38-flight dataset through the course Google Drive using a Princeton account. Place the resulting `il_dataset` folder at `data/staff` so that `data/staff/trial_01/data_log.json` exists. The original staff JPEGs stay in the course download. [Course staff dataset](https://drive.google.com/file/d/1hgEG0j39_dQzKIepr9XRy3im8qH9uI3t/view?usp=drive_link)

The browser viewer reads the restored staff logs and camera images directly from your computer. Run the server from the repository root and open the viewer address it serves.

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Open [the local staff viewer](http://127.0.0.1:8000/tools/staff-viewer/) and choose a flight. For a personal trial, generate its video and plots with `python -m crazyflie_il.analyze_il_data data/personal/trial_11`.

## Combined dataset

In a fresh checkout, build the linked dataset from the two restored sources. Run this once with a new output directory. The command verifies the log and metadata fingerprints, hashes the retained JPEGs, and produces a flight-level split.

```sh
python -m crazyflie_il.prepare_joint_data \
  --personal data/personal --staff data/staff \
  --personal-audit manifests/personal/quality.json --staff-audit manifests/staff/quality.json \
  --out data/joint
cmp data/joint/integrity.json manifests/joint/integrity.json
cmp data/joint/quality.json manifests/joint/quality.json
cmp data/joint/split.json manifests/joint/split.json
```

Staff flight IDs are 1–38 and personal IDs are offset by 38. There are 39 training, eight validation and 12 comparison flights. The retained images had zero exact duplicates across partitions. [Split and pilot IDs](../manifests/joint/split.json) · [Dataset integrity](../manifests/joint/integrity.json)

## Combined 74-flight dataset

The full fits use 38 staff flights, 21 earlier team flights and 15 additional team flights. The combined audit retains 22,251 of 24,122 rows. It excludes 1,598 endpoint hovers, 60 stationary pauses, 56 lost pictures, 150 repeated frames and seven severely torn images. No exact retained JPEG occurs in multiple development partitions. [Frame exclusions](../manifests/combined74/quality.json) · [Image integrity](../manifests/combined74/integrity.json)

For the 15 newer flights, the audit retained 3,622 of 3,864 frames after removing 175 endpoint hovers, 12 lost pictures and 55 duplicates. The median frame interval is about 62 ms. No interval exceeded 73 ms. The dataset has one image path per commanded action. The timestamps cannot measure physical sensor-to-command delay. [New batch timing checks](../manifests/combined74/new_data_checks.json)

Restore the staff and personal directories as above. Extract the additional team archive separately and pass the folder containing its 15 `trial_XX` directories. From the project root, for example, run the following with the new batch in `data/new`.

```sh
python scripts/prepare_combined74.py --staff data/staff --personal data/personal --new data/new
```

The preparation script verifies the logged data, metadata and retained image hashes, then builds `data/combined74` with relative symbolic links. Keep the original folders available. Staff trials keep IDs 1–38, the earlier team trials use 39–59 and the newer ones use 60–74. The development comparison uses 49 training flights, ten validation flights and 15 reserved test flights. All six full-data models use every flight. [Source mapping](../manifests/combined74/split.json) · [Training commands](../docs/TRAINING.md#combined-training)

## Combined 97-flight dataset

Restore [the first 74 flights](#combined-74-flight-dataset) and obtain `raw_drone_recordings_trials_69-91.zip` from the team. Extract it into a separate folder. Original trial numbers 69–74 overlap with earlier combined IDs. The preparation script maps the entire new batch to 75–97 and checks log, metadata and retained image hashes before creating `data/combined97`.

```sh
unzip -n "$HOME/Downloads/raw_drone_recordings_trials_69-91.zip" -d data/dec18
python scripts/prepare_combined97.py --base data/combined74 --dec18 data/dec18
```

Use a fresh output directory. Keep the source directories in place because the combined trials are symbolic links. The resulting dataset has **28,460 training frames from 30,817 recorded rows**, including 6,209 of the 6,695 new rows. No two flights shared an identical JPEG.

For the new batch, the standard audit removed 128 repeats, 9 lost pictures, 91 endpoint hovers and 40 stationary frames. Visual review excluded 5 more corrupted pictures. We also excluded both sides of two timestamp gaps longer than 0.5 seconds in trial 85. Six flights (86–91) contained 212 yaw commands, three of which had already been excluded. We masked the remaining 209 to preserve the eight-command vocabulary. Zero-yaw examples from those flights remain, including off-axis views. The original actions and images are unchanged.

Use the archived audit when reproducing these checkpoints. The standard audit alone cannot reproduce the manual, timing and yaw exclusions. [Source mapping](../manifests/combined97/sources.json) · [Frame exclusions](../manifests/combined97/quality.json) · [Integrity checks](../manifests/combined97/integrity.json) · [Training commands](../docs/TRAINING.md#97-flight-training-and-replay)
