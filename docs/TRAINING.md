# Collect, train and evaluate

Run commands from the repository root. Use the Python 3.11 environment from the [deployment guide](DEPLOYMENT.md). For a Linux training machine with a compatible PyTorch and torchvision pair, `python -m pip install -e .` installs the package and its dependencies. Select the training backend with `--device cpu`, `--device mps`, or `--device cuda`. The archived runs trained on CUDA. Exact weights can vary across hardware and software versions. [Restore the personal and staff recordings](../data/README.md)

## Collect and audit new demonstrations

```sh
crazyflie-collect --out data/recordings
```

In the desktop console, select the receiver and assigned radio channel, connect and check the live picture. Use the 110-row top crop to match the team setup. Choose **Take off**, wait for the stable hover, then **Start recording**. Hold W/S for forward/back and A/D for left/right. Releasing the controls requests hover. **End recording + save** finishes the demo. **Land / L** commands a descent. The Saved demos list shows completed trials. **Delete selected** moves a grounded trial into the output folder’s `.deleted/` directory.

Audit a new collection before training. Leave the historical manual review file out when auditing different recordings. To reproduce the 21-flight audit, replace `data/recordings` with `data/personal` and add `--reviewed manifests/personal/reviewed_frames.json`.

```sh
python -m crazyflie_il.audit_demos --data data/recordings --out runs/new/quality.json
crazyflie-train --data data/recordings --quality-manifest runs/new/quality.json \
  --policy classifier --augmentation pole_camera --out runs/new/discrete
crazyflie-train --data data/recordings --quality-manifest runs/new/quality.json \
  --policy flow --augmentation pole_camera --out runs/new/flow
```

The split is by complete flight and needs at least two usable trials. The audit filters endpoint hover, prolonged stationary pauses, dropped or degraded camera frames and consecutive duplicate images. The archived personal audit retained 5,853 of 6,525 frames. The loader checks each original log and metadata fingerprint, derives the action vocabulary and normalization from training data, and accounts for held-out-only pilot commands as misses.

For a first visual check after landing, run `python -m crazyflie_il.analyze_il_data data/recordings/trial_01` and open `trajectory.mp4` in that folder. Review the view through turns and the corresponding command plot. The audit also accepts `--review-sheet runs/new/candidates.jpg` to surface possible camera artifacts. [Fields and exclusion rules](../data/README.md#frame-cleaning) · [Model classes and augmentation profiles](POLICIES.md)

## 97-flight training and replay

To **run a published model**, use the [deployment guide](DEPLOYMENT.md#replay-before-connecting). Only retraining and full-dataset replay need the [97 restored flights](../data/README.md#combined-97-flight-dataset). Run the commands below from the repository root.

### Refit a new ResNet-18

Choose a name from the [December 18 table](../checkpoints/README.md#new-97-flight-replay-ranking). The catalog uses the prefix `combined97_`. The first command below previews the recipe and the second starts training. Choose a fresh output directory each time.

```sh
MODEL=resnet18_mixed_slow_all97
python scripts/retrain.py "combined97_$MODEL" --out "runs/refit/$MODEL" --dry-run
python scripts/retrain.py "combined97_$MODEL" --out "runs/refit/$MODEL"
```

Each recipe uses `--all-trials`, fine-tunes ImageNet-pretrained ResNet-18 and saves `final.pt` plus `metrics.csv`. Training may download the official ImageNet weights on first use. On an Apple Silicon Mac, you can add `--device mps --workers 0`. [Encoder and augmentation](POLICIES.md#resnet-18-encoder)

### Reproduce the replay ranking

This command scores the original images from the saved training IDs using the archived exclusions and final weights. It sorts the results by exact command agreement and includes a forward-only baseline. The replay scores measure fit to recorded pilots. They cannot estimate success on new flights.

```sh
mkdir -p runs/eval
python -m crazyflie_il.evaluate_policies --data data/combined97 \
  --quality-manifest manifests/combined97/quality.json --split training_replay \
  --checkpoints checkpoints/combined97/*/final.pt --out runs/eval/combined97-replay.json
```

For a faster run, add `--device cuda` or `--device mps` if available. For simulated pole colors, exposure and blur, add `--appearance-suite --include-mixed-poles` and choose a different output file. The [archived replay results](../results/combined97.json) include clean, red, mixed and dim views for the full set and the two batches separately.

### Evaluate on fresh flights

For an independent comparison, use whole flights that none of the five models saw in training. Put only those trials under `data/fresh`. The external mode relies on you to choose a separate collection. The evaluator counts commands outside the model vocabulary as misses.

```sh
mkdir -p runs/eval
python -m crazyflie_il.audit_demos --data data/fresh --out runs/eval/fresh-quality.json
python -m crazyflie_il.evaluate_policies --data data/fresh \
  --quality-manifest runs/eval/fresh-quality.json --split external \
  --checkpoints checkpoints/combined97/*/final.pt --out runs/eval/fresh-results.json
```

The [earlier comparison on the 23 December 18 flights](../results/combined74_on_dec18.json) used only the two 74-flight ResNets. To reproduce it, supply `--data data/dec18 --quality-manifest manifests/combined97/dec18_quality.json --split external` with `--checkpoints checkpoints/combined74/resnet18*all74/final.pt` and a new output file.

## Combined training

Restore the [74 flights](../data/README.md#combined-74-flight-dataset) first. The recipe launcher verifies the frame audit and reads the recorded training settings from the checkpoint catalog. Use a fresh output directory for each run.

```sh
python scripts/retrain.py combined74_bc_all74 --out runs/full/bc
python scripts/retrain.py combined74_flow_all74 --out runs/full/flow
python scripts/retrain.py combined74_resnet18_all74 --out runs/full/resnet
python scripts/retrain.py combined74_bc_mixed_all74 --out runs/full/bc_mixed
python scripts/retrain.py combined74_flow_mixed_all74 --out runs/full/flow_mixed
python scripts/retrain.py combined74_resnet18_mixed_all74 --out runs/full/resnet_mixed
```

These commands use `--all-trials` and write `final.pt` and a training-only `metrics.csv`. The three budgets are 22 epochs for the classifier, 37 for flow and one for pretrained ResNet-18. The first three recipes use `pole_camera`. Each takes its epoch count from the minimum validation loss of its development run. The three `pole_mixed` recipes reuse those epoch counts to compare the augmentation profiles. ResNet-18 training downloads the official ImageNet weights on first use. The saved model includes the whole encoder for offline inference.

For a development run with a separate validation split, use the recipe name from [the catalog](../checkpoints/catalog.json). The example below refits the compact classifier over a 50-epoch budget. Its output is `best.pt` at the minimum validation loss. GPU and loader differences can affect the selected epoch even with a fixed seed.

```sh
python scripts/retrain.py combined74_bc_pole_camera_50 --out runs/dev/bc
```

To reproduce the validation comparison for the published development checkpoints, use the same audit and six camera conditions.

```sh
mkdir -p runs/eval
python -m crazyflie_il.evaluate_policies --data data/combined74 \
  --quality-manifest manifests/combined74/quality.json --split validation --appearance-suite \
  --checkpoints checkpoints/combined74/*/best.pt --out runs/eval/combined74.json
```

For the six full-data fits, collect fresh demonstrations in a separate directory, audit them, and supply that audit with `--split external`. Use `checkpoints/combined74/*/final.pt` as the checkpoint list. Results on flights already seen during training measure training-set performance.

## Refit an archived recipe

The recipe launcher reads the recorded seed, model, optimizer settings, augmentation, weighting, sampling and explicit flight IDs from the checkpoint catalog. Run each experiment into a new directory. These commands reproduce the selected discrete recipe and the two flow recipes.

```sh
python scripts/retrain.py pole_camera --out runs/pole_camera
python scripts/retrain.py flow_standard --out runs/flow_standard
python scripts/retrain.py flow_pole_camera --out runs/flow_pole_camera
```

Use `--dry-run` to inspect the full command and `--workers 0` for a single-process loader on a laptop. Runs with a validation split select the epoch with minimum validation command loss and write `best.pt` plus `metrics.csv`. The discrete classifier predicts a per-command probability. The flow model encodes the image, integrates 32 fixed Gaussian probes for eight steps, and maps their endpoints to the same command vocabulary. Both deploy through `crazyflie-policy`. [All recipes and checkpoint origins](../checkpoints/README.md)

## Evaluate on recorded flights

In validation mode the evaluator uses the saved validation IDs and checks the audit digest. Models compared in the same invocation need the same training/validation split and action vocabulary. The six-view suite covers clean images, red and green poles, dim exposure, blur, and red poles with dim exposure.

For the two **new models** trained above, score them against the reserved flights from your own collection.

```sh
python -m crazyflie_il.evaluate_policies --data data/recordings \
  --quality-manifest runs/new/quality.json --split validation --appearance-suite \
  --checkpoints runs/new/discrete/best.pt runs/new/flow/best.pt --out runs/new/evaluation.json
```

To reproduce the **archived personal comparison**, restore the team recordings and run the following from the repository root.

```sh
mkdir -p runs/eval
python -m crazyflie_il.evaluate_policies --data data/personal \
  --quality-manifest manifests/personal/quality.json --split validation --appearance-suite \
  --checkpoints checkpoints/discrete/pole_camera/best.pt checkpoints/flow/flow_standard/best.pt \
  checkpoints/flow/flow_pole_camera/best.pt --out runs/eval/personal.json
```

Use `--split external` for another dataset with its own manifest. Use `--split trial_holdout --trials ...` for a disjoint test subset of the same audited dataset. Reports contain exact command agreement, steering-direction agreement and per-flight counts. Staff pilots use different trajectories and steering conventions. [Personal model selection](../results/personal_selection.json) · [Flow appearance comparison](../results/flow_appearance.json)

Exact agreement requires all four command components to match. Turn-direction agreement checks the sign of lateral velocity on frames where the pilot steered. For the next deployment step, first replay a saved trial, then preview live predictions on the ground. [Replay, preview and supervised flight](DEPLOYMENT.md)

## Rebuild the joint comparison

Prepare `data/joint` using the [dataset instructions](../data/README.md). The four member recipes are `joint`, `weighted`, `spatial`, and `source_balanced`. For example, `python scripts/retrain.py spatial --out runs/spatial` refits the finer-grid classifier. The commands below re-evaluate the **shipped** members and rebuild the mirrored export using the predeclared validation rule. To use new fits, substitute the corresponding four run paths with the same directory names.

```sh
mkdir -p runs/eval
set -- checkpoints/discrete/joint/best.pt checkpoints/discrete/weighted/best.pt \
  checkpoints/discrete/spatial/best.pt checkpoints/discrete/source_balanced/best.pt
python -m crazyflie_il.evaluate_policies --data data/joint/data \
  --quality-manifest manifests/joint/quality.json --split validation \
  --appearance-suite --compare-averages --checkpoints "$@" --out runs/eval/joint-validation.json
python -m crazyflie_il.select_joint_policy --validation runs/eval/joint-validation.json \
  --split manifests/joint/split.json --reference checkpoints/discrete/pole_camera/best.pt \
  --checkpoints "$@" --out runs/eval/joint-export
```

The shipped `spatial_mirror` checkpoint contains everything needed for inference. In the 12-flight comparison the new model improved personal turn agreement but missed more staff turns. The validation rankings report each checkpoint on its own flight split. [Checkpoint rankings](../checkpoints/README.md#validation-rankings) [Comparison rules](../results/joint_protocol.json) · [Scores by condition and flight](../results/joint_comparison.json)
