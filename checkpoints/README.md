# Checkpoint guide

## New 97-flight replay ranking

**New on December 18, 2026.** All five new checkpoints are discrete policies with a fully fine-tuned ImageNet-1K ResNet-18 encoder. Each saw every one of the 97 flights. The ranking uses **training replay** on 28,460 cleaned frames with the original camera colors. Independent evaluation needs fresh flights. The [validation tables](#validation-rankings) below use different data.

| Replay rank | New checkpoint | Exact | Correct turns | Extra turns ↓ | Epochs | Learning rate |
|---:|---|---:|---:|---:|---:|---:|
| 1 | [resnet18_mixed_slow_all97](combined97/resnet18_mixed_slow_all97/final.pt) | 81.90% | 68.8% | 7.4% | [2](combined97/resnet18_mixed_slow_all97/metrics.csv) | 0.0001 |
| 2 | [resnet18_mixed_slow_balanced_all97](combined97/resnet18_mixed_slow_balanced_all97/final.pt) | 80.90% | 78.4% | 14.1% | [2](combined97/resnet18_mixed_slow_balanced_all97/metrics.csv) | 0.0001 |
| 3 | [resnet18_mixed_all97](combined97/resnet18_mixed_all97/final.pt) | 78.55% | 71.7% | 13.6% | [1](combined97/resnet18_mixed_all97/metrics.csv) | 0.0003 |
| 4 | [resnet18_camera_all97](combined97/resnet18_camera_all97/final.pt) | 78.29% | 66.7% | 10.4% | [1](combined97/resnet18_camera_all97/metrics.csv) | 0.0003 |
| 5 | [resnet18_mixed_balanced_all97](combined97/resnet18_mixed_balanced_all97/final.pt) | 73.53% | 80.6% | 25.9% | [1](combined97/resnet18_mixed_balanced_all97/metrics.csv) | 0.0003 |

**Exact** ranks models by how often all four command components matched the pilot. **Correct turns** measures whether the model moved in the pilot’s lateral direction on frames with a left or right command. **Extra turns** measures how often it steered on frames where the pilot requested no lateral movement, including hover. Lower is better for extra turns. Always flying straight forward matches 63.34% of commands and misses every turn.

### What changed

- **camera** uses one randomized color for all detected poles. **mixed** can assign different colors to poles in the same image. Both use camera effects, small geometric changes and mirrored examples with matching commands.
- **slow** uses a lower learning rate for two epochs. The flight speed stays the same. All five models have eight available commands, up to 0.20 m/s per horizontal axis, with zero vertical speed and yaw rate.
- **balanced** gives less frequent steering directions more weight in the training loss. In the two-epoch pair this raised correct turns from 68.8% to 78.4% and extra turns from 7.4% to 14.1%.

The table reports CUDA replay. A second replay on an Apple Silicon Mac reproduced the rank order, with exact agreement differing by at most 0.011 percentage points.

The epoch links open training logs. Those scores include random augmentation and changes to the weights during training. The table above replays the final weights on the original images. [Scores by batch and camera condition](../results/combined97.json) · [Training recipes and evaluation commands](../docs/TRAINING.md#97-flight-training-and-replay)

### Run a new checkpoint

After [installation](../docs/DEPLOYMENT.md#install-and-verify), run these lines from the repository root. Set `MODEL` to any name in the table. Omitting `--checkpoint` selects the older `bc_all74` default.

```sh
MODEL=resnet18_mixed_slow_all97
CHECKPOINT="checkpoints/combined97/$MODEL/final.pt"
crazyflie-policy --checkpoint "$CHECKPOINT" --trial examples/replay
```

This 24-frame replay needs no hardware. Keep the same `CHECKPOINT` for [ground preview](../docs/DEPLOYMENT.md#preview-live-commands) and [supervised flight](../docs/DEPLOYMENT.md#supervised-flight-and-landing).

## All 74 flights

The default is **bc_all74**. Each of the six models below trained on all 22,251 audited frames from 38 staff, 21 earlier team and 15 additional team flights.

Each pair uses the same architecture, seed, learning rate, batch size and epoch count. The `pole_camera` runs use the epoch selected by the linked development run. The `pole_mixed` runs reuse that budget and can assign different colors to separate poles within the same frame. [Augmentation details](../docs/POLICIES.md#image-augmentation)

| Checkpoint | Augmentation | Epoch budget source | Epochs | Parameters | Training time |
|---|---|---|---:|---:|---:|
| [bc_all74](combined74/bc_all74/final.pt) | `pole_camera` | [bc_pole_camera_50](combined74/bc_pole_camera_50/best.pt) | [22](combined74/bc_all74/metrics.csv) | 204,280 | 8m 47s |
| [bc_mixed_all74](combined74/bc_mixed_all74/final.pt) | `pole_mixed` | [bc_pole_camera_50](combined74/bc_pole_camera_50/best.pt) | [22](combined74/bc_mixed_all74/metrics.csv) | 204,280 | 8m 51s |
| [flow_all74](combined74/flow_all74/final.pt) | `pole_camera` | [flow_pole_camera_50](combined74/flow_pole_camera_50/best.pt) | [37](combined74/flow_all74/metrics.csv) | 233,330 | 14m 43s |
| [flow_mixed_all74](combined74/flow_mixed_all74/final.pt) | `pole_mixed` | [flow_pole_camera_50](combined74/flow_pole_camera_50/best.pt) | [37](combined74/flow_mixed_all74/metrics.csv) | 233,330 | 14m 51s |
| [resnet18_all74](combined74/resnet18_all74/final.pt) | `pole_camera` | [resnet18_imagenet](combined74/resnet18_imagenet/best.pt) | [1](combined74/resnet18_all74/metrics.csv) | 11,184,712 | 0m 24s |
| [resnet18_mixed_all74](combined74/resnet18_mixed_all74/final.pt) | `pole_mixed` | [resnet18_imagenet](combined74/resnet18_imagenet/best.pt) | [1](combined74/resnet18_mixed_all74/metrics.csv) | 11,184,712 | 0m 27s |

The action table has eight commands. Nine retained examples added a backward-right command. Horizontal mirroring added its backward-left counterpart. All commands have zero vertical velocity and zero yaw rate. The two horizontal components each have magnitude at most 0.20 m/s.

The two 74-flight ResNets were also evaluated on the 6,209 usable frames from the 23 December 18 flights. The mixed model matched 64.0% of commands and 37.3% of turns. The shared-color model matched 62.0% and 37.2%. These flights were unseen by both older models and included in training for all five new ones. [External results](../results/combined74_on_dec18.json)

## Validation rankings

Rank is by **clean exact-command agreement** within each flight split. A frame counts as correct when all four predicted command components match the pilot’s command on the original image. The denominator is the number of audited validation frames. Each trained run contributes its saved minimum-validation-loss epoch. The mirrored export inherits its member’s epoch.

Each checkpoint name links to its weights. Epoch and score links point to the training history or export report.

### Combined development split

These models trained on 49 flights (14,393 frames). Validation used ten flights (2,969 frames). Exact command agreement is pooled over all frames. Correct turn measures lateral direction on frames where the pilot turned. Worst turn is the lowest turn agreement across original, red poles, green poles, dim light, blur, and red poles in dim light. Ties use worst turn, then filename. Always moving forward scores 64.8% exact agreement and 0% correct turns.

| Rank | Checkpoint | Exact | Correct turn | Worst turn | Epoch / budget |
|---:|---|---:|---:|---:|---:|
| 1 | [bc_pole_camera_50](combined74/bc_pole_camera_50/best.pt) | 73.29% | 58.8% | 56.2% | [22 / 50](combined74/bc_pole_camera_50/metrics.csv) |
| 2 | [flow_pole_camera_50](combined74/flow_pole_camera_50/best.pt) | 71.71% | 40.6% | 35.7% | [37 / 50](combined74/flow_pole_camera_50/metrics.csv) |
| 3 | [bc_pole_mixed](combined74/bc_pole_mixed/best.pt) | 71.34% | 51.8% | 46.7% | [14 / 25](combined74/bc_pole_mixed/metrics.csv) |
| 4 | [resnet18_imagenet](combined74/resnet18_imagenet/best.pt) | 70.70% | 48.3% | 45.6% | [1 / 25](combined74/resnet18_imagenet/metrics.csv) |
| 5 | [bc_wide_hue](combined74/bc_wide_hue/best.pt) | 69.99% | 43.8% | 40.2% | [14 / 25](combined74/bc_wide_hue/metrics.csv) |
| 6 | [bc_standard](combined74/bc_standard/best.pt) | 69.86% | 56.8% | 27.0% | [13 / 25](combined74/bc_standard/metrics.csv) |
| 7 | [bc_pole_camera](combined74/bc_pole_camera/best.pt) | 69.45% | 48.0% | 42.5% | [11 / 25](combined74/bc_pole_camera/metrics.csv) |
| 8 | [flow_standard](combined74/flow_standard/best.pt) | 69.38% | 32.3% | 15.8% | [17 / 25](combined74/flow_standard/metrics.csv) |
| 9 | [spatial_pole_camera_25](combined74/spatial_pole_camera_25/best.pt) | 69.08% | 36.2% | 25.4% | [5 / 25](combined74/spatial_pole_camera_25/metrics.csv) |
| 10 | [spatial_pole_camera_50](combined74/spatial_pole_camera_50/best.pt) | 69.08% | 36.2% | 25.4% | [5 / 50](combined74/spatial_pole_camera_50/metrics.csv) |
| 11 | [bc_no_aug](combined74/bc_no_aug/best.pt) | 66.66% | 38.2% | 16.0% | [4 / 25](combined74/bc_no_aug/metrics.csv) |
| 12 | [flow_pole_camera](combined74/flow_pole_camera/best.pt) | 66.15% | 17.3% | 13.2% | [8 / 25](combined74/flow_pole_camera/metrics.csv) |

Each row uses the checkpoint with the lowest validation loss for that budget. The 25- and 50-epoch spatial runs selected identical weights at epoch 5. For the compact classifier, an independent 50-epoch run selected epoch 22. Its 25-epoch snapshot chose the same weights. Flow improved from 65.6% at its 25-epoch snapshot to 71.7% at epoch 37. The snapshots share the same training trajectory within each pair.

The compact classifier, spatial variant and pretrained ResNet-18 scored 73.3%, 69.1% and 70.7% on the matched pole-camera comparison. ResNet-18 used a smaller learning rate and reached minimum validation loss at epoch 1. With ten validation flights and a single seed, these results describe this split. The comparison includes uncertainty intervals from resampling whole flights. [Performance by source, condition, model and budget](../results/combined74.json)

### Combined test flights

The original eleven configurations determined the selection before the test run. The later `bc_no_aug` control appears in the validation table only. The compact classifier led both clean agreement and worst-condition turn agreement. The table shows the selected discrete and flow checkpoints on 15 reserved flights (4,889 frames). The three new test flights contribute 751 frames.

| Model | Exact | Correct turn | False turns on straight frames | Exact on three new flights |
|---|---:|---:|---:|---:|
| bc_pole_camera_50 | 69.2% | 45.8% | 10.6% | 76.6% |
| flow_pole_camera_50 | 69.5% | 32.9% | 4.6% | 78.4% |
| always_forward | 62.1% | 0.0% | 0.0% | 71.4% |

Course completion and obstacle clearance require supervised flight evaluation. [Deployment and controls](../docs/DEPLOYMENT.md) · [Combined dataset](../data/README.md#combined-74-flight-dataset) · [Augmentation comparison](../docs/POLICIES.md#augmentation-results)

### Personal flights

17 training flights. Validation uses personal trials 11, 15, 18 and 20 (1,127 frames).

| Rank | Checkpoint | Clean exact | Epoch | Training or export |
|---:|---|---:|---:|---|
| 1 | [wide_hue](discrete/wide_hue/best.pt) | [78.79%](discrete/wide_hue/metrics.csv) | 21 | Personal ablation with wider full-image hue shifts. |
| 2 | [standard](discrete/standard/best.pt) | [77.64%](discrete/standard/metrics.csv) | 15 | Personal baseline with standard geometry and color augmentation. |
| 3 | [pole_mixed](discrete/pole_mixed/best.pt) | [77.11%](discrete/pole_mixed/metrics.csv) | 18 | Personal ablation that recolors different poles independently. |
| 4 | [pole_camera](discrete/pole_camera/best.pt) | [77.02%](discrete/pole_camera/metrics.csv) | 24 | Winner of the original four-profile personal robustness comparison. Pole recoloring and camera effects. |
| 5 | [pole_color](discrete/pole_color/best.pt) | [76.66%](discrete/pole_color/metrics.csv) | 21 | Personal augmentation ablation with pole recoloring. |
| 6 | [seed1_standard](discrete/seed1_standard/best.pt) | [74.98%](discrete/seed1_standard/metrics.csv) | 20 | Second initialization of the standard baseline on the original split. |
| 7 | [seed1_pole_camera](discrete/seed1_pole_camera/best.pt) | [74.89%](discrete/seed1_pole_camera/metrics.csv) | 22 | Second initialization of the pole-and-camera recipe on the original split. |
| 8 | [flow_pole_camera](flow/flow_pole_camera/best.pt) | [74.80%](flow/flow_pole_camera/metrics.csv) | 24 | Flow with pole recoloring and camera effects. Stronger of the two flow models on worst-condition personal turn agreement. |
| 9 | [flow_standard](flow/flow_standard/best.pt) | [73.38%](flow/flow_standard/metrics.csv) | 23 | Flow baseline with standard augmentation. Stronger of the two flow models on staff turn agreement. |
| 10 | [no_aug](discrete/no_aug/best.pt) | [71.52%](discrete/no_aug/metrics.csv) | 5 | Personal baseline without training augmentation. |

### Blue-only personal flights

10 blue-course training flights. Validation uses blue-course trials 3 and 11 (596 frames). The nine pink/red flights belong to a separate transfer evaluation.

| Rank | Checkpoint | Clean exact | Epoch | Training or export |
|---:|---|---:|---:|---|
| 1 | [blue_pole_camera](discrete/blue_pole_camera/best.pt) | [67.11%](discrete/blue_pole_camera/metrics.csv) | 16 | Blue-course training only, with pole and camera effects. Used to test transfer to nine pink/red flights. |
| 2 | [blue_standard](discrete/blue_standard/best.pt) | [63.76%](discrete/blue_standard/metrics.csv) | 16 | Blue-course training only, with standard augmentation. Paired control for the pink/red transfer experiment. |

### Joint personal and staff flights

39 training flights. Validation uses two personal flights and six staff flights (2,488 frames). The eight trials use the joint dataset’s numbering. [Flight split](../manifests/joint/split.json)

| Rank | Checkpoint | Clean exact | Epoch | Training or export |
|---:|---|---:|---:|---|
| 1 | [source_balanced](discrete/source_balanced/best.pt) | [73.51%](discrete/source_balanced/metrics.csv) | 22 | Joint training with equal expected sampling mass per source and per flight within each source. |
| 2 | [spatial_mirror](discrete/spatial_mirror/best.pt) | [71.50%](../results/joint_selection.json) | 10 | Joint validation winner. Averages the spatial classifier on the original and reflected image, maps steering back, and uses the personal goal distance. |
| 3 | [spatial](discrete/spatial/best.pt) | [70.86%](discrete/spatial/metrics.csv) | 10 | Joint turn-weighted classifier with a finer spatial grid. Sole member of the mirrored export. |
| 4 | [joint](discrete/joint/best.pt) | [69.57%](discrete/joint/metrics.csv) | 7 | Unweighted baseline trained on personal and staff flights. |
| 5 | [weighted](discrete/weighted/best.pt) | [68.25%](discrete/weighted/metrics.csv) | 13 | Joint training with extra weight on underrepresented steering directions. |

## Robustness across camera conditions

The six views are the original image, red poles, green poles, dim exposure, blur, and red poles with dim exposure. A model can match many straight commands and still miss turns. The original selection experiments therefore used additional steering metrics.

- **Personal discrete classifiers.** Among the four augmentation profiles in the original comparison, the lowest correct-turn score across the six views ranked **pole_camera** first (70.9%), followed by **wide_hue** (68.0%), **pole_color** (65.6%) and **standard** (62.0%). All four met the clean-agreement eligibility threshold. [Personal selection report](../results/personal_selection.json)
- **Personal flow policies.** By the same lowest-condition turn measure, **flow_pole_camera** scored **57.3%** and **flow_standard** scored **49.1%**. On the original images, their turn scores were 63.1% and 64.2%, respectively. The report labels the standard flow run `flow_aug`. [Flow validation report](../results/flow_appearance.json)
- **Joint classifiers.** **spatial_mirror** won among ten validation candidates at **70.3%**. For each condition the score averages recall across left, straight and right within each source, then weights personal and staff sources equally. Selection uses the lowest condition score subject to clean-agreement and inference-cost criteria. [Joint selection report](../results/joint_selection.json) · [Selection rules](../results/joint_protocol.json)

The twelve-flight follow-up assessed the selected joint export separately. On its four personal flights, correct turn direction was 78.7% for spatial_mirror and 72.7% for pole_camera. On its eight staff flights the corresponding scores were 25.4% and 28.9%. The original pole_camera run had used the four personal flights for validation. [Follow-up comparison](../results/joint_comparison.json)

The mirrored export stores a 2.71 m goal. The four underlying joint training checkpoints store 2.96 m. Confirm the course distance before deployment.

The [machine-readable catalog](catalog.json) lists each original run path, complete flight split, training recipe, action vocabulary, crop, goal distance and SHA-256. Each trained model has its epoch-by-epoch metrics next to its weights. The mirrored export references its member by SHA-256. Three earlier runs using the preliminary frame audit were superseded by their reviewed counterparts.

[Training and evaluation](../docs/TRAINING.md) · [Deployment](../docs/DEPLOYMENT.md)
