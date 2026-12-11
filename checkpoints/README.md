# Checkpoint guide

## Validation rankings

Rank is by **clean exact-command agreement** within each flight split. A frame counts as correct when all four predicted command components match the pilot’s command on the original image. The denominator is the number of audited validation frames. Each trained run contributes its saved minimum-validation-loss epoch. The mirrored export inherits its member’s epoch.

Each checkpoint name links to its weights. Each score links to the training metrics or, for the mirrored export, the validation report used to compute it.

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
