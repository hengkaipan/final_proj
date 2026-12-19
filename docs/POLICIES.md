# Models and augmentation

Each policy imitates the pilot's velocity command from **one forward-facing camera frame**. The training target is the command saved with that image. State estimates help clean the recordings and let the flight runner detect the goal. The neural network receives only the image. [Policy implementations](../crazyflie_il/policy.py) · [Flight runner](../crazyflie_il/run_policy.py)

## Input and output

The live runner takes a 640 × 480 BGR frame, removes the checkpoint's top crop, converts to RGB, resizes to 144 × 256 (height × width) and applies ImageNet channel normalization. The data loader applies only the additional crop needed to bring recorded JPEGs to the same top boundary. This keeps the camera overlay out of training and avoids cropping a saved frame twice. [Preprocessing](../crazyflie_il/dataloader.py)

The pole_camera checkpoint can hover, move left or right, fly forward, or fly diagonally forward-left or forward-right. Each active horizontal component is 0.20 m/s. For example, selecting forward-right sends `[0.2, -0.2, 0, 0]`. The vocabulary is learned from the audited training commands and their horizontal reflections. The checkpoint stores its action table in output-index order. Height control, the forward-distance stopping rule and landing are handled by the flight runner and onboard controller. [Checkpoint catalog](../checkpoints/catalog.json)

## Discrete behavior cloning

`CameraPolicy` uses four 5 × 5 convolutions with stride 2 and 16, 32, 48 and 64 channels. Each convolution is followed by GroupNorm and ReLU. Adaptive average pooling keeps a 3 × 4 grid so the model can distinguish a pole on the left from one on the right. A 96-unit hidden layer feeds one logit per command. Training minimizes cross-entropy on the pilot's command. At deployment the highest-scoring command is sent.

The `spatial` variant keeps a 4 × 8 grid. Two joint-training experiments give rarer lateral directions more weight using inverse-square-root frequency. The `source_balanced` run instead gives personal and staff data equal expected sampling weight, then weights flights equally within each source. The `spatial_mirror` export runs the spatial classifier on the original and horizontally flipped image, maps the reflected lateral and yaw commands back, and averages their probabilities. [Training code](../crazyflie_il/train_policy.py) · [Joint comparison](../results/joint_comparison.json)

## Conditional flow matching

`FlowPolicy` uses the same 96-value image embedding. In these recordings the varying command axes are forward and lateral velocity. During training, it scales each varying axis by its maximum absolute training command, draws Gaussian noise and a random time between zero and one, and interpolates between the noise and the pilot command. A two-hidden-layer network with 128 units per layer learns the velocity along that interpolation using mean squared error.

At inference, 32 fixed Gaussian starting points each take eight Euler steps through the learned field. Each endpoint votes for nearby commands in the saved action table. The policy averages those votes and selects the highest-scoring command. The fixed starting points make replay deterministic. On a development split, the trainer selects both discrete and flow checkpoints by validation command negative log likelihood. Full-data fits save their final epoch. [Flow checkpoints](../checkpoints/README.md) · [Flow evaluation](../results/flow_appearance.json)

## Image augmentation

The training loader samples transforms online. With augmentation enabled, it horizontally mirrors an image with 50% probability and reverses the lateral velocity and yaw-rate labels together. All five profiles apply a small affine transform (up to 3° rotation, 5% horizontal and 8% vertical translation, and scale 0.95–1.08) plus brightness, contrast and saturation jitter of 0.3. The profiles differ in how they change obstacle color and camera appearance.

| Training option | Appearance changes |
|---|---|
| `--no-augment` | Deterministic crop, resize and normalization only. |
| `--augmentation standard` | Whole-image hue jitter up to 0.05 of a color-wheel turn. |
| `--augmentation wide_hue` | Expands that hue range to 0.5 of a turn to test full-scene color shifts. |
| `--augmentation pole_color` | Adds a 65% chance of recoloring candidate pole pixels to one random hue while retaining their saturation and brightness. |
| `--augmentation pole_camera` | Adds pole recoloring plus independently sampled exposure changes (45%, gamma 0.65–1.65), 5 × 5 Gaussian blur (20%) and grayscale (15%). Used by the pole_camera classifier and flow_pole_camera model. |
| `--augmentation pole_mixed` | Uses the pole-and-camera recipe. On half of recoloring attempts it assigns separate hues to horizontally separated groups of pole pixels. |

Pole recoloring uses an HSV and shape heuristic to find tall colored regions. The normal validation and deployment transforms are deterministic. The optional appearance evaluation compares each held-out image with fixed red-pole, green-pole, dim, blurred, and red-plus-dim versions of that same image. This tests sensitivity to a controlled image change. Actual clearance and course completion require a supervised flight. [Augmentation implementation](../crazyflie_il/camera_augmentation.py) · [Evaluation commands](TRAINING.md#evaluate-on-recorded-flights)

## ResNet-18 encoder

The [five new 97-flight classifiers](../checkpoints/README.md#new-97-flight-replay-ranking), the [development model](../checkpoints/combined74/resnet18_imagenet/best.pt) and the two [74-flight ResNets](../checkpoints/README.md#all-74-flights) all started from torchvision’s `ResNet18_Weights.IMAGENET1K_V1`. The compact classifier and flow policies use the four-layer project encoder.

The five new models have 11,184,712 parameters each. The one-epoch runs use AdamW at 0.0003 and the two-epoch runs use 0.0001. Both settings use seed 0 and batches of 64. The `balanced` variants weight the command loss by the inverse square root of the frequency of left, straight and right commands after accounting for reflection. Sampling stays uniform. Because training length and learning rate changed together, the replay scores cannot isolate their individual effects.

Train with `--policy resnet18` to fine-tune the entire residual encoder from torchvision’s ImageNet-1K weights. The model uses the project’s 144 × 256 camera view and ImageNet RGB normalization. A 1 × 2 pooling grid preserves left and right image features for a linear command classifier. Saved checkpoints contain the full network and load offline through the usual replay and deployment commands. [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## Augmentation results

The [74-flight checkpoints](../checkpoints/README.md#all-74-flights) include a `pole_camera` and a `pole_mixed` version of each architecture. The [97-flight replay report](../results/combined97.json) records the five new ResNets under original colors, simulated red poles, mixed poles and dim light. These are in-sample sensitivity checks.

For the development comparison, we tested four augmentation profiles and a later unaugmented control on the same compact classifier with 49 training flights, ten validation flights, seed 0, batch size 64, AdamW at 0.001 and a 25-epoch budget. Each row uses the epoch with the lowest validation command loss. Worst turn is the lowest turn-direction agreement across clean, red, green, dim, blurred and red-plus-dim views.

| Profile | Clean exact | Clean turn | Red-pole turn | Worst turn |
|---|---:|---:|---:|---:|
| No augmentation | 66.7% | 38.2% | 36.6% | 16.0% |
| Standard | 69.9% | 56.8% | 42.5% | 27.0% |
| Wide hue | 70.0% | 43.8% | 42.2% | 40.2% |
| Pole and camera | 69.5% | 48.0% | 45.9% | 42.5% |
| Mixed poles and camera | 71.3% | 51.8% | 53.7% | 46.7% |

Compared with the unaugmented control, the pole-and-camera profile raised clean agreement from 66.7% to 69.5% and worst-condition turn agreement from 16.0% to 42.5%. Standard augmentation had the highest clean turn score in this set. Mixed poles gave the highest worst-condition turn agreement. In a separate run using the pole-camera profile, the compact model selected epoch 22 and scored 73.3% clean exact and 56.2% worst turn. Run-to-run variation makes the size of the benefit uncertain. The synthetic conditions estimate color sensitivity. The original 25-epoch flow comparison favored standard augmentation on both clean exact agreement and worst-condition turns. [All conditions and sources](../results/combined74.json)
