# Crazyflie imitation learning

A camera-only policy for the Princeton MAE 345 indoor obstacle course. The Mac receives video from the Skydroid, predicts a velocity command at a target 20 Hz, and sends it to the Crazyflie through the Crazyradio. The collection console, data audit, training, evaluation, tests and trained weights are included.

## Checkpoint validation rankings

The default policy is [bc_all74](checkpoints/combined74/bc_all74/final.pt). It uses all 74 demonstrations (22,251 retained frames). The [flow](checkpoints/combined74/flow_all74/final.pt) and [ImageNet-pretrained ResNet-18](checkpoints/combined74/resnet18_all74/final.pt) refits use the same data. Each architecture also has a [mixed-color checkpoint](checkpoints/README.md#all-74-flights) that varies pole colors within an image. All six fits need new flights for an independent score.

On the ten-flight combined validation split, the compact classifier ranked first with **73.3%** exact command agreement and **58.8%** correct turn direction. The best flow run scored **71.7%** and **40.6%**, respectively. These scores belong to the development models trained on 49 flights. [Rankings by split and held-out results](checkpoints/README.md#validation-rankings) · [Augmentation results](docs/POLICIES.md#augmentation-results)

## First replay

On a Mac with Conda installed, clone the project and replay the included 24-frame excerpt from personal trial 11. This uses the live policy's crop, color conversion, and prediction code and works without hardware.

```sh
git clone https://github.com/hengkaipan/final_proj.git
cd final_proj
conda create -y -n crazyflie-il -c conda-forge python=3.11 pip tk libusb
conda activate crazyflie-il
python -m pip install -c constraints-macos.txt -e .
crazyflie-policy --trial examples/replay
```

## Where to go

| Task | Start here |
|---|---|
| Connect the hardware, preview predictions, fly, land or return | [Deployment guide](docs/DEPLOYMENT.md) |
| Compare validation scores and trace each checkpoint’s origin | [Checkpoint guide](checkpoints/README.md) · [Machine-readable catalog](checkpoints/catalog.json) |
| Understand the camera encoder, velocity commands, flow matching, and color augmentation | [Models and augmentation](docs/POLICIES.md) |
| Restore the recordings, interpret the log fields, or check which frames were excluded | [Data format and cleaning](data/README.md) |
| Fly a demonstration and record it | [Collection workflow](docs/TRAINING.md#collect-and-audit-new-demonstrations) |
| Train a new policy or reproduce a checkpoint | [Training guide](docs/TRAINING.md#refit-an-archived-recipe) |
| Evaluate a trained model against recorded pilots | [Offline evaluation](docs/TRAINING.md#evaluate-on-recorded-flights) |
| Inspect the implementation or run the offline tests | [Python package](crazyflie_il/) · [Tests](tests/) |

A clone includes all 35 checkpoints, their training recipes, and the replay example. To train, collect your own flights or restore the separately distributed team archive. Princeton course members can also download the 38 staff flights. [Dataset instructions](data/README.md)

The course starter code is from Princeton Introduction to Robotics, Fall 2026, revision `285cee57535aa8cedfc8966e4f39ffcd5e5dd529`. The team’s additions cover recording controls, frame audits, the discrete and flow policies, training experiments and policy deployment. [Upstream repository](https://github.com/Princeton-Introduction-to-Robotics/F2026) · [License](LICENSE)
