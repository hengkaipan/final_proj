# Crazyflie imitation learning

A camera-only policy for the Princeton MAE 345 indoor obstacle course. The Mac receives video from the Skydroid, predicts a velocity command at a target 20 Hz, and sends it to the Crazyflie through the Crazyradio. The collection console, data audit, training, evaluation, tests and trained weights are included.

## New on December 18 · Five ResNet-18 checkpoints

The [five new policies](checkpoints/README.md#new-97-flight-replay-ranking) use all **97 flights** and 28,460 audited frames. Each fine-tunes an ImageNet-pretrained ResNet-18. The runs vary pole colors, steering weights, learning rate and training length. They use the same eight commands as the 74-flight models.

The [replay ranking](checkpoints/README.md#new-97-flight-replay-ranking) compares predictions on the training flights. The [validation rankings](checkpoints/README.md#validation-rankings) cover earlier models with separate validation flights. No independent flight scores are available for the new models yet.

The default remains [bc_all74](checkpoints/combined74/bc_all74/final.pt). Pass `--checkpoint` explicitly to run a new model.

## First replay

On a Mac with Conda installed, clone the project and replay the included 24-frame excerpt from personal trial 11. This uses the live policy's crop, color conversion, and prediction code and works without hardware.

```sh
git clone https://github.com/hengkaipan/final_proj.git
cd final_proj
conda create -y -n crazyflie-il -c conda-forge python=3.11 pip tk libusb
conda activate crazyflie-il
python -m pip install -c constraints-macos.txt -e .
MODEL=resnet18_mixed_slow_all97
CHECKPOINT="checkpoints/combined97/$MODEL/final.pt"
crazyflie-policy --checkpoint "$CHECKPOINT" --trial examples/replay
```

To switch models, replace `MODEL` with any name from the [new table](checkpoints/README.md#new-97-flight-replay-ranking) and rerun the last three lines. The example checks installation and inference. For live operation, follow the [receiver check, ground preview and supervised flight steps](docs/DEPLOYMENT.md#connect-and-identify-the-receiver) in the same terminal.

## Earlier validation results

On the ten-flight combined validation split, the compact classifier ranked first with **73.3%** exact command agreement and **58.8%** correct turn direction. The best flow run scored **71.7%** and **40.6%**, respectively. These scores belong to the development models trained on 49 flights. [Rankings by split and held-out results](checkpoints/README.md#validation-rankings) · [Augmentation results](docs/POLICIES.md#augmentation-results)

## Where to go

| Task | Start here |
|---|---|
| Connect the hardware, preview predictions, fly, land or return | [Deployment guide](docs/DEPLOYMENT.md) |
| Compare validation scores and trace each checkpoint’s origin | [Checkpoint guide](checkpoints/README.md) · [Machine-readable catalog](checkpoints/catalog.json) |
| Understand the camera encoder, velocity commands, flow matching, and color augmentation | [Models and augmentation](docs/POLICIES.md) |
| Restore the recordings, interpret the log fields, or check which frames were excluded | [Data format and cleaning](data/README.md) |
| Fly a demonstration and record it | [Collection workflow](docs/TRAINING.md#collect-and-audit-new-demonstrations) |
| Reproduce the five new policies or their scores | [97-flight training and replay](docs/TRAINING.md#97-flight-training-and-replay) |
| Train a new policy or reproduce an older checkpoint | [Training guide](docs/TRAINING.md#refit-an-archived-recipe) |
| Evaluate a trained model against recorded pilots | [Offline evaluation](docs/TRAINING.md#evaluate-on-recorded-flights) |
| Inspect the implementation or run the offline tests | [Python package](crazyflie_il/) · [Tests](tests/) |

A clone includes all 40 checkpoints, their training recipes, and the replay example. To train, collect your own flights or restore the separately distributed team archives. Princeton course members can also download the 38 staff flights. [Dataset instructions](data/README.md)

The course starter code is from Princeton Introduction to Robotics, Fall 2026, revision `285cee57535aa8cedfc8966e4f39ffcd5e5dd529`. The team’s additions cover recording controls, frame audits, the discrete and flow policies, training experiments and policy deployment. [Upstream repository](https://github.com/Princeton-Introduction-to-Robotics/F2026) · [License](LICENSE)
