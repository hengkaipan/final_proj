# Crazyflie imitation learning

A camera-only policy for the Princeton MAE 345 indoor obstacle course. The Mac receives video from the Skydroid, predicts a velocity command at a target 20 Hz, and sends it to the Crazyflie through the Crazyradio. The collection console, data audit, training, evaluation, tests and trained weights are included.

**Start with the discrete pole-and-camera classifier for the first supervised course evaluation.** It matched the pilot’s lateral direction on 72.7% of personal turn frames and steered on 7.8% of personal straight frames. The joint spatial model scored 78.7% and 17.0%, respectively. Both recognized 9 of 14 sustained turns within 250 ms. These are replay results on four personal flights used for validation by the original classifier. Closed-loop obstacle clearance and course completion remain unmeasured. [Recommended weights](checkpoints/discrete/pole_camera/best.pt) · [Comparison across personal and staff flights](results/heldout_comparison.png)

## First replay

On a Mac with Conda installed, clone the project and replay the included 24-frame excerpt from personal trial 11. This uses the live policy's crop, color conversion, and prediction code and works without hardware.

```sh
git clone https://github.com/hengkaipan/final_proj.git
cd final_proj
conda create -y -n crazyflie-il -c conda-forge python=3.11 pip tk libusb
conda activate crazyflie-il
python -m pip install -c constraints-macos.txt -e .
crazyflie-policy --checkpoint checkpoints/discrete/pole_camera/best.pt --trial examples/replay
```

## Where to go

| Task | Start here |
|---|---|
| Connect the hardware, preview predictions, fly, land or return | [Deployment guide](docs/DEPLOYMENT.md) |
| Choose a discrete or flow checkpoint and trace its origin | [Checkpoint guide](checkpoints/README.md) · [Machine-readable catalog](checkpoints/catalog.json) |
| Understand the camera encoder, velocity commands, flow matching, and color augmentation | [Models and augmentation](docs/POLICIES.md) |
| Restore the recordings, interpret the log fields, or check which frames were excluded | [Data format and cleaning](data/README.md) |
| Fly a demonstration and record it | [Collection workflow](docs/TRAINING.md#collect-and-audit-new-demonstrations) |
| Train a new policy or reproduce a checkpoint | [Training guide](docs/TRAINING.md#refit-an-archived-recipe) |
| Evaluate a trained model against recorded pilots | [Offline evaluation](docs/TRAINING.md#evaluate-on-recorded-flights) |
| Inspect the implementation or run the offline tests | [Python package](crazyflie_il/) · [Tests](tests/) |

A clone includes all 17 checkpoints, their training recipes, and the replay example. To train, collect your own flights or restore the separately distributed team archive. Princeton course members can also download the 38 staff flights. [Dataset instructions](data/README.md)

The course starter code is from Princeton Introduction to Robotics, Fall 2026, revision `285cee57535aa8cedfc8966e4f39ffcd5e5dd529`. The team’s additions cover recording controls, frame audits, the discrete and flow policies, training experiments and policy deployment. [Upstream repository](https://github.com/Princeton-Introduction-to-Robotics/F2026) · [License](LICENSE)
