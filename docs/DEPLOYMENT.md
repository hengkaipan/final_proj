# Deploy a trained policy

Start in the repository root. The deployment computer used for this project was an Apple Silicon Mac running Python 3.11. The course Crazyflie has a working onboard camera, flow deck, battery, matching radio configuration and course firmware.

## Install and verify

```sh
conda create -y -n crazyflie-il -c conda-forge python=3.11 pip tk libusb
conda activate crazyflie-il
python -m pip install -c constraints-macos.txt -e .
python -m pip check
shasum -a 256 -c checkpoints/SHA256SUMS
python -m unittest discover -s tests -q
```

With an existing project environment, activate it and run `python -m pip install -e .` from the checkout to register the commands. `python -m crazyflie_il.run_policy` also accepts the same arguments as `crazyflie-policy`.

Allow Camera access for the terminal or IDE in macOS System Settings → Privacy & Security. The desktop collection console uses focused key events. The separate terminal keyboard recorder uses global keys and may need Input Monitoring and Accessibility. Restart the app after granting access.

## Replay before connecting

For the [five new 97-flight ResNets](../checkpoints/README.md#new-97-flight-replay-ranking), choose a directory name from the ranking and set `MODEL` below. Run all three lines again whenever you switch models. The example uses the two-epoch mixed-color run. All five include the trained encoder and run offline.

```sh
MODEL=resnet18_mixed_slow_all97
CHECKPOINT="checkpoints/combined97/$MODEL/final.pt"
crazyflie-policy --checkpoint "$CHECKPOINT" --trial examples/replay
```

Check the printed path. The replay prints the number of matching commands and the time per frame on the included 24-frame excerpt. For full-flight replay, replace `examples/replay` with a restored trial such as `data/combined97/trial_75`. Keep the same terminal open for [ground preview](#preview-live-commands) and flight.

### Earlier checkpoints

Without `--checkpoint`, the runner still uses the compact classifier `checkpoints/combined74/bc_all74/final.pt`. To replay one of the older models, set `CHECKPOINT` to its path instead.

```sh
CHECKPOINT=checkpoints/combined74/flow_all74/final.pt
crazyflie-policy --checkpoint "$CHECKPOINT" --trial examples/replay
```

The [74-flight table](../checkpoints/README.md#all-74-flights) lists the older classifier, flow and ResNet-18 paths.

## Connect and identify the receiver

1. Plug the Skydroid USB video receiver and Crazyradio into separate USB connections on the Mac. Power the drone with its battery. The mounted camera transmits wirelessly to the Skydroid. The Crazyradio handles commands and telemetry.
2. Run `crazyflie-collect`. Choose **Refresh**, identify the Skydroid or USB2.0 PC CAMERA, and note its camera index. Enter the channel assigned to this drone and choose **Connect**. Keep the drone on the ground. Confirm a hand moving in front of its lens appears in the preview. If the receiver shows static, use its channel search to lock onto the transmitter.
3. Disconnect and close the collection window, QuickTime and any other camera preview before running the policy. macOS can change the camera index after reconnecting a device.

For a camera-only setup check in Jupyter, run `python -m pip install jupyterlab` in this environment, then `jupyter lab tools/camera_setup.ipynb`. The notebook identifies the receiver, displays live video and previews the 110-row crop. Shut down its kernel when finished. On macOS you can also start manual collection by double-clicking [Collect demos.command](../tools/Collect%20demos.command).

## Preview live commands

Use the same terminal and checkpoint as the replay. Enter the receiver index you identified. Check the printed model path and camera view before any flight.

```sh
printf 'Receiver camera index: '
read -r CAMERA_INDEX
crazyflie-policy --checkpoint "$CHECKPOINT" --camera "$CAMERA_INDEX" --max-seconds 30
```

The preview prints predictions with the radio closed in the order forward, left, up (m/s) and yaw rate (deg/s). Input is a raw 640 × 480 BGR receiver frame. The 74- and 97-flight refits crop 110 rows, resize to 144 × 256 and use the same eight commands. Horizontal velocities reach 0.20 m/s per axis, including backward diagonals. Vertical speed and yaw rate are zero. Confirm the receiver responds to movement before takeoff. The image-loss heuristic can miss analog interference or flag an unusually dark scene.

## Supervised flight and landing

Align the drone’s forward axis with the course from a flat start position. Measure the forward distance from the starting hover to the finish and confirm the assigned radio channel. In the same shell used for preview, set the two values when prompted.

```sh
printf 'Assigned radio channel: '
read -r RADIO_CHANNEL
printf 'Measured forward distance in metres: '
read -r GOAL_METRES
crazyflie-policy --checkpoint "$CHECKPOINT" --camera "$CAMERA_INDEX" \
  --group "$RADIO_CHANNEL" --goal-distance "$GOAL_METRES" --max-seconds 30 --fly
```

The runner displays the goal before arming and waits for **Enter**. It climbs to 0.5 m, settles for three seconds, then sends policy commands. It uses estimated forward displacement to determine arrival. The all-flight checkpoints store the training-set mean of 2.97 m. Supply the measured length for the current course. Estimator drift can affect both the goal and return position. [Bitcraze MotionCommander](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/api/cflib/positioning/motion_commander/)

**Press Ctrl-C in the flight terminal to request landing.** Keep the terminal focused. Landing requires a working radio link. The runner also requests landing at the flight time limit, when pose estimates go stale or become nonfinite, or if model inference fails. At the goal it lands by default.

**When video drops out during policy control**, the runner commands zero velocity and keeps reading from the receiver. Failed reads, lost-picture detections, repeated cropped images and predictions at least 0.5 seconds old trigger this hover request. The next usable image resumes policy control automatically. The original flight timer keeps running. Before takeoff the runner requires a usable frame. Hover can drift and a physical disconnect may require restarting the receiver after landing.

**Optional return.** For a practice round trip, append `--return-home` to the flight command. After goal arrival it retraces recorded estimator waypoints before landing. Drift affects the return position and the route must stay clear.

The desktop console is for manual demonstrations. Its **Land / L** button initiates descent. **Return to start + land / R** retraces the manual outbound path. **Cut motors / Esc** immediately stops the motors and can drop the drone. The autonomous policy runner uses the terminal controls above. [Collection and training](TRAINING.md)

## Evaluation record

The course describes two nominal flights, one lighting change and one obstacle-color change. Record the **full checkpoint path** (all five new files are named `final.pt`), actual course length, condition, goal arrival, contacts, manual intervention and video interruptions for each flight. The runner ends the outbound leg using estimated forward displacement. Verify that the drone reached the end box visually. [Course instructions](https://github.com/Princeton-Introduction-to-Robotics/F2026/tree/main/FinalProject)
