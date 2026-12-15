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

```sh
crazyflie-policy --trial examples/replay
crazyflie-policy --checkpoint checkpoints/combined74/flow_all74/final.pt --trial examples/replay
crazyflie-policy --checkpoint checkpoints/combined74/resnet18_all74/final.pt --trial examples/replay
```

The first command uses the default compact classifier, `checkpoints/combined74/bc_all74/final.pt`. Every command prints a command-agreement count and runtime. The example is a consecutive 24-frame excerpt for installation checks. For full-flight replay, replace `examples/replay` with a restored trial such as `data/personal/trial_11`. The six all-flight models emit commands from the recorded vocabulary, in the order forward, left, up (m/s), and yaw rate (deg/s).

For a mixed-color run, choose `bc_mixed_all74`, `flow_mixed_all74` or `resnet18_mixed_all74`. Pass the same checkpoint path for replay, preview and supervised flight.

```sh
crazyflie-policy --checkpoint checkpoints/combined74/bc_mixed_all74/final.pt --trial examples/replay
```

## Connect and identify the receiver

1. Plug the Skydroid USB video receiver and Crazyradio into separate USB connections on the Mac. Power the drone with its battery. The mounted camera transmits wirelessly to the Skydroid. The Crazyradio handles commands and telemetry.
2. Run `crazyflie-collect`. Choose **Refresh**, identify the Skydroid or USB2.0 PC CAMERA, and note its camera index. Enter the channel assigned to this drone and choose **Connect**. Keep the drone on the ground. Confirm a hand moving in front of its lens appears in the preview. If the receiver shows static, use its channel search to lock onto the transmitter.
3. Disconnect and close the collection window, QuickTime and any other camera preview before running the policy. macOS can change the camera index after reconnecting a device.

For a camera-only setup check in Jupyter, run `python -m pip install jupyterlab` in this environment, then `jupyter lab tools/camera_setup.ipynb`. The notebook identifies the receiver, displays live video and previews the 110-row crop. Shut down its kernel when finished. On macOS you can also start manual collection by double-clicking [Collect demos.command](../tools/Collect%20demos.command).

## Preview live commands

Replace `CAMERA_INDEX` with the identified integer and set `CHECKPOINT` to the file you replayed. Example commands below use this shell variable so the same selection carries over to the flight command.

```sh
CAMERA_INDEX=0  # replace with the verified receiver index
CHECKPOINT=checkpoints/combined74/bc_all74/final.pt
crazyflie-policy --checkpoint "$CHECKPOINT" --camera "$CAMERA_INDEX" --max-seconds 30
```

The preview prints predictions with the radio closed. The input is a raw 640 × 480 BGR receiver frame. The checkpoint supplies the top crop (110 rows for the all-flight weights), the resize (144 × 256), and the command table. For these weights the pilot used horizontal velocities up to 0.20 m/s per axis. All six full-data policies can also command backward diagonals. Check the live picture and verify the receiver responds to movement before takeoff. The image-loss heuristic can miss analog interference or flag an unusually dark scene.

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

The course describes two nominal flights, one lighting change and one obstacle-color change. Record the checkpoint filename, actual course length, condition, goal arrival, contacts, manual intervention and video interruptions for each flight. The runner ends the outbound leg using estimated forward displacement. Verify that the drone reached the end box visually. [Course instructions](https://github.com/Princeton-Introduction-to-Robotics/F2026/tree/main/FinalProject)
