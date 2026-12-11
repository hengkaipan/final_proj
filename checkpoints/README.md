# Checkpoint guide

Use **pole_camera** for the first supervised course evaluation. Both flow checkpoints are experimental alternatives. Every weight file is a complete PyTorch checkpoint and runs through the same deployment command.

| Checkpoint | Training flights | Augmentation | Best epoch | Purpose |
|---|---|---|---:|---|
| [pole_camera](discrete/pole_camera/best.pt) | 17 personal | pole_camera | 24 | Recommended for the first supervised course evaluation. Pole recoloring and camera effects, trained on personal flights. |
| [standard](discrete/standard/best.pt) | 17 personal | standard | 15 | Personal baseline with standard geometry and color augmentation. |
| [no_aug](discrete/no_aug/best.pt) | 17 personal | none | 5 | Personal baseline without training augmentation. |
| [flow_standard](flow/flow_standard/best.pt) | 17 personal | standard | 23 | Flow baseline with standard augmentation. Stronger of the two flow models on staff turn agreement. |
| [flow_pole_camera](flow/flow_pole_camera/best.pt) | 17 personal | pole_camera | 24 | Flow with pole recoloring and camera effects. Stronger of the two flow models on worst-condition personal turn agreement. |
| [spatial_mirror](discrete/spatial_mirror/best.pt) | 39 joint | pole_camera (inherited) | 10 | Joint validation winner. Averages the spatial classifier on the original and reflected image, maps steering back, and uses the personal goal distance. |
| [joint](discrete/joint/best.pt) | 39 joint | pole_camera | 7 | Unweighted baseline trained on personal and staff flights. |
| [weighted](discrete/weighted/best.pt) | 39 joint | pole_camera | 13 | Joint training with extra weight on underrepresented steering directions. |
| [spatial](discrete/spatial/best.pt) | 39 joint | pole_camera | 10 | Joint turn-weighted classifier with a finer spatial grid. Sole member of the mirrored export. |
| [source_balanced](discrete/source_balanced/best.pt) | 39 joint | pole_camera | 22 | Joint training with equal expected sampling mass per source and per flight within each source. |
| [pole_color](discrete/pole_color/best.pt) | 17 personal | pole_color | 21 | Personal augmentation ablation with pole recoloring. |
| [pole_mixed](discrete/pole_mixed/best.pt) | 17 personal | pole_mixed | 18 | Personal ablation that recolors different poles independently. |
| [wide_hue](discrete/wide_hue/best.pt) | 17 personal | wide_hue | 21 | Personal ablation with wider full-image hue shifts. |
| [seed1_pole_camera](discrete/seed1_pole_camera/best.pt) | 17 personal | pole_camera | 22 | Second initialization of the recommended recipe on the original split. |
| [seed1_standard](discrete/seed1_standard/best.pt) | 17 personal | standard | 20 | Second initialization of the standard baseline on the original split. |
| [blue_pole_camera](discrete/blue_pole_camera/best.pt) | 10 personal | pole_camera | 16 | Blue-course training only, with pole and camera effects. Used to test transfer to nine pink/red flights. |
| [blue_standard](discrete/blue_standard/best.pt) | 10 personal | standard | 16 | Blue-course training only, with standard augmentation. Paired control for the pink/red transfer experiment. |

Personal runs use 17 training flights and four validation flights unless labeled blue-only (10 train, two validation). Joint runs use 39 personal and staff flights and eight validation flights. The spatial_mirror export inherits epoch 10 from spatial. Its saved goal is 2.71 m. The four underlying joint training checkpoints store the joint training mean of 2.96 m. Verify the distance for the actual course.

The [machine-readable catalog](catalog.json) lists each original run path, complete flight split, training recipe, action vocabulary, crop, goal distance and SHA-256. Each trained model has its epoch-by-epoch metrics next to its weights. The mirrored export references its member by SHA-256. Three earlier runs using the preliminary frame audit were superseded by their reviewed counterparts.

[Training and evaluation](../docs/TRAINING.md) · [Deployment](../docs/DEPLOYMENT.md)
