# Vision experiments

Install `pip install -e '.[vision]'` for the optional dataset and rendering dependencies.

Generate 16×16 images from four translated ground-truth shapes. The OR, additive and Poisson-amplitude modes save train, validation and test arrays, ground-truth codes, dictionaries and preprocessing fitted on training examples. Train a convolutional dictionary with the [count-model trainer](../counts/README.md).

```bash
python -m experiments.vision.generators.conv_boolean --dataset ConvSUM16 \
    --output data/vision/shapes
python -m experiments.vision.generators.captcha --help
python -m experiments.vision.rollout outputs/counts/shapes.pt data/vision/shapes/raw/x_vld.npy \
    --output outputs/counts/shape-trajectory.csv
python -m experiments.vision.responses outputs/counts/shapes.pt --shape 16 16 \
    --output outputs/counts/contrast-latency.npz
```

The CAPTCHA generator supports synthetic character strings, single-glyph rendering and affine, occlusion, blur, noise and warp distortions. The metadata records the alphabet, generator settings and split counts. For reproducible pixels with a fixed font and seed, select the glyph renderer. The third-party CAPTCHA renderer uses system randomness. The shape recovery utilities match decoder kernels to true shapes with Hungarian assignment and score inferred spatial codes against ground truth.

`datasets.load_natural(root, "vH16-wht")` reads DOVES patch arrays, and `"Kyoto16-wht"` selects Kyoto patches. `load_patches(path)` accepts a local numeric image array. Both hold out the end of each contiguous block. For full Kyoto images, provide a numeric `processed/kyoto.npz` with the two orientation groups under `(500,640)` and `(640,500)`. `load_standard` reads standard torchvision datasets such as MNIST, CIFAR and SVHN. All downloads are opt-in.

The grating assay varies contrast, orientation and spatial frequency. It carries inferred activity across stimulus frames, discards the burn-in cycles, then uses the first Fourier harmonic at each unit's preferred stimulus to compare phase, relative gain and latency.
