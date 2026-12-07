# Interactive Demo

Download [demo.html](demo.html) and open it in a browser. It embeds all images and JavaScript and needs no server or network connection. GitHub's HTML file view shows source; use the downloaded file to interact.

## Controls

- **Number of looks:** selects actual precomputed predictions for Gamma speckle with L=1, 2, 4 or 8. Higher L has lower multiplicative variance.
- **Prediction opacity:** blends the model's class map over the corresponding input.
- **Ground truth:** shows or hides the synthetic reference mask.

The browser does not execute PyTorch. Generate fresh predictions and a loadable checkpoint with:

```bash
python -m pip install -r requirements.txt
python demo.py --steps 80 --size 64 --output artifacts/demo
```

The default runs entirely on CPU with two threads, no external weights and no datasets. Change `--threads`, `--steps` or `--size` as needed. Large sizes increase the cost of all-pairs attention. The prepared preview uses the default settings and random seed 19.

## What is computed

Six training examples use fixed synthetic reflectivity geometry and different speckle seeds at L=1/2/4/8. All parameters of the compact four-scale PVT model, SDAM, NBDM, AVEO, BCSA and prediction heads are trained with five-output hybrid loss. Training labels determine class templates once; held-out labels do not influence priors or inference. The held-out seed is 901. Input geometry is intentionally shared, so these results test a software workflow rather than spatial generalization.

Four inference cases use the trained model and saved training templates. Reference labels are used only to display ground truth and compute the reported synthetic confusion matrices. The preview is not copied from reference labels. Generated artifacts include:

```text
NRSANet_Demo.html        Offline interactive viewer
demo_preview.png        Three-panel static preview
demo.pt                 Compact model and inference calibration
summary.json            Settings, losses, runtime and synthetic metrics
looks_1/ ... looks_8/    Input, IDs, colors, overlay, confidence, probabilities,
                        reference mask and scattering-strength visualization
```

Reuse the checkpoint through the regular inference command:

```bash
python run.py predict --checkpoint artifacts/demo/demo.pt --image artifacts/demo/looks_4/input.png --size 64 --output outputs/demo_prediction
```

PNG export quantizes intensities to 8 bits; reloading a saved input may slightly change the prediction relative to the float input used to prepare the viewer. This compact synthetic checkpoint is not a real SAR model. FuSAR, PolSAR and WHU-OPT-SAR results require dataset-specific preparation and training. The root HTML/preview and `docs/demo_summary.json` are ready-to-view outputs; model checkpoints are intentionally not bundled with source.
