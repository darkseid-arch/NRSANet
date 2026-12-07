# Implementation Notes

This document maps the supplied NRSANet article to the executable code. The PDF is the method reference; the following numerical and routing decisions are specified so experiments using this package can report their actual setup. An archived training implementation, original splits and original trained weights were not supplied for comparison.

## Encoder and routing

`backbone.py` implements PVT v1: nonoverlapping 4x4 then 2x2 patch embeddings, spatial-reduction attention, learned interpolated positional embeddings and Transformer MLPs. The release selects PVT-small with channels `[64,128,320,512]`, depths `[3,4,6,3]`, heads `[1,2,5,8]` and reduction ratios `[8,4,2,1]`. The article identifies PVT but does not fix all variant details. `tiny` uses two blocks per stage; `demo` uses channels `[16,32,64,96]` and one block per stage. The latter still performs hierarchical Transformer attention.

All four features are projected to a shared width (64 in the paper configuration). Each scale has its own SDAM, NBDM, AVEO and BCSA. Within the SDAM, NBDM and BCSA rows, each later encoder scale receives the resized preceding scale's result as an addition. Each AVEO aligns and learns a weighted combination of all four NBDM outputs. Four BCSA outputs are resized to the finest encoder scale, concatenated and classified. Four auxiliary heads and the final head yield five supervised predictions. This is a concrete interpretation of the multiscale diagram; exact fusion widths, auxiliary-head placement and stage weights are not fixed in the PDF.

Inputs have three real-valued channels. ImageNet mean/std normalization is applied inside the encoder path; scattering statistics use calibrated unnormalized intensities. Convolutions outside BCSA use GroupNorm and ReLU. BCSA uses BatchNorm, falling back to running statistics for a single scalar per channel during tiny-model training. These normalization and activation details are release choices. No stochastic depth or attention dropout is enabled. Right/bottom padding permits image dimensions not divisible by the total stride.

## SDAM and scattering priors

The scattering enhancement description and Algorithms 1-2 motivate the following preprocessing in `scattering.py`:

1. Average the three calibrated intensity channels. Detect spatial Harris maxima and scale-normalized Laplacian maxima at Gaussian scales 1, 2 and 3. Use Harris coefficient 0.05, a relative response threshold 0.01 and at most 384 points.
2. Build a radius graph in normalized image coordinates (`epsilon=0.08`, `min_points=3`, including self). Connect only core points into components, following Algorithm 2; noncore points remain unassigned. Dense region membership is obtained by nearest-core assignment. The dense region construction is an explicit release choice.
3. Fit diagonal one-dimensional intensity GMMs. Default component count is 2, with covariance regularization `1e-4`, fixed initialization seed 0 and deterministic subsampling capped at 4096 values. A constant region uses a regularized single Gaussian.
4. Fit one class template from labeled **training** intensities. For each prediction image, compute per-pixel template likelihoods and region-to-template KL similarities. Mixture KL uses numerical integration on a normalized 256-bin intensity grid in `[0,1]`. Blend pixel likelihood and region softmax-negative-KL probabilities equally. Images without core regions use pixel likelihoods; a missing template set uses uniform class probabilities for software checks only.

Equation (8) includes second-derivative terms inside a tensor also described as a conventional Harris structure tensor. This implementation uses the conventional gradient-product tensor and performs Laplacian scale selection separately. The PDF does not supply detection scales, clustering thresholds, mixture order, template-building data, region boundaries or a usable KL threshold. They are specified above rather than inferred as recovered experimental settings. Text saying that low KL indicates different classes conflicts with distribution similarity; this code uses continuous negative-KL similarity and does not implement that reversed threshold statement.

Priors consist of scattering strength plus K class probabilities. They are computed from the input image outside autograd and resized to each feature scale. The method text also describes detecting scattering information on feature maps; this release instead fixes the physical intensity domain for reproducible GMM calibration. Detector/GMM operations are not learned or differentiated through the encoder. This distinction is material when comparing architectures.

In `SDAM`, average and maximum spatial pooling share a channel MLP, whose sigmoid gate is multiplied by a learned projection of class scattering probabilities. A 7x7 convolution of channel-mean/max features produces spatial logits; scattering strength multiplies those logits **before** sigmoid. The output combines scattering-weighted input and channel/spatial-refined features. This follows the dynamic channel/spatial structure of Eqs. (11)-(19), with explicit residual routing in the source.

Only training calibration reads labels to derive templates and class counts. Augmented training examples regenerate priors from the transformed image. Validation/prediction use the stored templates and their own input image, never the current reference mask. All classes must be represented during calibration. The training manifest SHA-256 is checked when training starts; resume additionally checks configuration, validation and statistics signatures. Hashes identify manifest files, not the contents of every referenced image.

## NBDM

`NBDM.difference` implements local variance, exponential noise inhibition, semantic cosine-weighted neighbor differences and learned propagation. Defaults follow the reported sensitivity settings: noise alpha 0.5, beta 5, and SDAM reduction ratio 16.

Release choices include a 3x3 variance window averaged across channels, a learned 1x1 context transform, nonnegative cosine similarities, softmax-normalized per-channel 3x3 kernels, and a sigmoid time step initialized from -2. The noise multiplier is `exp(-beta*N) * clamp(1-alpha*N,0,1)` at each neighbor. One propagation step is used by default. These constraints stabilize the discrete update; the article leaves its numerical discretization and kernel constraints open.

The propagated field, original field, their difference and pooled scale-2/scale-4 fields are concatenated and fused. Returned noise maps describe feature variance, not calibrated speckle variance or a supervised boundary detector. A constant field has zero diffusion update; a dedicated test verifies this property.

## AVEO

The multiscale adaptive perception path uses three overlapping 3x3 convolutions, pooled scales 1/2/4, and learned offsets capped to two sampling-grid pixels. Bilinear `grid_sample` implements adaptive sampling. GAP followed by a linear softmax selects scale weights.

Multihead global attention includes every spatial key/value. Query chunks and training activation checkpointing reduce memory; a reference test verifies equivalence to the unchunked formula. Complexity remains quadratic in token count.

Adaptive local aggregation predicts normalized neighborhood kernels and mixes 3x3, 5x5 and 7x7 windows with a learned per-pixel softmax. This is a differentiable realization of the paper's adaptive local window idea, rather than a hard discrete window-size decision. A learned sigmoid blends global and local results. The attended field and three scale features are concatenated, globally pooled, added and fused. Scale factors, offset range, window choices and the precise fusion operator are explicit release choices.

## BCSA

The paper gives linear state recurrences with forward/reverse aggregation. `LinearSSM` realizes `h[t] = A*h[t-1] + B*x[t]`, `y[t] = C*h[t]`, with zero initial state. `A` is a stable learned diagonal `0.99*sigmoid(a)`; B and C are dense linear maps. Causal FFT convolution computes the same recurrence, including gradients, rather than substituting a convolutional feature block. Float32 FFTs are used for lower-precision input; float64 is retained for reference tests.

Rows and columns are each scanned forward and backward. Learned directional output projections combine the scans, then horizontal and vertical results are averaged. Diagonal transitions, state dimension 32, shared row/column parameters and axial traversal are choices because the article does not fix a state parameterization or image traversal order. This is a linear state-space implementation, not an implementation of selective Mamba.

Coordinate pooling and 1D channel reduction/expansion generate sigmoid gates. Equation (52) applies another sigmoid after their product, whereas Algorithm 4 lists just the product. The default `coordinate_outer_sigmoid=true` follows Eq. (52). Set it to false to use the algorithm's gate product.

## Loss and metrics

Eqs. (54)-(56) specify inverse-frequency weighted CE and Dice with a mixture coefficient. The release chooses loss alpha 0.5, equal mean supervision over the five outputs, normalized inverse training-pixel counts, CE normalization by valid-pixel weight sum and Dice averaged over classes present in the batch target. A `1e-6` denominator floor prevents division by zero. Label 255 is ignored; an entirely ignored target produces differentiable zero loss. No extra boundary loss is introduced.

Evaluation accumulates one confusion matrix over the entire split after restoring original spatial dimensions. OA is total correct / total valid. Per-class IoU is TP/(TP+FP+FN), and F1 is 2TP/(2TP+FP+FN). Zero-denominator classes are null and excluded from the associated macro average; a class absent from ground truth but predicted has score zero. Background is an ordinary class unless mapped to ignore before input. Metrics are stored as fractions.

## Training and dataset details

The paper states AdamW betas (0.9,0.999), weight decay 0.01, base learning rate 6e-5, polynomial power 0.9, warm-up 1500 iterations, clipping 1, AMP, 160k iterations and batch size 4. It also states cyclic bounds 1e-6 and 1e-4, without defining their composition with polynomial decay. `paper.json` chooses polynomial decay; `paper_cyclic.json` chooses triangular cycling. The cycle period of 4000, warm-up starting factor 0.001, polynomial floor 1e-6 and seed 42 are release settings. The nominal base rate controls warm-up in both configurations.

Training takes random crops when possible, otherwise resizes to the configured square. Random angle selection includes identity and the seven stated rotations, followed by independent horizontal/vertical flips. Image rotation is bilinear; masks use nearest neighbor and ignored borders. These online transforms do not reconstruct the article's fixed 17560-patch FuSAR augmentation set. Validation resizes whole inputs; evaluate/predict restore logits to source dimensions. Tiled prediction averages overlapping logits with full edge coverage.

Paper data splits, dataset-specific class IDs, polarimetric band conversion and exact pretrained weights are not recoverable from the PDF alone. Use explicit source-scene groups before patching, preserve official test sets, and record every radiometric transform. A four-band polarimetric product needs a declared three-channel selection or an external conversion; complex arrays are rejected to avoid silently discarding phase. The input converter neither clips out-of-range radiometry nor normalizes each image independently.

Checkpoints include iteration, optimizer, scaler, Python/NumPy/PyTorch RNG states, batch permutation/cursor and calibration. Resume equivalence has been tested on CPU at a saved iteration boundary; cross-device or cross-library bitwise equivalence is not promised. Real dataset training and CUDA AMP need separate validation.
