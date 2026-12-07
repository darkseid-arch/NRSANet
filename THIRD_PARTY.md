# Dependencies and Acknowledgements

The implementation follows the supplied NRSANet article and the published PVT v1 architectural specification. No external model source files or pretrained weights are bundled. `nrsanet/backbone.py` implements the required PVT architecture locally; its checkpoint loader expects matching PVT v1 tensors. Upstream weights and datasets retain their own terms.

| Project | Role | Upstream |
| --- | --- | --- |
| PyTorch | Neural networks, attention, FFT, optimization and checkpoints | https://pytorch.org/ |
| TorchVision | Paired spatial transformations | https://github.com/pytorch/vision |
| NumPy | Arrays, procedural fields and statistics | https://numpy.org/ |
| SciPy | Gaussian derivatives, nearest-core regions and probability utilities | https://scipy.org/ |
| scikit-learn | Gaussian mixture estimation | https://scikit-learn.org/ |
| Pillow | Image I/O, color visualization and preview rendering | https://python-pillow.github.io/ |
| pytest | Automated verification | https://pytest.org/ |
| PVT | Hierarchical spatial-reduction Transformer architecture reference | https://github.com/whai362/PVT |

Dependencies are installed separately. Consult each upstream project for its license and attribution requirements. Dataset access, label maps and pretrained encoder redistribution are outside this source package. The synthetic demo images are generated procedurally by `nrsanet/synthetic.py`.
