# Intriguing Properties of Neural Networks: review and adversarial-example demo

Final project for a Computer Vision course: a review of the paper *Intriguing properties of neural
networks* (Szegedy et al., 2014), with a reimplementation of its adversarial-example attack, applied to
a pretrained AlexNet and to my own photos.

**Paper:** Christian Szegedy, Wojciech Zaremba, Ilya Sutskever, Joan Bruna, Dumitru Erhan, Ian Goodfellow,
Rob Fergus. *Intriguing properties of neural networks.* ICLR 2014. [arXiv:1312.6199](https://arxiv.org/abs/1312.6199)

## Contents

| File | What it is |
|---|---|
| [Intriguing_Properties_lecture3.pdf](Intriguing_Properties_lecture3.pdf) | The presentation: the paper's two parts (what single neurons mean; adversarial examples) and my demo |
| [Intriguing_Properties_lecture3.pptx](Intriguing_Properties_lecture3.pptx) | The same presentation as an editable PowerPoint file |
| [adversarial_alexnet.py](adversarial_alexnet.py) | The attack from section 4.1 of the paper, on pretrained AlexNet |
| [adversarial_alexnet_colab.ipynb](adversarial_alexnet_colab.ipynb) | The same script as a Google Colab notebook (GPU), with the outputs of the matchbox run (notes in Hebrew) |
| `WhatsApp Image … .jpeg` | My input photos: a water bottle and a matchbox |
| [results/](results/) | Original, adversarial and comparison figure for each photo |

## The attack

The paper looks for the smallest change `r` that makes the network `f` output a chosen label `l`:

```
minimize  ||r||_2   subject to   f(x + r) = l,   x + r in [0, 1]^m
```

and approximates it with box-constrained L-BFGS plus a line search over `c`. This implementation:

```
minimize  c * ||r||_2^2 + CrossEntropy(f(x + r), l)   subject to   x + r in [0, 1]^m
```

- **Pixels in [0, 1]:** the photo is resized to 256 and center-cropped to 224. ImageNet normalization is
  done inside the model, so the box constraint is exactly the paper's.
- **Optimizer:** `scipy.optimize.minimize(method="L-BFGS-B")` over all 224 × 224 × 3 values, with bounds.
- **Penalty:** the paper writes `c·|r|` without naming the norm. I use the squared L2 norm, which is smooth
  at `r = 0` where the optimization starts.
- **Line search:** log-scale bisection over `c` in [1e-4, 10]. A larger `c` makes changes more expensive, so
  it keeps the largest `c`, i.e. the smallest change, that still reaches the target.
- **Saved image:** success is checked after rounding to 8 bits, so the saved PNG really fools the network.
- **Distortion:** reported with the paper's measure, `sqrt(mean((x' - x)^2))`.

Model: torchvision's pretrained AlexNet (`AlexNet_Weights.IMAGENET1K_V1`, 56.5% top-1 on ImageNet).

## Results

| Photo | AlexNet on the original | Target | AlexNet on the adversarial image | Distortion | Largest pixel change |
|---|---|---|---|---|---|
| Water bottle | water bottle, 24.5% | ostrich | **ostrich**, 6.2% | 0.0024 | 9 / 255 |
| Matchbox | packet, 14.5% | golden retriever | **golden retriever**, 8.0% | 0.0018 | 6 / 255 |

For comparison, the paper reports an average distortion of 0.0065 for AlexNet. In both cases the change is
invisible: left is the original, middle is the change magnified ×10 (gray means no change), right is the
adversarial image.

![Water bottle → ostrich](results/bottle_to_ostrich_figure.png)

![Matchbox → golden retriever](results/packet_to_golden_retriever.png)

## Running it

```
pip install torch torchvision scipy matplotlib pillow

python adversarial_alexnet.py photo.jpg                    # what AlexNet sees (top-5)
python adversarial_alexnet.py photo.jpg --target ostrich   # make AlexNet say "ostrich"
python adversarial_alexnet.py --list retriever             # search ImageNet class names and indices
```

It writes `adversarial_original.png`, `adversarial_adversarial.png` and `adversarial_figure.png`
(change the prefix with `--out`). With the defaults one attack takes about 1 minute on a Colab T4 GPU and
about 3.5 minutes on a CPU. In Colab: open the notebook, choose a GPU runtime, upload a photo, set `IMAGE`
and run all cells.

## Credit and license

The ideas, the method and the figures from the paper belong to its authors. Figures from the paper used in
the presentation are credited on the slides. The paper itself is not included here; read it on
[arXiv](https://arxiv.org/abs/1312.6199).

My code and my own material are released under the [MIT License](LICENSE). The license does not cover the
paper or its figures.
