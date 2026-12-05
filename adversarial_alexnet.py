#!/usr/bin/env python
"""Adversarial examples for pretrained AlexNet, after Szegedy et al. 2014, section 4.1.

Paper (arXiv:1312.6199):

    minimize  ||r||_2   subject to  f(x + r) = l,  x + r in [0, 1]^m

approximated with box-constrained L-BFGS on

    minimize  c * |r| + loss_f(x + r, l)   subject to  x + r in [0, 1]^m

plus a line search over c.

Choices made here (the paper does not specify them):
  * |r| is the squared L2 norm (as in cleverhans); loss_f is cross-entropy, i.e. -log p_l.
  * Line search: log-scale bisection over c. A larger c penalizes r more, so the smallest perturbation
    comes from the largest c that still reaches the target. We keep the successful run with the
    smallest ||r||, which in practice is that largest c.
  * "Reaches the target" is checked on the 8-bit quantized image, so the saved PNG really fools the net.

Usage:
    python adversarial_alexnet.py me.jpg                     # top-5 of what AlexNet sees
    python adversarial_alexnet.py me.jpg --target ostrich    # make it say "ostrich"
    python adversarial_alexnet.py --list groom               # search class names / indices
    python adversarial_alexnet.py me.jpg --target 982 --steps 5 --max-iter 50   # faster
"""
import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.optimize import Bounds, minimize
from torchvision import transforms
from torchvision.models import AlexNet_Weights, alexnet

PAPER_ALEXNET_DISTORTION = 0.006508  # paper, Table 2 / section 4.2: average for AlexNet
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CATEGORIES = AlexNet_Weights.IMAGENET1K_V1.meta["categories"]


class NormalizedModel(nn.Module):
    """Takes pixels in [0, 1]. Normalization is inside, so the box constraint is exactly [0, 1]^m."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def pick_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_model(pretrained, device):
    weights = AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
    model = NormalizedModel(alexnet(weights=weights)).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_image(path, device):
    """Resize 256 -> center crop 224 -> pixels in [0, 1]. EXIF rotation is applied (phone photos)."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    return prep(img).unsqueeze(0).to(device)


def load_png_exact(path, device):
    """Re-load a saved 224x224 PNG without resizing."""
    return transforms.ToTensor()(Image.open(path).convert("RGB")).unsqueeze(0).to(device)


def to_hwc(x):
    return x[0].detach().cpu().permute(1, 2, 0).numpy()


def save_png(x, path):
    Image.fromarray((to_hwc(x) * 255).round().astype(np.uint8)).save(path)


def quantize(x):
    return torch.round(x * 255) / 255


@torch.no_grad()
def predict(model, x, k=5):
    probs = F.softmax(model(x), dim=1)[0]
    p, idx = probs.topk(k)
    return [(int(i), CATEGORIES[int(i)], float(q)) for i, q in zip(idx, p)]


def find_classes(query):
    q = query.strip().lower()
    return [(i, name) for i, name in enumerate(CATEGORIES) if q in name.lower()]


def resolve_target(spec):
    spec = spec.strip()
    if spec.isdigit():
        i = int(spec)
        if not 0 <= i < len(CATEGORIES):
            sys.exit(f"Class index must be 0..{len(CATEGORIES) - 1}.")
        return i
    exact = [(i, n) for i, n in enumerate(CATEGORIES) if n.lower() == spec.lower()]
    matches = exact or find_classes(spec)
    if len(matches) == 1:
        return matches[0][0]
    if not matches:
        sys.exit(f"No class matches '{spec}'. Try --list.")
    print(f"'{spec}' is ambiguous, use an index:")
    for i, n in matches:
        print(f"  {i:4d}  {n}")
    sys.exit(1)


def attack_fixed_c(model, x, target, c, max_iter):
    """Box-constrained L-BFGS on c*||r||^2 + CE(f(x+r), target), optimizing z = x + r in [0, 1]^m."""
    shape, device = x.shape, x.device
    z0 = x.detach().cpu().numpy().astype(np.float64).ravel()
    t = torch.tensor([target], device=device)
    n_eval = 0

    def fun(z):
        nonlocal n_eval
        n_eval += 1
        xr = torch.from_numpy(z).to(device=device, dtype=torch.float32).view(shape).requires_grad_(True)
        r = xr - x
        loss = c * (r * r).sum() + F.cross_entropy(model(xr), t)
        loss.backward()
        return loss.item(), xr.grad.detach().cpu().numpy().astype(np.float64).ravel()

    res = minimize(fun, z0, jac=True, method="L-BFGS-B",
                   bounds=Bounds(np.zeros_like(z0), np.ones_like(z0)),
                   options={"maxiter": max_iter})
    x_adv = torch.from_numpy(res.x).to(device=device, dtype=torch.float32).view(shape).clamp(0, 1)
    return x_adv, n_eval


@torch.no_grad()
def evaluate(model, x, x_adv, target):
    xq = quantize(x_adv)
    probs = F.softmax(model(xq), dim=1)[0]
    pred = int(probs.argmax())
    r = xq - x
    return {
        "x_adv": xq,
        "pred": pred,
        "p_target": float(probs[target]),
        "success": pred == target,
        "l2": float(r.norm()),
        "distortion": float(r.pow(2).mean().sqrt()),
        "max_levels": float(r.abs().max() * 255),
    }


def line_search(model, x, target, c_min, c_max, steps, max_iter):
    def run(c):
        t0 = time.time()
        x_adv, n_eval = attack_fixed_c(model, x, target, c, max_iter)
        ev = evaluate(model, x, x_adv, target)
        ev["c"] = c
        status = "OK  " if ev["success"] else "fail"
        print(f"  c={c:9.3g}  {status}  pred={CATEGORIES[ev['pred']]!r:28s} "
              f"p(target)={ev['p_target']:.3f}  distortion={ev['distortion']:.5f}  "
              f"({n_eval} evals, {time.time() - t0:.1f}s)", flush=True)
        return ev

    best = run(c_min)
    if not best["success"]:
        return None
    lo, hi = math.log10(c_min), math.log10(c_max)
    for _ in range(steps):
        mid = (lo + hi) / 2
        ev = run(10 ** mid)
        if ev["success"]:
            lo = mid
            if ev["l2"] < best["l2"]:
                best = ev
        else:
            hi = mid
    return best


def make_figure(model, x, x_adv, target, distortion, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def top3(img):
        return "\n".join(f"{name[:24]:24s} {p:6.1%}" for _, name, p in predict(model, img, k=3))

    diff = (0.5 + 10 * (x_adv - x)).clamp(0, 1)
    panels = [
        ("original", x, top3(x)),
        ("difference ×10 (gray = 0)", diff,
         f"distortion {distortion:.4f}\npaper AlexNet avg {PAPER_ALEXNET_DISTORTION:.4f}"),
        (f"adversarial → {CATEGORIES[target]}", x_adv, top3(x_adv)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4))
    for ax, (title, img, text) in zip(axes, panels):
        ax.imshow(to_hwc(img))
        ax.set_title(title, fontsize=12)
        ax.text(0.5, -0.03, text, transform=ax.transAxes, ha="center", va="top",
                fontsize=10, family="monospace")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Szegedy et al. 2014 adversarial examples on AlexNet.")
    ap.add_argument("image", nargs="?", help="input photo (JPG/PNG)")
    ap.add_argument("--target", help="target class: index (e.g. 9) or name (e.g. ostrich)")
    ap.add_argument("--list", metavar="QUERY", help="search ImageNet class names and exit")
    ap.add_argument("--steps", type=int, default=8, help="bisection steps over c (default 8)")
    ap.add_argument("--max-iter", type=int, default=100, help="L-BFGS iterations per c (default 100)")
    ap.add_argument("--c-min", type=float, default=1e-4)
    ap.add_argument("--c-max", type=float, default=10.0)
    ap.add_argument("--out", default="adversarial", help="output file prefix (default 'adversarial')")
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights, only to test the code")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.list is not None:
        for i, n in find_classes(args.list):
            print(f"{i:4d}  {n}")
        return
    if not args.image:
        ap.error("an image path is required (or use --list QUERY)")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    print(f"device: {device}{gpu}")
    if args.no_pretrained:
        print("WARNING: random weights (--no-pretrained), results are meaningless")
    model = load_model(not args.no_pretrained, device)
    x = load_image(args.image, device)

    print("\nAlexNet top-5 on the original:")
    for i, n, p in predict(model, x):
        print(f"  {i:4d}  {n:30s} {p:6.1%}")
    if args.target is None:
        return

    target = resolve_target(args.target)
    if predict(model, x, k=1)[0][0] == target:
        sys.exit(f"The original is already classified as '{CATEGORIES[target]}'. Pick another target.")

    print(f"\nTarget: {target} '{CATEGORIES[target]}'.  Line search over c in [{args.c_min:g}, {args.c_max:g}], "
          f"{args.steps} bisection steps, max {args.max_iter} L-BFGS iterations each:")
    t0 = time.time()
    best = line_search(model, x, target, args.c_min, args.c_max, args.steps, args.max_iter)
    if best is None:
        sys.exit("\nEven the smallest c did not reach the target. Try a larger --max-iter or a smaller --c-min.")
    print(f"total {time.time() - t0:.1f}s")

    x_adv = best["x_adv"]
    f_orig, f_adv, f_fig = f"{args.out}_original.png", f"{args.out}_adversarial.png", f"{args.out}_figure.png"
    save_png(x, f_orig)
    save_png(x_adv, f_adv)

    reloaded = load_png_exact(f_adv, device)
    i, n, p = predict(model, reloaded, k=1)[0]
    check = "still fools the network" if i == target else "DOES NOT fool the network"
    print(f"\nRe-loaded {f_adv}: predicted {i} '{n}' ({p:.1%}) -> {check}")

    make_figure(model, x, x_adv, target, best["distortion"], f_fig)

    print("\nBest result:")
    print(f"  c                      = {best['c']:.4g}")
    print(f"  distortion (RMS, 0..1) = {best['distortion']:.5f}   (paper AlexNet average {PAPER_ALEXNET_DISTORTION})")
    print(f"  ||r||_2                = {best['l2']:.4f}")
    print(f"  max |r| in 0..255      = {best['max_levels']:.0f} levels")
    print(f"  p(target)              = {best['p_target']:.1%}")
    print("\nAdversarial top-5:")
    for i, n, p in predict(model, x_adv):
        print(f"  {i:4d}  {n:30s} {p:6.1%}")
    print(f"\nSaved: {f_orig}, {f_adv}, {f_fig}")


if __name__ == "__main__":
    main()
