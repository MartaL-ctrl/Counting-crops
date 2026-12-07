"""Kontrole straty DM-Count bez treningu (B4 v3, 8.12): poprawność gradientu OT i diagnoza zapadania v1/v2.

1. Gradient OT względem przesunięcia masy: potencjał dualny β z Sinkhorna (``src.dm_count.sinkhorn_log``) porównany
   z różnicą skończoną regularyzowanego kosztu transportu (mały problem, zbieżny Sinkhorn).
2. Reguła łańcuchowa: gradient z ``DMCountLoss`` względem nieznormalizowanej mapy porównany z różnicą skończoną
   kosztu OT(mapa / suma mapy).
3. Diagnoza na prawdziwych wycinkach (CPU, jedna partia, bez kroku optymalizatora): masa mapy w inicjalizacji, udział
   ujemnych komórek i normy gradientów składowych (liczba, OT, TV) względem wyjścia sieci dla v1, v2 i v3.
4. Zgodność wczytywania: model główny z checkpointu daje tę samą liczbę co wcześniej (bez aktywacji wyjścia).

Użycie: python check_dm_count.py [--run csrnet_geom_scale_cosine_ep120]   (wagi VGG16 z lokalnej pamięci torchvision)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from src.dataset import IMAGE_SIZE, GWHDDensityDataset, load_split
from src.dm_count import DMCountLoss, collate_with_points, sinkhorn_log
from src.model import CSRNet, csrnet_from_checkpoint

ZIP = Path("data/raw/zenodo/gwhd_2021.zip")
torch.set_default_dtype(torch.float64)


def reg_ot(a, b, cost, reg, n_iter=3000):
    """Regularyzowany koszt OT jako wartość dualna <f, a> + <g, b> (przy zbieżności Sinkhorna)."""
    log_a, log_b = torch.log(a), torch.log(b)
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(n_iter):
        f = reg * (log_a - torch.logsumexp((g[None, :] - cost) / reg, dim=1))
        g = reg * (log_b - torch.logsumexp((f[:, None] - cost) / reg, dim=0))
    return (f * a).sum() + (g * b).sum()


def check_beta() -> None:
    g = torch.Generator().manual_seed(0)
    n, m, reg = 5, 30, 0.05
    xp, xc = torch.rand(n, 2, generator=g), torch.rand(m, 2, generator=g)
    cost = ((xp[:, None] - xc[None]) ** 2).sum(-1)
    a = torch.full((n,), 1 / n)
    b = torch.rand(m, generator=g) + 0.2; b /= b.sum()
    _, beta = sinkhorn_log(a, b, cost, reg, 3000)
    d = torch.randn(m, generator=g); d -= d.mean()   # przesunięcie masy (suma 0)
    h = 1e-5
    fd = (reg_ot(a, b + h * d, cost, reg) - reg_ot(a, b - h * d, cost, reg)) / (2 * h)
    an = (beta * d).sum()
    print(f"[1] pochodna kierunkowa kosztu OT: różnica skończona {fd:.6f}, z potencjału β {an:.6f}")
    assert abs(fd - an) < 1e-4 * max(1.0, abs(fd)), "β nie jest gradientem kosztu OT"


def check_chain() -> None:
    """Gradient w DMCountLoss (dla mapy mu, nie znormalizowanej) = gradient OT(mu / sum mu)."""
    g = torch.Generator().manual_seed(1)
    crop, stride = 32, 8                      # mapa 4 x 4
    loss = DMCountLoss(crop, stride, w_ot=1.0, w_tv=0.0, reg=10.0, n_iter=3000)
    pts = [torch.rand(3, 2, generator=g) * crop]
    mu = (torch.rand(1, 1, 4, 4, generator=g) + 0.1).requires_grad_(True)
    total, _ = loss(mu, pts)
    count_grad = torch.sign(mu.sum() - 3.0)   # gradient straty liczby (|suma − n|) na każdą komórkę
    g_ot = torch.autograd.grad(total, mu)[0] - count_grad
    cood = torch.arange(0, crop, stride, dtype=torch.float64) + stride / 2
    p = pts[0]
    cost = (((p[:, 1:2] - cood[None]) ** 2)[:, :, None] + ((p[:, 0:1] - cood[None]) ** 2)[:, None, :]).reshape(3, -1)
    a = torch.full((3,), 1 / 3)

    def ot(m):
        v = m.reshape(-1)
        return reg_ot(a, v / v.sum(), cost, 10.0)

    d = torch.randn(1, 1, 4, 4, generator=g)
    h = 1e-5
    fd = (ot(mu.detach() + h * d) - ot(mu.detach() - h * d)) / (2 * h)
    an = (g_ot * d).sum()
    print(f"[2] reguła łańcuchowa (mapa nieznormalizowana): różnica skończona {fd:.6f}, DMCountLoss {an:.6f}")
    assert abs(fd - an) < 1e-3 * max(1.0, abs(fd)), "gradient OT względem mapy niezgodny"


def term_grads(loss: DMCountLoss, preds: torch.Tensor, scale: float, points) -> dict:
    """Normy gradientów składowych straty względem wyjścia sieci (preds)."""
    out = {}
    for name, w in [("liczba", (1, 0, 0)), ("OT", (0, 1, 0)), ("TV", (0, 0, 1))]:
        l = DMCountLoss(loss.c, loss.stride, w_ot=loss.w_ot * w[1], w_tv=loss.w_tv * w[2],
                        reg=loss.reg / loss.coord_scale ** 2, n_iter=loss.n_iter, norm_coords=loss.coord_scale != 1.0,
                        min_mass=loss.min_mass)
        mu = preds / scale
        total, parts = l(mu, points)
        if w[0] == 0:   # bez straty liczby (w DMCountLoss ma stałą wagę 1): odejmuję ją jako tensor
            counts = torch.tensor([len(p) for p in points], dtype=mu.dtype)
            total = total - (mu.sum(dim=(1, 2, 3)) - counts).abs().mean()
        gr = torch.autograd.grad(total, preds, retain_graph=True)[0]
        out[name] = gr.norm().item()
    return out


def diagnose(n_crops: int) -> None:
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0); np.random.seed(0)
    ds = GWHDDensityDataset(ZIP, "train", 10.0, 256, indices=list(range(0, 3657, 3657 // n_crops))[:n_crops],
                            augmentation="geom_scale", return_points=True)
    batch = collate_with_points([ds[i] for i in range(len(ds))])
    pts = batch["points"]
    n = np.array([len(p) for p in pts])
    print(f"[3] {len(pts)} wycinków 256 px, kłosów na wycinek: {n.tolist()} (średnio {n.mean():.1f})")
    scale = 100.0
    mean_count = float(load_split(ZIP, "train")["count"].mean())
    cell = mean_count / (IMAGE_SIZE // 8) ** 2 * scale
    variants = [("v1 (piksele, bez aktywacji)", None, False, 0.0, False),
                ("v2 (współrz. znorm., bez aktywacji)", None, True, 0.0, False),
                ("v3 (softplus + bias z danych + min_mass 1, znorm.)", "softplus", True, 1.0, True)]
    for name, act, norm, mm, bias in variants:
        torch.manual_seed(0)
        model = CSRNet(pretrained=True, output_activation=act)
        if bias:
            with torch.no_grad():
                model.output.bias.fill_(math.log(math.expm1(cell)))
        model.eval()
        preds = model(batch["image"])
        loss = DMCountLoss(256, 8, norm_coords=norm, min_mass=mm)
        mu = preds.detach() / scale
        mass = mu.clamp(min=0).sum(dim=(1, 2, 3))
        g = term_grads(loss, preds, scale, pts)
        print(f"    {name}:")
        print(f"      suma mapy {mu.sum(dim=(1, 2, 3)).mean():.3f}, masa dodatnia {mass.mean():.3f} kłosa/wycinek, "
              f"komórek ujemnych {100 * (mu < 0).float().mean():.0f}%")
        print(f"      normy gradientów względem wyjścia: liczba {g['liczba']:.3g}, OT {g['OT']:.3g}, TV {g['TV']:.3g}"
              f"  (OT / liczba = {g['OT'] / g['liczba']:.3g})")


def check_loading(run: str) -> None:
    p = Path("outputs") / run / "best.pt"
    if not p.exists():
        print(f"[4] pomijam: brak {p}")
        return
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    old = CSRNet(pretrained=False); old.load_state_dict(ckpt["model"]); old.eval()
    new = csrnet_from_checkpoint(ckpt, "cpu").eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        a, b = old(x).sum().item(), new(x).sum().item()
    print(f"[4] {run}: aktywacja {new.output_activation}, suma mapy stary/nowy sposób wczytania {a:.4f} / {b:.4f}")
    assert a == b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="csrnet_geom_scale_cosine_ep120")
    ap.add_argument("--n-crops", type=int, default=4)
    args = ap.parse_args()
    check_beta()
    check_chain()
    diagnose(args.n_crops)
    check_loading(args.run)
    print("wszystkie kontrole OK")


if __name__ == "__main__":
    main()
