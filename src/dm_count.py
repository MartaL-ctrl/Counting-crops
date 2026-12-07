"""Strata DM-Count (Wang i in., NeurIPS 2020, „Distribution Matching for Crowd Counting”) dla CSRNet.

Zamiast porównywać przewidzianą mapę z mapą rozmytą jądrem Gaussa (MSE), DM-Count porównuje ją bezpośrednio
z punktami adnotacji (środkami kłosów), bez rozmywania:
- strata liczby:  |suma mapy − liczba punktów|;
- strata OT:      transport optymalny (odległość Wassersteina z regularyzacją entropią, algorytm Sinkhorna) między
                  znormalizowaną mapą a rozkładem jednostajnym na punktach; koszt = kwadrat odległości w pikselach;
- strata TV:      ‖znormalizowana mapa − znormalizowana mapa punktów (liczba punktów w komórce)‖₁ · liczba punktów.
Łącznie: L = L_liczby + w_ot · L_OT + w_tv · L_TV (domyślnie jak w pracy DM-Count: w_ot = 0,1, w_tv = 0,01, ε = 10,
100 iteracji Sinkhorna, współrzędne w pikselach).

Implementacja według opisu w artykule i struktury oficjalnego kodu (github.com/cvlab-stonybrook/DM-Count):
gradient straty OT względem mapy liczony z potencjału dualnego β (stałe w β się znoszą). Sinkhorn w dziedzinie
logarytmów (stabilny numerycznie przy kosztach rzędu 10⁵ px²). Mapa w tej stracie jest w jednostkach kłosów
(wyjście CSRNet / density_scale), więc sieć, skala wyjścia i ocena (suma mapy / skala) są takie jak w modelu głównym;
zmienia się tylko funkcja straty.

Wersja v3 (8.12, po dwóch zapadnięciach v1 i v2). Przyczyna zapadania (diagnoza: ``check_dm_count.py``): wyjście CSRNet
w inicjalizacji jest bliskie zera (wagi N(0; 0,01)), połowa komórek ujemna, więc masa mapy ``cnt`` ≈ 0,05 kłosa na wycinek.
Gradienty OT i TV mają czynnik 1 / cnt (normalizacja mapy), czyli są ogromne, spychają komórki poniżej zera, a tam
``clamp(min=0)`` zeruje im gradient; masa maleje, 1 / cnt rośnie, Adam zapamiętuje ogromne gradienty (drugi moment),
a sygnał straty liczby ginie. Stan „mapa ≈ 0” jest stabilny. Oficjalny DM-Count tego nie ma, bo wyjście przechodzi przez
ReLU, a liczba punktów na wycinek (tłumy) jest o 2 rzędy większa. Poprawki v3 (konfiguracja ``..._dmcount_v3.yaml``):
1. wyjście sieci przez softplus (``output_activation: softplus``): mapa zawsze dodatnia, gradient wszędzie (bez martwej
   strefy), ta sama mapa w stracie liczby, OT, TV i w ocenie;
2. bias wyjścia ustawiony tak, by na starcie suma mapy ≈ średnia liczba kłosów (``train.py``), więc 1 / cnt jest umiarkowane;
3. ``min_mass``: mianownik normalizacji ≥ 1 kłos (zabezpieczenie, działa tylko gdy przewidziana masa wycinka < 1);
4. koszt OT we współrzędnych znormalizowanych (jak v2), żeby gradient OT był tego samego rzędu co gradient liczby.
"""

from __future__ import annotations

import torch


def sinkhorn_log(a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor, reg: float, n_iter: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sinkhorn w dziedzinie logarytmów. a: (n,), b: (m,), cost: (n, m). Zwraca plan P (n, m) i potencjał β (m,)."""
    log_a, log_b = torch.log(a + 1e-16), torch.log(b + 1e-16)
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    for _ in range(n_iter):
        f = reg * (log_a - torch.logsumexp((g[None, :] - cost) / reg, dim=1))
        g = reg * (log_b - torch.logsumexp((f[:, None] - cost) / reg, dim=0))
    plan = torch.exp((f[:, None] + g[None, :] - cost) / reg)
    return plan, g


class DMCountLoss:
    def __init__(self, crop_size: int, stride: int, w_ot: float = 0.1, w_tv: float = 0.01, reg: float = 10.0,
                 n_iter: int = 100, norm_coords: bool = False, min_mass: float = 0.0) -> None:
        """norm_coords=True: koszt we współrzędnych znormalizowanych do [-1, 1] (opcja norm-cood oficjalnego kodu), a ε
        przeskalowane tak samo (ε · (2 / crop_size)²), więc plan transportu jest identyczny jak w pikselach; zmienia się
        tylko skala potencjału β i gradientu OT (≈ (2 / crop_size)² razy mniejsza). W pikselach (norm_coords=False)
        gradient OT jest przy wycinku 256 ok. 700 × większy od gradientu straty liczby i zbija mapę do zera
        (pierwszy trening B4 z 6.12, dziennik)."""
        self.c, self.stride = crop_size, stride
        self.coord_scale = 2.0 / crop_size if norm_coords else 1.0
        self.w_ot, self.w_tv, self.n_iter = w_ot, w_tv, n_iter
        self.reg = reg * self.coord_scale ** 2
        self.out = crop_size // stride
        self.min_mass = min_mass  # 0 = jak w v1/v2 (i w oficjalnym kodzie)

    def point_map(self, points: list[torch.Tensor], device) -> torch.Tensor:
        """Liczba punktów w każdej komórce mapy (B, 1, out, out)."""
        maps = torch.zeros(len(points), 1, self.out, self.out, device=device)
        for i, p in enumerate(points):
            if len(p):
                ij = (p.to(device) / self.stride).floor().long().clamp(0, self.out - 1)
                maps[i, 0].index_put_((ij[:, 1], ij[:, 0]), torch.ones(len(p), device=device), accumulate=True)
        return maps

    def __call__(self, mu: torch.Tensor, points: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """mu: mapa w jednostkach kłosów (B, 1, out, out); points: lista (n_i, 2) współrzędnych (x, y) w pikselach wycinka."""
        device = mu.device
        assert mu.shape[-1] == self.out, f"mapa {mu.shape} nie pasuje do wycinka {self.c} / {self.stride}"
        counts = torch.tensor([len(p) for p in points], dtype=torch.float32, device=device)
        loss_count = (mu.sum(dim=(1, 2, 3)) - counts).abs().mean()

        mu_pos = mu.clamp(min=0)
        mass = mu_pos.sum(dim=(1, 2, 3), keepdim=True)
        normed = mu_pos / (mass.clamp(min=self.min_mass) + 1e-6)
        gd = self.point_map(points, device)
        gd_normed = gd / (counts.view(-1, 1, 1, 1) + 1e-6)
        loss_tv = ((normed - gd_normed).abs().sum(dim=(1, 2, 3)) * counts).mean()

        cood = torch.arange(0, self.c, self.stride, device=device, dtype=torch.float32) + self.stride / 2
        loss_ot = mu.new_zeros(())
        wd = 0.0   # odległość Wassersteina (tylko do dziennika; wartość loss_ot jest z konstrukcji ≈ 0, liczy się jej gradient)
        for i, p in enumerate(points):
            if len(p) == 0:
                continue
            p = p.to(device)
            x_dis = ((p[:, 0:1] - cood[None, :]) * self.coord_scale) ** 2   # (n, out)
            y_dis = ((p[:, 1:2] - cood[None, :]) * self.coord_scale) ** 2   # (n, out)
            cost = (y_dis[:, :, None] + x_dis[:, None, :]).reshape(len(p), -1)   # (n, out*out), indeks = wiersz*out + kolumna
            with torch.no_grad():
                dens_i = mu_pos[i, 0].reshape(-1)
                source = dens_i / (dens_i.sum() + 1e-12)   # rozkład (suma 1) także przy min_mass
                target = torch.full((len(p),), 1.0 / len(p), device=device)
                plan, beta = sinkhorn_log(target, source, cost, self.reg, self.n_iter)
                wd += float((plan * cost).sum()) / self.coord_scale ** 2   # w px²
                dens = mu_pos[i, 0].reshape(-1)
                cnt = dens.sum().clamp(min=self.min_mass)
                grad = cnt / (cnt ** 2 + 1e-8) * beta - (dens * beta).sum() / (cnt ** 2 + 1e-8)
            loss_ot = loss_ot + (mu_pos[i, 0].reshape(-1) * grad).sum()
        loss_ot = loss_ot / len(points)
        total = loss_count + self.w_ot * loss_ot + self.w_tv * loss_tv
        return total, {"count": loss_count.item(), "ot": loss_ot.item(), "tv": loss_tv.item(),
                       "mass": mass.mean().item(),
                       "wd_px2": wd / len(points)}


def collate_with_points(batch: list[dict]) -> dict:
    """Łączenie próbek z różną liczbą punktów: tensory stosowane, punkty jako lista."""
    out = {k: torch.stack([b[k] for b in batch]) for k in ("image", "density", "count")}
    out["points"] = [b["points"] for b in batch]
    out["domain"] = [b["domain"] for b in batch]
    out["index"] = torch.tensor([int(b["index"]) for b in batch])
    return out
