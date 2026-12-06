"""Trening Faster R-CNN (torchvision, ResNet-50 FPN v2, COCO) do detekcji kłosów (eksperyment uzupełniający B8, 6.12).

Przepis zbliżony do referencyjnego torchvision: SGD (momentum 0,9, weight decay 1e-4), krok uczenia 0,02 · paczka / 16,
liniowa rozgrzewka przez pierwszą epokę, potem spadek cosinusowy; mieszana precyzja (AMP). Zdjęcia 1024 × 1024,
odbicia poziome i pionowe. **Bez wyboru epoki na walidacji**: model końcowy = ostatnia epoka (``model.pt``);
MAE walidacyjne przy progu 0,5 tylko w ``history.csv`` do obejrzenia przebiegu. Próg pewności do liczenia dobiera potem
``evaluate_frcnn.py`` na walidacji (jak dla YOLO).

Użycie:  python train_frcnn.py --config configs/colab_frcnn_r50fpn_v2.yaml   (wznawia od last.pt, jeśli istnieje)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.frcnn import GWHDDetection, build_model, collate
from src.utils import seed_worker, set_seed
from train import resolve

FIELDS = ["epoch", "lr", "train_loss", "val_mae_at_0.5", "epoch_time_s"]


@torch.no_grad()
def val_mae(model, ds, device, thr=0.5, batch=4):
    model.eval()
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, collate_fn=collate)
    err = []
    for images, targets, _ in loader:
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            outs = model([im.to(device) for im in images])
        for o, t in zip(outs, targets):
            err.append(abs(int((o["scores"] >= thr).sum()) - len(t["boxes"])))
    return float(np.mean(err))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    set_seed(cfg["seed"], deterministic=False)  # operacje detekcji (roi_align) nie mają deterministycznych wariantów
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = resolve(cfg["output_dir"]) / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    data_zip = resolve(cfg["data_zip"])

    n_train = cfg.get("n_train")
    train_ds = GWHDDetection(data_zip, "train", augment=True)
    if n_train:
        train_ds = GWHDDetection(data_zip, "train", indices=train_ds.index[:n_train], augment=True)
    val_ds = GWHDDetection(data_zip, "validation")
    if cfg.get("n_val"):
        val_ds = GWHDDetection(data_zip, "validation", indices=val_ds.index[:cfg["n_val"]])
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                        collate_fn=collate, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cfg["seed"]),
                        drop_last=True)

    model = build_model(pretrained=cfg.get("pretrained", True)).to(device)
    lr = float(cfg.get("lr", 0.02 * cfg["batch_size"] / 16))
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=float(cfg.get("weight_decay", 1e-4)))
    epochs, steps = cfg["epochs"], len(loader)
    total, warm = epochs * steps, steps  # rozgrzewka: pierwsza epoka

    def lr_at(it):
        if it < warm:
            return lr * (0.001 + 0.999 * it / warm)
        return lr * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1)))

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, history = 1, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"] + 1, ck["history"]
        torch.set_rng_state(ck["rng_torch"]); np.random.set_state(ck["rng_numpy"])
        print(f"wznowienie od epoki {start_epoch}")
    print(f"urządzenie: {device} | train {len(train_ds)} | val {len(val_ds)} | lr {lr} | epoki {epochs} | kroków/epokę {steps}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for k, (images, targets, _) in enumerate(loader):
            it = (epoch - 1) * steps + k
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            images = [im.to(device) for im in images]
            targets = [{kk: v.to(device) for kk, v in t.items()} for t in targets]
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise SystemExit(f"strata nie jest skończona (epoka {epoch}, krok {k}) - przerywam")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            losses.append(loss.item())
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": float(np.mean(losses)), "val_mae_at_0.5": ""}
        if epoch % cfg.get("eval_every", 4) == 0 or epoch == epochs:
            row["val_mae_at_0.5"] = val_mae(model, val_ds, device)
        row["epoch_time_s"] = round(time.time() - t0, 1)
        history.append(row)
        print(f"epoka {epoch:3d} | strata {row['train_loss']:.4f} | val MAE (próg 0,5) {row['val_mae_at_0.5']} | {row['epoch_time_s']} s", flush=True)
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(history)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "rng_torch": torch.get_rng_state(), "rng_numpy": np.random.get_state(), "config": cfg},
                   out / "last.pt")
    torch.save({"model": model.state_dict(), "config": cfg, "epoch": epochs}, out / "model.pt")
    print("zapisano", out / "model.pt")


if __name__ == "__main__":
    main()
