"""Faster R-CNN (torchvision) do liczenia kłosów: model i zbiór danych (eksperyment uzupełniający B8, 6.12).

Detektor dwuetapowy (Ren i in. 2015) z siecią ResNet-50 + FPN, wersja v2 z torchvision (Li i in. 2021, „Benchmarking
detection transfer learning with vision transformers”), wstępnie trenowany na COCO; głowica zamieniona na 2 klasy
(tło, kłos). Zdjęcia 1024 × 1024 bez zmiany rozdzielczości (min_size = max_size = 1024), tak jak YOLO (imgsz 1024).
Ustawienia dla gęstych scen: do 1000 detekcji na zdjęcie, więcej propozycji RPN, NMS przy IoU 0,5 (jak przy liczeniu YOLO),
zapis detekcji od pewności 0,001 (próg do liczenia dobierany potem na walidacji, jak w YOLO).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.dataset import IMAGE_SIZE, ZIP_ROOT, load_split
from src.density import clip_boxes


def build_model(pretrained: bool = True):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights, min_size=IMAGE_SIZE, max_size=IMAGE_SIZE,
        box_detections_per_img=1000, box_score_thresh=0.001, box_nms_thresh=0.5,
        rpn_pre_nms_top_n_train=4000, rpn_post_nms_top_n_train=2000,
        rpn_pre_nms_top_n_test=4000, rpn_post_nms_top_n_test=2000,
        box_batch_size_per_image=512,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


class GWHDDetection(Dataset):
    """Zdjęcie (3, 1024, 1024) w skali 0..1 (normalizację robi model) i cel {boxes (n, 4) xyxy, labels (n,)}.

    augment=True: odbicie poziome i pionowe, każde z p = 0,5 (kłosy nie mają wyróżnionej orientacji).
    """

    def __init__(self, zip_path: str | Path, split: str, indices=None, augment: bool = False) -> None:
        df = load_split(zip_path, split)
        if indices is not None:
            df = df.loc[list(indices)]
        self.zip_path = str(zip_path)
        self.index = [int(i) for i in df.index]
        self.names = df.image_name.tolist()
        self.boxes = [clip_boxes(b, IMAGE_SIZE, IMAGE_SIZE) for b in df.boxes]
        self.augment = augment
        self._zip = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zip"] = None
        return state

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        img = np.array(Image.open(io.BytesIO(self._zip.read(ZIP_ROOT + "images/" + self.names[i]))).convert("RGB"))
        b = np.asarray(self.boxes[i], dtype=np.float32).reshape(-1, 4)
        b = b[(b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)]
        h, w = img.shape[:2]
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
                b = np.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], axis=1) if len(b) else b
            if np.random.rand() < 0.5:
                img = img[::-1]
                b = np.stack([b[:, 0], h - b[:, 3], b[:, 2], h - b[:, 1]], axis=1) if len(b) else b
        image = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)).reshape(-1, 4),
                  "labels": torch.ones(len(b), dtype=torch.int64)}
        return image, target, self.index[i]


def collate(batch):
    images, targets, idx = zip(*batch)
    return list(images), list(targets), list(idx)
