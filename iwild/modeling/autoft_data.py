"""Data utilities for the AutoFT / FLYP pipeline on WILDS iWildCam."""

import random
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from iwild.config import CSV_DIR, INTERIM_DATA_DIR, IWILDCAM_LABELS_PATH, RAW_DATA_DIR

IWILDCAM_DIRNAME = "iwildcam_v2.0"
NUM_WILDS_CLASSES = 182
DEFAULT_NUM_OOD_HP_EXAMPLES = 1000
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_CROP_JITTER = 0.05
DEFAULT_CROP_INDEX = INTERIM_DATA_DIR / "loop" / "crop_index.parquet"


def ft_csv_path() -> Path:
    """Return the path of the FLYP/AutoFT fine-tuning CSV."""
    return CSV_DIR / IWILDCAM_DIRNAME / "iwildcam.csv"


def get_iwildcam_classnames() -> list[str]:
    """Classnames from the official labels.csv, lowercased (all 205 rows)."""
    df = pd.read_csv(IWILDCAM_LABELS_PATH)
    df = df[df["y"] < 99999]
    return [s.lower() for s in list(df["english"])]


class IWildCamSplit:
    """A single WILDS iWildCam split with classnames and post-loop metrics."""

    def __init__(
        self,
        split: str,
        transform,
        root: Path = RAW_DATA_DIR,
        n_examples: int = -1,
        use_class_balanced: bool = False,
    ):
        import wilds

        self.split = split
        base_dataset = wilds.get_dataset(dataset="iwildcam", root_dir=str(root))
        subset = base_dataset.get_subset(split, transform=transform)
        if n_examples > -1:
            if use_class_balanced:
                n_examples_per_class = n_examples // NUM_WILDS_CLASSES
                indices = class_balanced_indices(subset, n_examples_per_class)
            else:
                indices = np.random.choice(len(subset), n_examples, replace=False)
            subset = Subset(subset, indices)
        self.dataset = subset
        self.classnames = get_iwildcam_classnames()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def post_loop_metrics(self, labels, preds, metadata):
        """Runs the official WILDS eval and returns the full metric dict."""
        preds = preds.argmax(dim=1, keepdim=True).view_as(labels)
        dataset = self.dataset.dataset if isinstance(self.dataset, Subset) else self.dataset
        results = dataset.eval(preds, labels, metadata)
        return results[0]


def class_balanced_indices(dataset, num_samples_per_class: int, seed: int = 0) -> list[int]:
    """Sample a fixed number of indices per class, with replacement if needed."""
    targets = np.array([int(y) for y in dataset.y_array])
    rng = np.random.default_rng(seed)
    sampled_indices = []
    for cls in np.unique(targets):
        class_indices = np.where(targets == cls)[0]
        if num_samples_per_class > len(class_indices):
            sampled = rng.choice(class_indices, num_samples_per_class, replace=True)
        else:
            sampled = rng.choice(class_indices, num_samples_per_class, replace=False)
        sampled_indices.append(sampled)
    indices = np.concatenate(sampled_indices)
    rng.shuffle(indices)
    return [int(i) for i in indices]


def make_ood_hp_subset(
    transform,
    num_examples: int = DEFAULT_NUM_OOD_HP_EXAMPLES,
    root: Path = RAW_DATA_DIR,
    seed: int = 0,
) -> IWildCamSplit:
    """Class-balanced subset of the OOD val split used as the HP-search objective."""
    ood = IWildCamSplit("val", transform, root=root)
    indices = class_balanced_indices(ood.dataset, num_examples // NUM_WILDS_CLASSES, seed=seed)
    ood.dataset = Subset(ood.dataset, indices)
    return ood


class CsvDataset(Dataset):
    """FLYP image-caption dataset over a tab-separated CSV (filepath/title/label).

    Captions are BPE-tokenized once per unique string at construction (there are only
    ~hundreds of unique prompts) instead of once per row per epoch - tokenization in
    __getitem__ was a major CPU bottleneck that starved the GPU.
    """

    def __init__(
        self,
        input_filename: Path,
        transforms,
        img_key: str = "filepath",
        caption_key: str = "title",
        sep: str = "\t",
        label_key: str = "label",
        max_examples: int | None = None,
    ):
        input_filename = Path(input_filename)
        if not input_filename.exists():
            raise FileNotFoundError(
                f"Fine-tuning CSV not found at {input_filename}. "
                "Generate it with: python iwild/dataset.py make-ft-csv"
            )
        df = pd.read_csv(input_filename, sep=sep, usecols=[img_key, caption_key, label_key])
        if max_examples is not None:
            df = df.iloc[:max_examples].reset_index(drop=True)
        logger.info(f"Loading csv data from {input_filename}: {len(df)} rows.")
        # CSV paths are relative to RAW_DATA_DIR (portable across machines); absolute
        # paths from older CSVs are used as-is.
        self.images = [
            str(p if p.is_absolute() else RAW_DATA_DIR / p) for p in map(Path, df[img_key])
        ]
        self.captions = df[caption_key].tolist()
        self.labels = list(map(int, df[label_key].tolist()))
        self.transforms = transforms

        from open_clip import tokenize

        unique_captions = list(dict.fromkeys(self.captions))
        cache = {
            cap: tokenize([cap])[0] for cap in tqdm(unique_captions, desc="Tokenizing captions")
        }
        self.tokens = [cache[cap] for cap in self.captions]

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(str(self.images[idx])))
        return images, self.labels[idx], self.tokens[idx]


def build_crop_lookup(crop_index_path: Path, split: str = "train") -> tuple[dict, dict]:
    """{filename: normalized xyxy} of 'crop'-decision rows in a crop_index/v1 parquet.

    Same staged index the NCS cell trainer consumes (crosscheck-v1 rules, pad baked into the
    box coordinates at build time). Only rows whose basename joins a training image are kept.
    """
    crop_index_path = Path(crop_index_path)
    meta = (pq.read_metadata(crop_index_path).metadata or {}) if crop_index_path.exists() else {}
    schema_version = meta.get(b"iwild_boxes/schema_version", b"").decode()
    assert schema_version == "crop_index/v1", f"unexpected crop index schema {schema_version!r}"
    table = pq.read_table(
        crop_index_path, columns=["filename", "split", "decision", "x1", "y1", "x2", "y2"]
    ).to_pandas()
    if split is not None:
        table = table[table["split"] == split]
    crops = table[table["decision"] == "crop"]
    lookup = {
        str(r.filename): (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        for r in crops.itertuples()
    }
    info = {
        "pad_frac": meta.get(b"iwild_boxes/pad_frac", b"").decode(),
        "rules_version": meta.get(b"iwild_boxes/rules_version", b"").decode(),
        "n_crop_rows": len(crops),
    }
    return lookup, info


class CsvCropDataset(CsvDataset):
    """CsvDataset with detector-crop-as-augmentation (train-time only).

    Frames whose basename has a 'crop' decision in the staged crop index are cropped to their
    padded detector box - with light per-epoch jitter - before the CLIP transform; all other
    frames pass through untouched. Jitter is seeded per (base_seed, epoch, path) so the two
    prompt copies of a photo keep identical geometry within an epoch.
    """

    def __init__(
        self,
        *args,
        crop_lookup: dict,
        crop_jitter: float = DEFAULT_CROP_JITTER,
        base_seed: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.crop_lookup = crop_lookup
        self.crop_jitter = crop_jitter
        self.base_seed = base_seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def _crop_box(self, path: str, width: int, height: int):
        box = self.crop_lookup.get(Path(path).name)
        if box is None:
            return None
        x1, y1, x2, y2 = box
        if self.crop_jitter > 0:
            sample_key = zlib.crc32(Path(path).name.encode()) % 1_000_000
            rng = random.Random(self.base_seed * 1_000_003 + self._epoch * 10_007 + sample_key)
            w, h = x2 - x1, y2 - y1
            jx, jy = self.crop_jitter * w, self.crop_jitter * h
            cand = (
                min(max(0.0, x1 + rng.uniform(-jx, jx)), 1.0),
                min(max(0.0, y1 + rng.uniform(-jy, jy)), 1.0),
                min(max(0.0, x2 + rng.uniform(-jx, jx)), 1.0),
                min(max(0.0, y2 + rng.uniform(-jy, jy)), 1.0),
            )
            if cand[2] - cand[0] >= 0.5 * w and cand[3] - cand[1] >= 0.5 * h:
                x1, y1, x2, y2 = cand
        left, upper = int(x1 * width), int(y1 * height)
        right = max(left + 1, int(x2 * width))
        lower = max(upper + 1, int(y2 * height))
        return (left, upper, right, lower)

    def __getitem__(self, idx):
        path = str(self.images[idx])
        img = Image.open(path)
        box = self._crop_box(path, *img.size)
        if box is not None:
            img = img.crop(box)
        images = self.transforms(img)
        return images, self.labels[idx], self.tokens[idx]


def get_dataloaders(
    batch_size: int,
    ft_preprocess,
    val_preprocess,
    num_ood_hp_examples: int = DEFAULT_NUM_OOD_HP_EXAMPLES,
    max_train_examples: int | None = None,
    num_workers: int = 2,
    root: Path = RAW_DATA_DIR,
    seed: int = 0,
    crop_aug: bool = False,
    crop_index_path: Path | None = None,
    crop_jitter: float = DEFAULT_CROP_JITTER,
) -> dict:
    """Build the FT, ID-val and class-balanced OOD-HP dataloaders."""
    kwargs = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        # A100-class GPUs are dataloader-starved without these
        kwargs.update(persistent_workers=True, prefetch_factor=4)

    if crop_aug:
        crop_index_path = Path(crop_index_path or DEFAULT_CROP_INDEX)
        assert crop_index_path.exists(), (
            f"--crop-aug needs the staged crop index at {crop_index_path} "
            "(build it with python -m iwild.data.build_crop_index)"
        )
        crop_lookup, crop_info = build_crop_lookup(crop_index_path)
        ft_dataset = CsvCropDataset(
            ft_csv_path(),
            ft_preprocess,
            max_examples=max_train_examples,
            crop_lookup=crop_lookup,
            crop_jitter=crop_jitter,
            base_seed=seed,
        )
        uptake = float(np.mean([Path(p).name in crop_lookup for p in ft_dataset.images]))
        logger.info(
            f"--crop-aug: {len(crop_lookup)} crop rows staged; FT-CSV uptake {uptake:.3f}; "
            f"pad {crop_info['pad_frac']}, rules {crop_info['rules_version']}, "
            f"jitter +-{crop_jitter}"
        )
    else:
        ft_dataset = CsvDataset(ft_csv_path(), ft_preprocess, max_examples=max_train_examples)
    ft_loader = DataLoader(
        ft_dataset, batch_size=batch_size, shuffle=True, drop_last=False, **kwargs
    )

    id_val = IWildCamSplit("id_val", val_preprocess, root=root)
    id_val_loader = DataLoader(id_val.dataset, batch_size=batch_size, shuffle=False, **kwargs)

    ood_hp = make_ood_hp_subset(
        val_preprocess, num_examples=num_ood_hp_examples, root=root, seed=seed
    )
    ood_hp_loader = DataLoader(ood_hp.dataset, batch_size=batch_size, shuffle=True, **kwargs)

    return {
        "id": ft_loader,
        "id_val": id_val_loader,
        "ood_hp": ood_hp_loader,
        "datasets": {"id_val": id_val, "ood_hp": ood_hp},
    }


def evaluate_split(net, dataloader, split: IWildCamSplit, device) -> dict:
    """Evaluate on one split; returns accuracy plus the WILDS post-loop metrics."""
    net = net.to(device).eval()
    total_correct, total_samples = 0, 0
    all_labels, all_preds, all_metadata = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Eval {split.split}"):
            images, labels, metadata = batch
            x, y = images.to(device), labels.to(device)
            outputs, _, _, _ = net(x)
            predictions = outputs.argmax(dim=1)
            total_correct += (predictions == y).sum().item()
            total_samples += y.size(0)
            all_labels.append(y.cpu())
            all_preds.append(outputs.cpu())
            all_metadata.extend(metadata)

    all_labels = torch.cat(all_labels)
    all_preds = torch.cat(all_preds)
    metrics = split.post_loop_metrics(all_labels, all_preds, all_metadata)
    metrics["acc"] = 100 * total_correct / total_samples
    net.train()
    return metrics
