from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(split: str, img_size: int = 224):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ChestXrayDataset(Dataset):
    def __init__(self, csv_path: str | Path, split: str, img_size: int = 224):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = get_transforms(split=split, img_size=img_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(row["path"]) as im:
            image = im.convert("RGB")
        tensor = self.transform(image)
        target = torch.tensor(int(row["target"]), dtype=torch.float32)
        return tensor, target, row["path"]


def build_dataloaders(
    csv_path: str | Path = "data/splits_70_15_15.csv",
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224,
):
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = ChestXrayDataset(csv_path=csv_path, split=split, img_size=img_size)
        loader_kwargs = {
            "batch_size": batch_size,
            "shuffle": (split == "train"),
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
            loader_kwargs["persistent_workers"] = True
        loaders[split] = DataLoader(ds, **loader_kwargs)
    return loaders
