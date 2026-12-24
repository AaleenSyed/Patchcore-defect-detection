import torch
from PIL import Image
from torchvision.transforms import v2
from pathlib import Path
from torch.utils.data import Dataset


class MVTecDataset(Dataset):
    """One category of MVTec AD, for example "bottle".

    Images are resized to resize_size, centre cropped to image_size and normalized
    with the ImageNet mean and std. Masks get the same resize and crop, but with
    nearest-neighbour resizing so they stay 0 or 1.
    """

    def __init__(
        self,
        root: Path,
        category: str,
        split: str,
        resize_size: int = 256,
        image_size: int = 224,
    ) -> None:
        """
        Args:
            root: folder that contains the category folders.
            category: for example "bottle".
            split: "train" (good images only) or "test" (good and defective).
            resize_size: side length after the resize.
            image_size: side length after the centre crop, called S below.
        """
        self.root = root
        self.category = category
        self.split = split
        self.resize_size = resize_size
        self.image_size = image_size

        folder = root / category / split
        self.items = sorted(folder.glob("*/*.png"))

        self.image_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(resize_size),
                v2.CenterCrop(image_size),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.mask_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(resize_size, interpolation=v2.InterpolationMode.NEAREST),
                v2.CenterCrop(image_size),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self) -> int:
        """Return the number of images in this split."""
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        """Return one sample.

        Returns:
            dict with
                "image": float tensor (3, S, S)
                "label": int, 0 = good, 1 = defective
                "mask":  float tensor (1, S, S), 1 on defect pixels, all 0 if good
                "path":  str, path of the image file
        """
        item = self.items[index]
        label = 0 if item.parent.name == "good" else 1
        if label == 0:
            mask = torch.zeros(1, self.image_size, self.image_size)
        else:
            name = f"{item.stem}_mask.png"
            mask_path = self.root / self.category / "ground_truth" / item.parent.name / name
            mask = Image.open(mask_path).convert("L")
            mask = self.mask_transform(mask)
        image = Image.open(item).convert("RGB")
        image = self.image_transform(image)
        return {"image": image, "label": label, "mask": mask, "path": str(item)}
