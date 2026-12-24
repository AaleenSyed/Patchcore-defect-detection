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
        raise NotImplementedError

    def __len__(self) -> int:
        """Return the number of images in this split."""
        raise NotImplementedError

    def __getitem__(self, index: int) -> dict:
        """Return one sample.

        Returns:
            dict with
                "image": float tensor (3, S, S)
                "label": int, 0 = good, 1 = defective
                "mask":  float tensor (1, S, S), 1 on defect pixels, all 0 if good
                "path":  str, path of the image file
        """
        raise NotImplementedError
