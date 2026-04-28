from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import Dataset

from paired_data_interface import PairedImageMaskDataset


@dataclass
class ScanNetPPTargetSample:
    sample_id: str
    target_index: int
    gt_index_in_query: Optional[int]
    is_occluded: bool
    pose_angle_deg: Optional[float] = None


class SingleTargetPairDataset(Dataset):
    """
    Thin wrapper that turns multi-mask paired samples into single-target training items.

    The wrapper is intentionally metadata-driven so we can later plug in:
    - occlusion labels
    - wide-baseline oversampling
    - curated hard-case subsets
    without rewriting the underlying image/mask loading path.
    """

    def __init__(self, base_dataset: PairedImageMaskDataset, target_records):
        self.base_dataset = base_dataset
        self.target_records = list(target_records)

    def __len__(self):
        return len(self.target_records)

    def __getitem__(self, index):
        record = self.target_records[index]
        sample = self.base_dataset[index]

        masks0 = sample["masks0"]
        target_mask = masks0[record.target_index]

        sample = dict(sample)
        sample["target_mask"] = target_mask
        sample["target_index"] = record.target_index
        sample["gt_index_in_query"] = record.gt_index_in_query
        sample["is_occluded"] = bool(record.is_occluded)
        sample["pose_angle_deg"] = record.pose_angle_deg
        sample["sample_id"] = record.sample_id
        return sample

    @staticmethod
    def collate_fn(batch):
        return {
            key: torch.stack([item[key] for item in batch])
            if torch.is_tensor(batch[0][key])
            else [item[key] for item in batch]
            for key in batch[0]
        }
