from dataclasses import dataclass

from torch.utils.data import Dataset


@dataclass
class HardCaseRecord:
    sample_id: str
    reason: str
    pose_angle_deg: float | None = None


class HardCasesDataset(Dataset):
    """
    Simple metadata-only dataset for tracking curated evaluation subsets.
    """

    def __init__(self, records):
        self.records = list(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]
