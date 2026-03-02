import torch
from torch.utils.data import Dataset
import numpy as np

class SequenceDataset(Dataset):
    def __init__(self, X, y, seq_len=25):
        self.X = X
        self.y = y
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.seq_len]
        y_label = self.y[idx + self.seq_len - 1]

        # Safety checks
        if np.isnan(x_seq).any():
            x_seq = np.nan_to_num(x_seq)

        return (
            torch.tensor(x_seq, dtype=torch.float32),
            torch.tensor(y_label, dtype=torch.float32)
        )