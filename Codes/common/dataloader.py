"""DataModule.

Identical to DCGAT's datamodule/dataloader_GAT.py except that the training
loader shuffles. The released version passes shuffle=False (with an inline
"# shuffle = False" comment), which - combined with graphs built inside each
minibatch - means every entity sees the same fixed neighbourhood every epoch.
With graph_mode='global' the graph no longer depends on batch composition,
so shuffling is both safe and correct.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


class PairDataset(Dataset):
    def __init__(self, drug, target, DTI):
        self.drug = drug
        self.target = target
        self.DTI = DTI

    def __getitem__(self, index):
        y = self.DTI.iloc[index, 2]
        drug_index = self.DTI.iloc[index, 0]
        target_index = self.DTI.iloc[index, 1]
        x1 = self.drug.iloc[drug_index].values
        x2 = self.target.iloc[target_index].values
        return (torch.tensor(x1).float(), torch.tensor(x2).float(),
                torch.tensor(y).float(), drug_index, target_index)

    def __len__(self):
        return len(self.DTI)


class UNIDataModule(pl.LightningDataModule):
    def __init__(self, config, dataset, dm_cfg, splitting, serializer):
        super().__init__()
        self.X_drug = dataset['X_drug']
        self.X_target = dataset['X_target']
        self.train_ind = dataset['train']
        self.val_ind = dataset['val']
        self.test_ind = dataset['test']
        self.batch_size = dm_cfg['batch_size']
        self.num_workers = dm_cfg['num_workers']
        self.shuffle_train = dm_cfg.get('shuffle_train', True)
        self.config = config

    def setup(self, stage=None):
        self.train_dataset = PairDataset(self.X_drug, self.X_target, self.train_ind)
        self.val_dataset = PairDataset(self.X_drug, self.X_target, self.val_ind)
        self.test_dataset = PairDataset(self.X_drug, self.X_target, self.test_ind)

    def _loader(self, ds, shuffle, drop_last):
        return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=True,
                          drop_last=drop_last, persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader(self.train_dataset, self.shuffle_train, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False, False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, False, False)
