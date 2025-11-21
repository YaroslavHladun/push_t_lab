#!/usr/bin/env python3

from typing import Dict, Optional
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import zarr


class PushTZarrDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        normalize_images: bool = True,
        image_transform: Optional[callable] = None
    ):
        self.dataset_path = Path(dataset_path)
        self.normalize_images = normalize_images
        self.image_transform = image_transform

        self.zarr_root = zarr.open(str(self.dataset_path), mode='r')
        self.data = self.zarr_root['data']
        self.meta = self.zarr_root['meta']

        self.episode_ends = self.meta['episode_ends'][:]
        self.total_samples = len(self.data['action'])

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        image = self.data['img'][index]
        action = self.data['action'][index]
        state = self.data['state'][index]
        keypoint = self.data['keypoint'][index]
        n_contacts = self.data['n_contacts'][index]

        if self.normalize_images and image.max() > 1.0:
            image = image / 255.0

        if self.image_transform is not None:
            image = self.image_transform(image)

        sample = {
            'image': torch.from_numpy(image).float(),
            'action': torch.from_numpy(action).float(),
            'state': torch.from_numpy(state).float(),
            'keypoint': torch.from_numpy(keypoint).float(),
            'n_contacts': torch.from_numpy(n_contacts).float(),
            'index': torch.tensor(index, dtype=torch.long)
        }

        return sample

    def get_episode_index(self, sample_index: int) -> int:
        episode_index = np.searchsorted(self.episode_ends, sample_index, side='right')
        return int(episode_index)

    def get_episode_start_end(self, episode_index: int) -> tuple[int, int]:
        if episode_index < 0 or episode_index >= len(self.episode_ends):
            raise ValueError(f"Episode index {episode_index} out of range [0, {len(self.episode_ends)})")

        episode_start = 0 if episode_index == 0 else self.episode_ends[episode_index - 1]
        episode_end = self.episode_ends[episode_index]

        return int(episode_start), int(episode_end)

    def get_episode_length(self, episode_index: int) -> int:
        start, end = self.get_episode_start_end(episode_index)
        return end - start

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ends)

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return tuple(self.data['img'].shape[1:])

    @property
    def action_dim(self) -> int:
        return self.data['action'].shape[1]

    @property
    def state_dim(self) -> int:
        return self.data['state'].shape[1]

    @property
    def num_keypoints(self) -> int:
        return self.data['keypoint'].shape[1]


def create_pusht_dataloader(
    dataset_path: str,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    **dataset_kwargs
) -> torch.utils.data.DataLoader:
    dataset = PushTZarrDataset(dataset_path, **dataset_kwargs)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    return dataloader


if __name__ == "__main__":
    dataset_path = "pusht/pusht_cchi_v7_replay.zarr"

    print("Loading dataset...")
    dataset = PushTZarrDataset(dataset_path)

    print(f"Total samples: {len(dataset)}")
    print(f"Number of episodes: {dataset.num_episodes}")
    print(f"Image shape: {dataset.image_shape}")
    print(f"Action dimension: {dataset.action_dim}")
    print(f"State dimension: {dataset.state_dim}")
    print(f"Number of keypoints: {dataset.num_keypoints}")
    print()

    sample = dataset[0]
    print("Sample 0:")
    for key, value in sample.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
    print()

    episode_idx = dataset.get_episode_index(0)
    start, end = dataset.get_episode_start_end(episode_idx)
    length = dataset.get_episode_length(episode_idx)
    print(f"Episode {episode_idx}: start={start}, end={end}, length={length}")
