# Push-T Environment and Dataset

A robotic manipulation environment where an agent pushes a T-shaped block to a target pose.

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Download the Push-T dataset from:
https://diffusion-policy.cs.columbia.edu/data/training/

Extract `pusht.zip` to the project directory.

The dataset contains:
- 25,650 samples across 206 episodes
- 96x96 RGB images
- 2D actions (target positions)
- 5D states (agent and block poses)
- 9 keypoints per frame
- Contact information

## Usage

### Running the Environment

```python
from pusht_env.pusht_env import PushTEnv

env = PushTEnv(render_size=96, render_action=False)
observation = env.reset()

for step in range(200):
    action = env.action_space.sample()
    observation, reward, done, info = env.step(action)
    env.render(mode='human')

    if done:
        break

env.close()
```

Run the demo script:
```bash
python run_pusht_demo.py
python run_pusht_demo.py interactive
```

### Loading the Dataset

```python
from pusht_dataset import PushTZarrDataset, create_pusht_dataloader

dataset = PushTZarrDataset('pusht/pusht_cchi_v7_replay.zarr')
print(f"Total samples: {len(dataset)}")
print(f"Episodes: {dataset.num_episodes}")

sample = dataset[0]
print(f"Image shape: {sample['image'].shape}")
print(f"Action shape: {sample['action'].shape}")

dataloader = create_pusht_dataloader(
    'pusht/pusht_cchi_v7_replay.zarr',
    batch_size=32,
    shuffle=True
)

for batch in dataloader:
    images = batch['image']
    actions = batch['action']
    break
```

## Environment Details

**Observation Space:** Box(5,) - [agent_x, agent_y, block_x, block_y, block_angle]

**Action Space:** Box(2,) - [target_x, target_y]

**Reward:** Coverage ratio of T-block with target pose (0 to 1)

**Success Threshold:** 95% coverage

## Project Structure

```
.
├── pusht_env/              # Environment implementation
│   ├── pusht_env.py        # Main environment
│   ├── pymunk_override.py  # Custom rendering
│   └── ...
├── pusht_dataset.py        # PyTorch dataset class
├── main.py                 # Training script example
├── run_pusht_demo.py       # Demo script
└── requirements.txt        # Dependencies
```
