from typing import Dict, Optional
from gym import spaces
from pusht_env.pusht_env import PushTEnv
from pusht_env.pymunk_keypoint_manager import PymunkKeypointManager
import numpy as np


class PushTKeypointsEnv(PushTEnv):
    def __init__(
        self,
        legacy=False,
        block_cog=None,
        damping=None,
        render_size=96,
        keypoint_visible_rate=1.0,
        agent_keypoints=False,
        draw_keypoints=False,
        reset_to_state=None,
        render_action=True,
        local_keypoint_map: Dict[str, np.ndarray]=None,
        color_map: Optional[Dict[str, np.ndarray]]=None
    ):
        super().__init__(
            legacy=legacy,
            block_cog=block_cog,
            damping=damping,
            render_size=render_size,
            reset_to_state=reset_to_state,
            render_action=render_action
        )

        if local_keypoint_map is None:
            default_params = self.genenerate_keypoint_manager_params()
            local_keypoint_map = default_params['local_keypoint_map']
            color_map = default_params['color_map']

        dimension_block_keypoints = np.prod(local_keypoint_map['block'].shape)
        dimension_agent_keypoints = np.prod(local_keypoint_map['agent'].shape)
        dimension_agent_position = 2

        dimension_observation = dimension_block_keypoints
        if agent_keypoints:
            dimension_observation += dimension_agent_keypoints
        else:
            dimension_observation += dimension_agent_position

        dimension_full_observation = dimension_observation * 2

        observation_space_low = np.zeros((dimension_full_observation,), dtype=np.float64)
        observation_space_high = np.full_like(observation_space_low, self.window_size)
        observation_space_high[dimension_observation:] = 1.

        self.observation_space = spaces.Box(
            low=observation_space_low,
            high=observation_space_high,
            shape=observation_space_low.shape,
            dtype=np.float64
        )

        self.keypoint_visible_rate = keypoint_visible_rate
        self.agent_keypoints = agent_keypoints
        self.draw_keypoints = draw_keypoints
        self.kp_manager = PymunkKeypointManager(
            local_keypoint_map=local_keypoint_map,
            color_map=color_map
        )
        self.draw_kp_map = None

    @classmethod
    def genenerate_keypoint_manager_params(cls):
        environment = PushTEnv()
        keypoint_manager = PymunkKeypointManager.create_from_pusht_env(environment)
        return keypoint_manager.kwargs

    def _get_observation(self):
        objects_map = {'block': self.block}
        if self.agent_keypoints:
            objects_map['agent'] = self.agent

        keypoints_map = self.kp_manager.get_keypoints_global(
            pose_map=objects_map,
            is_obj=True
        )
        keypoints = np.concatenate(list(keypoints_map.values()), axis=0)

        num_keypoints = keypoints.shape[0]
        keypoints_are_visible = (
            self.np_random.random(size=(num_keypoints,)) < self.keypoint_visible_rate
        )
        keypoints_mask = np.repeat(keypoints_are_visible[:, None], 2, axis=1)

        visible_keypoints = keypoints.copy()
        visible_keypoints[~keypoints_are_visible] = 0

        draw_keypoints_map = {
            'block': visible_keypoints[:len(keypoints_map['block'])]
        }
        if self.agent_keypoints:
            draw_keypoints_map['agent'] = visible_keypoints[len(keypoints_map['block']):]
        self.draw_kp_map = draw_keypoints_map

        observation = keypoints.flatten()
        observation_mask = keypoints_mask.flatten()

        if not self.agent_keypoints:
            agent_position = np.array(self.agent.position)
            observation = np.concatenate([observation, agent_position])
            observation_mask = np.concatenate([
                observation_mask,
                np.ones((2,), dtype=bool)
            ])

        full_observation = np.concatenate([
            observation,
            observation_mask.astype(observation.dtype)
        ], axis=0)

        return full_observation

    def _render_frame(self, mode):
        image = super()._render_frame(mode)
        if self.draw_keypoints:
            self.kp_manager.draw_keypoints(
                image,
                self.draw_kp_map,
                radius=int(image.shape[0]/96)
            )
        return image
