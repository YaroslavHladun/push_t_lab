from gym import spaces
from pusht_env.pusht_env import PushTEnv
import numpy as np
import cv2


class PushTImageEnv(PushTEnv):
    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}

    def __init__(
        self,
        legacy=False,
        block_cog=None,
        damping=None,
        render_size=96
    ):
        super().__init__(
            legacy=legacy,
            block_cog=block_cog,
            damping=damping,
            render_size=render_size,
            render_action=False
        )

        self.observation_space = spaces.Dict({
            'image': spaces.Box(
                low=0,
                high=1,
                shape=(3, render_size, render_size),
                dtype=np.float32
            ),
            'agent_pos': spaces.Box(
                low=0,
                high=self.window_size,
                shape=(2,),
                dtype=np.float32
            )
        })
        self.render_cache = None

    def _get_observation(self):
        rendered_image = super()._render_frame(mode='rgb_array')
        agent_position = np.array(self.agent.position)
        normalized_image = np.moveaxis(rendered_image.astype(np.float32) / 255, -1, 0)

        observation = {
            'image': normalized_image,
            'agent_pos': agent_position
        }

        if self.latest_action is not None:
            action = np.array(self.latest_action)
            action_coord = (action / 512 * 96).astype(np.int32)
            marker_size = int(8 / 96 * self.render_size)
            marker_thickness = int(1 / 96 * self.render_size)
            cv2.drawMarker(
                rendered_image, action_coord,
                color=(255, 0, 0),
                markerType=cv2.MARKER_CROSS,
                markerSize=marker_size,
                thickness=marker_thickness
            )

        self.render_cache = rendered_image
        return observation

    def render(self, mode):
        assert mode == 'rgb_array'

        if self.render_cache is None:
            self._get_observation()

        return self.render_cache
