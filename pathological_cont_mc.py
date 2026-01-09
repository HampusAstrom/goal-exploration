from gymnasium.envs.classic_control.mountain_car import MountainCarEnv
import numpy as np
from typing import Optional

import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import DependencyNotInstalled
from gymnasium.envs.classic_control import utils
from gymnasium.envs.registration import register

from pathological_mc import PathologicalMountainCarEnv

register(
    # unique identifier for the env `name-version`
    id="PathologicalContinuousMountainCar-v1.0",
    # path to the class for creating the env
    # Note: entry_point also accept a class as input (and not only a string)
    entry_point="pathological_cont_mc:PathologicalContinuousMountainCarEnv",
    # Max number of steps per episode, using a `TimeLimitWrapper`
    max_episode_steps=300,
)

class PathologicalContinuousMountainCarEnv(PathologicalMountainCarEnv):

    def __init__(self,
                 shift_inclination = -0.15,
                 terminate = False,
                 render_mode: Optional[str] = None,
                 goal_velocity=0):
        super().__init__(shift_inclination=shift_inclination,
                         terminate=terminate,
                         render_mode=render_mode,
                         goal_velocity=goal_velocity)

        self.min_action = -1
        self.max_action = 1

        self.action_space = spaces.Box(
            low=self.min_action, high=self.max_action, dtype=np.float32
        )

    def step(self, action: float):
        # for now we just clip it
        # assert self.action_space.contains(
        #     action
        # ), f"{action!r} ({type(action)}) invalid"

        # clip and map action from -1 - 2 to 0 - 2 so we can resuse rest of method as is
        action = float(np.clip(action + 1, 0, 2,))

        position, velocity = self.state
        velocity += (action - 1) * self.force + \
            (np.cos(3 * position) + self.shift_inclination) * (-self.gravity)
        velocity = np.clip(velocity, -self.max_speed, self.max_speed)
        position += velocity
        position = np.clip(position, self.min_position, self.max_position)

        self.counter += 1

        terminated = False
        reward = -1.0
        if position >= self.goal_position and velocity >= self.goal_velocity:
            reward = 10
            if self.terminate:
                terminated = True
        if position <= self.goal_position_left and -velocity >= self.goal_velocity:
            reward = 500
            if self.terminate:
                terminated = True

        self.state = (position, velocity)
        #print(f"Action: {action}\n Position: {position}\n Velocity: {velocity}")
        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return np.array(self.state, dtype=np.float32), reward, terminated, False, {}