"""
manual_control.py

Interactive manual controller for testing the GymForager environment.

This script provides a simple keyboard-based interface for:
    - visually inspecting the environment
    - verifying reset / step / render behavior
    - recording manual rollouts as video

Controls
--------
Arrow keys:
    Move the agent in 2D
ESC:
    Quit the program
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import numpy as np
import pygame
import pygame.freetype

from .env import GymForager
from .constants import EnvParams


class ManualControl:
    """
    Keyboard-based manual controller for GymForager.

    Parameters
    ----------
    env:
        Environment instance.
    env_params:
        Environment parameter object.
    save_video:
        Whether to save rendered frames as a video or GIF.
    video_path:
        Output directory for saved rollouts.
    video_format:
        Output format (".mp4" or ".gif").
    video_fps:
        Frame rate used for saved videos.
    """

    def __init__(
        self,
        env: GymForager,
        env_params: EnvParams,
        save_video: bool = False,
        video_path: Optional[str] = None,
        video_format: str = ".mp4",
        video_fps: int = 8,
    ):
        self.env = env
        self.env_params = env_params

        self.save_video = save_video
        self.video_path = video_path
        self.video_format = video_format
        self.video_fps = video_fps

        self.frames = [] if self.save_video else None

        # JIT-compiled reset / step for consistency with training usage.
        self._reset = jax.jit(self.env.reset)
        self._step = jax.jit(self.env.step)

        self._key = jax.random.PRNGKey(114)

        self.window = None
        self.clock = None
        self.render_size = None
        self.closed = False

        self.obs = None
        self.state = None
        self.reward = 0.0
        self.terminal = False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> None:
        """
        Render the current observation to a pygame window.

        This manual controller is intended for RGB observations.
        """
        if self.obs is None:
            return

        img = np.asarray(self.obs)

        if img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError(
                "ManualControl expects RGB observations with shape [H, W, 3]. "
                "Use obs_type_key='rgb_array' when creating the environment."
            )

        img = img.astype(np.uint8)

        if self.save_video:
            self.frames.append(img.copy())

        # Pygame expects [W, H, C]
        img = np.transpose(img, axes=(1, 0, 2))

        if self.render_size is None:
            self.render_size = img.shape[:2]

        if self.window is None:
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.render_size[0], self.render_size[1])
            )
            pygame.display.set_caption("GymForager Manual Control")

        if self.clock is None:
            self.clock = pygame.time.Clock()

        surf = pygame.surfarray.make_surface(img)

        # Add a simple white background and footer text.
        offset = int(surf.get_size()[0] * 0.1)
        bg = pygame.Surface(
            (int(surf.get_size()[0] + offset), int(surf.get_size()[1] + offset))
        )
        bg = bg.convert()
        bg.fill((255, 255, 255))
        bg.blit(surf, (offset // 2, 0))
        bg = pygame.transform.smoothscale(bg, (self.render_size[0], self.render_size[1]))

        font_size = 16
        status_text = f"Step: {int(self.state.time)} | Reward: {float(self.reward):.3f}"
        font = pygame.freetype.SysFont(pygame.font.get_default_font(), font_size)

        text_rect = font.get_rect(status_text, size=font_size)
        text_rect.center = bg.get_rect().center
        text_rect.y = int(bg.get_height() - font_size * 1.5)
        font.render_to(bg, text_rect, status_text, size=font_size)

        self.window.blit(bg, (0, 0))
        pygame.event.pump()
        self.clock.tick(30)
        pygame.display.flip()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Start the blocking manual-control loop.
        """
        self.reset()

        while not self.closed:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return

            keyboard = pygame.key.get_pressed()
            action = self.key_handler(keyboard)

            if self.closed:
                break

            self.step(action)

    # ------------------------------------------------------------------
    # Environment interaction
    # ------------------------------------------------------------------

    def step(self, action: np.ndarray) -> None:
        """
        Advance the environment by one step.
        """
        self._key, step_key = jax.random.split(self._key)
        self.obs, self.state, self.reward, self.terminal, _ = self._step(
            step_key,
            self.state,
            jnp.asarray(action, dtype=jnp.float32),
            self.env_params,
        )

        if self.terminal:
            print(
                f"Done: {bool(self.terminal)} | "
                f"Reward: {float(self.reward):.4f}"
            )
            self.reset()
        else: 
            self.render()

    def reset(self) -> None:
        """
        Reset the environment.
        """
        print("Reset")
        self._key, reset_key = jax.random.split(self._key)
        self.obs, self.state = self._reset(reset_key, self.env_params)
        self.reward = 0.0
        self.terminal = False
        print(self.state.preys)
        self.render()



    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def key_handler(self, key) -> np.ndarray:
        """
        Convert keyboard state into a 2D continuous action.

        Returns
        -------
        action:
            NumPy array [left_right, up_down]
        """
        up_down = 0
        left_right = 0

        if key[pygame.K_UP]:
            up_down = -1
        if key[pygame.K_DOWN]:
            up_down = 1
        if key[pygame.K_LEFT]:
            left_right = -1
        if key[pygame.K_RIGHT]:
            left_right = 1

        if key[pygame.K_ESCAPE]:
            self.close()
            return np.array([0.0, 0.0], dtype=np.float32)

        return np.array([left_right, up_down], dtype=np.float32)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """
        Close the window and optionally save the recorded rollout.
        """
        if self.closed:
            return

        self.closed = True

        if self.window is not None:
            pygame.quit()

        if self.save_video:
            assert self.video_path is not None
            os.makedirs(self.video_path, exist_ok=True)

            save_path = os.path.join(
                self.video_path,
                f"manual_control_rollout{self.video_format}",
            )

            if self.video_format == ".mp4":
                iio.imwrite(
                    save_path,
                    self.frames,
                    format_hint=".mp4",
                    fps=self.video_fps,
                )
            elif self.video_format == ".gif":
                iio.imwrite(
                    save_path,
                    self.frames,
                    format_hint=".gif",
                    duration=(1000 * 1 / self.video_fps),
                    loop=10,
                )
            else:
                raise RuntimeError(
                    "Unknown video format. Use '.mp4' or '.gif'."
                )

        print("Manual control closed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-path", type=str, default=".")
    parser.add_argument("--video-format", type=str, default=".mp4", choices=(".mp4", ".gif"))
    parser.add_argument("--video-fps", type=int, default=5)

    parser.add_argument("--prey-num", type=int, default=2)
    parser.add_argument("--obs-type", type=str, default="rgb_array")
    parser.add_argument("--friction", type=float, default=0)
    parser.add_argument("--task-type", type=str, default="normal")
    parser.add_argument("--x_pixels", type=int, default="1920")
    parser.add_argument("--y_pixels", type=int, default="1080")
    parser.add_argument("--slowest-speed", type=int, default=10)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    env = GymForager(
        prey_num=args.prey_num,
        obs_type_key=args.obs_type,
        friction=args.friction,
        task_type=args.task_type,
        x_pixels=args.x_pixels,
        y_pixels=args.y_pixels,
        prey_slowest_speed=args.slowest_speed
    )
    env_params = env.default_params
    controller = ManualControl(
        env=env,
        env_params=env_params,
        save_video=args.save_video,
        video_path=args.video_path,
        video_format=args.video_format,
        video_fps=args.video_fps,
    )
    controller.start()


if __name__ == "__main__":
    main()