"""Race video: six agents fly the same evaluation episodes side by side.

    python make_race_video.py --out videos/race.mp4

Panels, left to right:
    top row:     random agent, linear Q-learning, tabular Q-learning
    bottom row:  heuristic controller, DQN, DQN with the ground-engine penalty
The rounds are the first evaluation episodes in order, not a selection. A panel is dimmed when its agent crashes.
The video runs in real time (50 fps). Once only one agent is still flying, it runs `--fast` times faster.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from lander.baselines import heuristic_policy, random_policy
from lander.common import EVAL_SEED_OFFSET, make_env
from record_videos import load_policy

FPS = 50
WIDTH, HEIGHT = 1920, 1080
PANEL_W, PANEL_H = 600, 400
COLS, ROWS = 3, 2
GAP_X = (WIDTH - COLS * PANEL_W) // (COLS + 1)
GAP_Y = (HEIGHT - ROWS * PANEL_H) // (ROWS + 1)
BORDER = 6
NAMES = ["Random agent", "Linear Q-learning", "Tabular Q-learning", "Hand-written controller", "DQN", "DQN + ground penalty"]
BACKGROUND = (16, 18, 28)
COLORS = [(150, 150, 160), (240, 180, 60), (235, 110, 70), (90, 170, 240), (150, 120, 245), (80, 210, 140)]


def load_agents(seed: int) -> list:
    def trained(method: str, group: str, checkpoint: str):
        run = Path("runs") / group / f"seed{seed}"
        return load_policy(method, run, run / "checkpoints" / checkpoint)

    return [
        random_policy(seed),
        trained("linear", "linear", "step_2000000.npy"),
        trained("qlearning", "qlearning", "step_5000000.npy"),
        heuristic_policy(),
        trained("dqn", "dqn", "step_500000.pt"),
        trained("dqn", "dqn_ground_any", "step_500000.pt"),
    ]


class Panel:
    """One agent playing one episode; keeps its last picture after the episode ends."""

    def __init__(self, policy, seed: int):
        self.policy, self.env = policy, make_env(render_mode="rgb_array")
        self.obs, _ = self.env.reset(seed=seed)
        self.done, self.total = False, 0.0
        self.picture = self.env.render()

    def step(self) -> None:
        self.obs, reward, terminated, truncated, _ = self.env.step(self.policy(self.obs))
        self.total += float(reward)
        self.done = terminated or truncated
        self.picture = self.env.render()
        if self.done:
            if terminated and reward == -100:
                self.picture = (self.picture * 0.35).astype(np.uint8)
            self.env.close()


def bold_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)


def make_background() -> np.ndarray:
    canvas = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    for i, color in enumerate(COLORS):
        x, y = panel_origin(i)
        canvas[y - BORDER:y + PANEL_H + BORDER, x - BORDER:x + PANEL_W + BORDER] = color
    image = Image.fromarray(canvas)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        x, y = panel_origin(i)
        ImageDraw.Draw(image).text((x + PANEL_W // 2, y - BORDER - 12), name, font=bold_font(42), fill=color, anchor="ms")
    return np.array(image)


def panel_origin(i: int) -> tuple[int, int]:
    row, col = divmod(i, COLS)
    return GAP_X + col * (PANEL_W + GAP_X), GAP_Y + row * (PANEL_H + GAP_Y)


def draw(canvas: np.ndarray, panels: list[Panel]) -> np.ndarray:
    for i, panel in enumerate(panels):
        x, y = panel_origin(i)
        canvas[y:y + PANEL_H, x:x + PANEL_W] = panel.picture
    return canvas


def title_card(first_frame: np.ndarray, title: str) -> np.ndarray:
    image = Image.fromarray((first_frame * 0.25).astype(np.uint8))
    ImageDraw.Draw(image).text((WIDTH // 2, HEIGHT // 2), title, font=bold_font(190), fill="white", anchor="mm")
    return np.asarray(image)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=0, help="training seed of the agents")
    p.add_argument("--title", default="AGENTS RACE")
    p.add_argument("--fast", type=int, default=4, help="speed-up once only one agent is still flying")
    p.add_argument("--hold", type=float, default=1.0, help="seconds to hold the end of each round")
    p.add_argument("--out", type=Path, default=Path("videos/race.mp4"))
    args = p.parse_args()

    agents = load_agents(args.seed)
    canvas = make_background()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=FPS, macro_block_size=1, quality=None,
                            output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"]) as video:
        for r in range(args.rounds):
            panels = [Panel(policy, EVAL_SEED_OFFSET + r) for policy in agents]
            draw(canvas, panels)
            if r == 0 and args.title:
                card = title_card(canvas, args.title)
                for _ in range(2 * FPS):
                    video.append_data(card)
            video.append_data(canvas)
            tick = 0
            while flying := [panel for panel in panels if not panel.done]:
                for panel in flying:
                    panel.step()
                tick += 1
                if len(flying) > 1 or tick % args.fast == 0:
                    video.append_data(draw(canvas, panels))
            draw(canvas, panels)
            for _ in range(int(args.hold * FPS)):
                video.append_data(canvas)
            print(f"round {r + 1}:", [round(panel.total) for panel in panels], flush=True)


if __name__ == "__main__":
    main()
