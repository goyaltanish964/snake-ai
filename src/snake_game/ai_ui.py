"""Tkinter interface for watching the trained Snake DQN agent."""

from __future__ import annotations

import tkinter as tk

from .agent import DQNAgent
from .env import SnakeEnv
from .game import Status

COLOR_BG = "#eef3e6"
COLOR_TILE_A = "#cfe3b4"
COLOR_TILE_B = "#c2d9a3"
COLOR_SNAKE = "#2f6b2f"
COLOR_HEAD = "#1b4a1b"
COLOR_APPLE = "#d62f2f"


class SnakeAIApp:
    def __init__(
        self,
        root: tk.Tk,
        checkpoint_path: str = "checkpoints/best_model.pth",
        cols: int = 15,
        rows: int = 15,
        speed_ms: int = 180,
    ) -> None:

        import torch

        self.root = root
        self.speed_ms = speed_ms
        self.cols = cols
        self.rows = rows
        self.cell = max(12, min(40, 640 // max(cols, rows)))

        # Create environment and DQN agent.
        self.env = SnakeEnv(cols=cols, rows=rows)
        self.agent = DQNAgent()

        # Load trained model.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.agent.device,
            weights_only=True,
        )

        self.agent.policy_net.load_state_dict(checkpoint["policy_net"])
        self.agent.policy_net.eval()
        self.agent.epsilon = 0.0

        self.state, self.info = self.env.reset()

        self._job = None
        self.paused = False
        self.episode_over = False
        self.episode_number = 1

        # Window setup.
        root.title("Snake AI - Deep Q-Network")
        root.configure(bg=COLOR_BG)
        root.resizable(False, False)

        self.status_var = tk.StringVar(value="AI is playing")
        self.score_var = tk.StringVar(value="Score: 0")
        self.episode_var = tk.StringVar(value="Episode: 1")

        tk.Label(
            root,
            text="SNAKE AI - DEEP Q-NETWORK",
            bg=COLOR_BG,
            font=("Helvetica", 16, "bold"),
        ).pack(pady=(10, 5))

        tk.Label(
            root,
            textvariable=self.score_var,
            bg=COLOR_BG,
            font=("Helvetica", 13, "bold"),
        ).pack()

        tk.Label(
            root,
            textvariable=self.episode_var,
            bg=COLOR_BG,
            font=("Helvetica", 10),
        ).pack()

        self.canvas = tk.Canvas(
            root,
            width=cols * self.cell,
            height=rows * self.cell,
            highlightthickness=0,
            bg=COLOR_BG,
        )
        self.canvas.pack(padx=10, pady=8)

        tk.Label(
            root,
            textvariable=self.status_var,
            bg=COLOR_BG,
            font=("Helvetica", 11, "bold"),
        ).pack(pady=4)

        # Controls.
        controls = tk.Frame(root, bg=COLOR_BG)
        controls.pack(pady=5)

        self.pause_button = tk.Button(
            controls,
            text="Pause",
            width=10,
            command=self.toggle_pause,
        )
        self.pause_button.pack(side=tk.LEFT, padx=4)

        tk.Button(
            controls,
            text="Restart",
            width=10,
            command=self.restart,
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            controls,
            text="Quit",
            width=10,
            command=root.destroy,
        ).pack(side=tk.LEFT, padx=4)

        # Speed control.
        tk.Label(
            root,
            text="Game speed (milliseconds per move)",
            bg=COLOR_BG,
        ).pack()

        self.speed_scale = tk.Scale(
            root,
            from_=50,
            to=500,
            orient=tk.HORIZONTAL,
            length=220,
            bg=COLOR_BG,
            highlightthickness=0,
            command=self.change_speed,
        )
        self.speed_scale.set(speed_ms)
        self.speed_scale.pack(pady=(0, 8))

        root.bind("<space>", lambda _event: self.toggle_pause())
        root.bind("<Escape>", lambda _event: root.destroy())

        self._draw()
        self._schedule()

    def _schedule(self) -> None:
        if self._job is not None:
            self.root.after_cancel(self._job)
            self._job = None

        if not self.paused and not self.episode_over:
            self._job = self.root.after(self.speed_ms, self._tick)

    def _tick(self) -> None:
        self._job = None

        action = self.agent.select_action(self.state)

        self.state, reward, terminated, truncated, self.info = self.env.step(action)

        self.episode_over = terminated or truncated

        self._draw()

        if self.episode_over:
            if terminated and self.env.game.status is Status.WON:
                self.status_var.set("AI won! The board is full.")
            elif truncated:
                self.status_var.set("Episode ended: starvation limit.")
            else:
                self.status_var.set("Game over! Press Restart.")
        else:
            self._schedule()

    def _draw(self) -> None:
        game = self.env.game
        c = self.cell

        self.canvas.delete("all")
        self.score_var.set(f"Score: {game.score}")
        self.episode_var.set(f"Episode: {self.episode_number}")

        # Draw board.
        for x in range(game.cols):
            for y in range(game.rows):
                color = COLOR_TILE_A if (x + y) % 2 else COLOR_TILE_B

                self.canvas.create_rectangle(
                    x * c,
                    y * c,
                    (x + 1) * c,
                    (y + 1) * c,
                    fill=color,
                    width=0,
                )

        # Draw apple.
        if game.apple is not None:
            ax, ay = game.apple
            pad = c * 0.12

            self.canvas.create_oval(
                ax * c + pad,
                ay * c + pad,
                (ax + 1) * c - pad,
                (ay + 1) * c - pad,
                fill=COLOR_APPLE,
                width=0,
            )

        # Draw snake.
        pad = c * 0.06

        for i, (x, y) in enumerate(game.snake):
            self.canvas.create_rectangle(
                x * c + pad,
                y * c + pad,
                (x + 1) * c - pad,
                (y + 1) * c - pad,
                fill=COLOR_HEAD if i == 0 else COLOR_SNAKE,
                width=0,
            )

        # Draw end-of-episode overlay.
        if self.episode_over:
            w = game.cols * c
            h = game.rows * c

            self.canvas.create_rectangle(
                0,
                0,
                w,
                h,
                fill="black",
                stipple="gray50",
            )

            title = "AI WON!" if game.status is Status.WON else "GAME OVER"

            self.canvas.create_text(
                w / 2,
                h / 2 - 12,
                text=title,
                fill="white",
                font=("Helvetica", max(16, c), "bold"),
            )

            self.canvas.create_text(
                w / 2,
                h / 2 + 18,
                text="Press Restart for another episode",
                fill="white",
                font=("Helvetica", max(9, c // 2)),
            )

    def toggle_pause(self) -> None:
        if self.episode_over:
            return

        self.paused = not self.paused

        if self.paused:
            self.status_var.set("Paused")
            self.pause_button.config(text="Resume")

            if self._job is not None:
                self.root.after_cancel(self._job)
                self._job = None
        else:
            self.status_var.set("AI is playing")
            self.pause_button.config(text="Pause")
            self._schedule()

    def restart(self) -> None:
        if self._job is not None:
            self.root.after_cancel(self._job)
            self._job = None

        self.episode_number += 1
        self.paused = False
        self.episode_over = False

        self.state, self.info = self.env.reset()

        self.status_var.set("AI is playing")
        self.pause_button.config(text="Pause")

        self._draw()
        self._schedule()

    def change_speed(self, value: str) -> None:
        self.speed_ms = int(float(value))

        if not self.paused and not self.episode_over:
            self._schedule()


def run(
    checkpoint_path: str = "checkpoints/best_model.pth",
    cols: int = 15,
    rows: int = 15,
    speed_ms: int = 180,
) -> None:

    root = tk.Tk()

    SnakeAIApp(
        root,
        checkpoint_path=checkpoint_path,
        cols=cols,
        rows=rows,
        speed_ms=speed_ms,
    )

    root.mainloop()
