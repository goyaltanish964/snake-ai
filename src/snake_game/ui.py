"""Tkinter front end (tkinter ships with Python, no extra install needed)."""

from __future__ import annotations

import tkinter as tk

from .game import Game, Status, Turn

COLOR_BG = "#eef3e6"
COLOR_TILE_A = "#cfe3b4"
COLOR_TILE_B = "#c2d9a3"
COLOR_SNAKE = "#2f6b2f"
COLOR_HEAD = "#1b4a1b"
COLOR_APPLE = "#d62f2f"


class SnakeApp:
    def __init__(self, root: tk.Tk, cols: int, rows: int, speed_ms: int) -> None:
        self.root = root
        self.game = Game(cols, rows)
        self.speed_ms = speed_ms
        self.cell = max(12, min(40, 640 // max(cols, rows)))
        self._job = None

        root.title("Snake")
        root.configure(bg=COLOR_BG)
        root.resizable(False, False)

        self.score_var = tk.StringVar()
        tk.Label(
            root, textvariable=self.score_var, bg=COLOR_BG, font=("Helvetica", 14, "bold")
        ).pack(pady=(8, 2))

        self.canvas = tk.Canvas(
            root,
            width=cols * self.cell,
            height=rows * self.cell,
            highlightthickness=0,
            bg=COLOR_BG,
        )
        self.canvas.pack(padx=10, pady=(0, 6))

        tk.Label(
            root,
            text="Left / A: turn left    Right / D: turn right    Space: restart    Esc: quit",
            bg=COLOR_BG,
            font=("Helvetica", 9),
        ).pack(pady=(0, 8))

        for key in ("<Left>", "<a>", "<A>"):
            root.bind(key, lambda _e: self.game.turn(Turn.LEFT))
        for key in ("<Right>", "<d>", "<D>"):
            root.bind(key, lambda _e: self.game.turn(Turn.RIGHT))
        root.bind("<space>", lambda _e: self.restart())
        root.bind("<Escape>", lambda _e: root.destroy())

        self._draw()
        self._schedule()

    def restart(self) -> None:
        self.game.reset()
        self._draw()
        self._schedule()

    def _schedule(self) -> None:
        if self._job is not None:
            self.root.after_cancel(self._job)
        self._job = self.root.after(self.speed_ms, self._tick)

    def _tick(self) -> None:
        self._job = None
        self.game.step()
        self._draw()
        if not self.game.is_over:
            self._schedule()

    def _draw(self) -> None:
        g, c = self.game, self.cell
        self.canvas.delete("all")
        self.score_var.set(f"Score: {g.score}")

        for x in range(g.cols):
            for y in range(g.rows):
                color = COLOR_TILE_A if (x + y) % 2 else COLOR_TILE_B
                self.canvas.create_rectangle(
                    x * c, y * c, (x + 1) * c, (y + 1) * c, fill=color, width=0
                )

        if g.apple:
            ax, ay = g.apple
            pad = c * 0.12
            self.canvas.create_oval(
                ax * c + pad, ay * c + pad, (ax + 1) * c - pad, (ay + 1) * c - pad,
                fill=COLOR_APPLE, width=0,
            )

        pad = c * 0.06
        for i, (x, y) in enumerate(g.snake):
            self.canvas.create_rectangle(
                x * c + pad, y * c + pad, (x + 1) * c - pad, (y + 1) * c - pad,
                fill=COLOR_HEAD if i == 0 else COLOR_SNAKE, width=0,
            )

        if g.is_over:
            w, h = g.cols * c, g.rows * c
            self.canvas.create_rectangle(0, 0, w, h, fill="black", stipple="gray50")
            title = "You filled the grid!" if g.status is Status.WON else "Game over"
            self.canvas.create_text(
                w / 2, h / 2 - 12, text=title, fill="white",
                font=("Helvetica", max(16, c), "bold"),
            )
            self.canvas.create_text(
                w / 2, h / 2 + 18, text="Press Space to play again", fill="white",
                font=("Helvetica", max(10, c // 2)),
            )


def run(cols: int, rows: int, speed_ms: int) -> None:
    root = tk.Tk()
    SnakeApp(root, cols, rows, speed_ms)
    root.mainloop()
