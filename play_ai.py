"""Launch the trained Snake AI graphical demonstration."""

from src.snake_game.ai_ui import run


if __name__ == "__main__":
    run(
        checkpoint_path="checkpoints/best_model.pth",
        cols=15,
        rows=15,
        speed_ms=180,
    )
