"""Independent visual turn-based game; rules are private to the environment."""
import random

from PIL import Image, ImageDraw

from .actions import ActionCapabilities
from .core import Observation, Outcome


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7),
         (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(board):
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return None


class TicTacToe:
    """Agent X versus a seeded opponent; only screenshots and native outcomes leave the adapter."""
    allowed_keys = ()
    action_capabilities = ActionCapabilities((), ("click",), ("left",))

    def __init__(self):
        self.reset(0)

    def reset(self, seed):
        self.board = [None] * 9
        self.rng = random.Random(seed)
        self.tactical = seed % 2 == 0
        self.terminal = False

    def observe(self):
        image = Image.new("RGB", (300, 300), (224, 224, 224))
        draw = ImageDraw.Draw(image)
        for pos in (100, 200):
            draw.line((pos, 0, pos, 299), fill=(40, 48, 56), width=5)
            draw.line((0, pos, 299, pos), fill=(40, 48, 56), width=5)
        for index, mark in enumerate(self.board):
            x, y = (index % 3)*100, (index // 3)*100
            if mark == "X":
                draw.line((x+22, y+22, x+78, y+78), fill=(200, 48, 48), width=8)
                draw.line((x+78, y+22, x+22, y+78), fill=(200, 48, 48), width=8)
            elif mark == "O":
                draw.ellipse((x+20, y+20, x+80, y+80), outline=(40, 96, 208), width=8)
        return Observation.from_image(image)

    def _opponent_move(self):
        legal = [i for i, mark in enumerate(self.board) if mark is None]
        if self.tactical:
            for mark in ("O", "X"):
                for i in legal:
                    trial = self.board.copy()
                    trial[i] = mark
                    if winner(trial) == mark:
                        return i
        return self.rng.choice(legal)

    def _finish(self):
        result = winner(self.board)
        if result is not None or all(self.board):
            self.terminal = True
            return Outcome(1 if result == "X" else -1 if result == "O" else 0, True)
        return None

    def act(self, action):
        self.action_capabilities.authorize(action)
        if self.terminal:
            raise RuntimeError("Board game is already terminal")
        # Use the same normalized-to-pixel convention as Observation.pixels.
        x, y = (round(v*299) for v in action.point)
        if any(abs(v-line) <= 2 for v in (x, y) for line in (100, 200)):
            return Outcome(-1, False)
        cell = (y//100)*3 + x//100
        if self.board[cell] is not None:
            return Outcome(-1, False)
        self.board[cell] = "X"
        outcome = self._finish()
        if outcome is not None:
            return outcome
        self.board[self._opponent_move()] = "O"
        return self._finish() or Outcome(0, False)

    def close(self):
        pass
