"""ChatGPT wrote this to make GUI
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional
import random
import numpy as np
import pygame

from rlAgent import RLAgent, board_to_state_key  # e.g. rl_agent.py
from ticTacToe import GameState, check_game_state  # e.g. ticTacToe.py

# ------------- Paths for trained models -------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_X_PATH = BASE_DIR / "models" / "agent_x.pkl"
MODEL_O_PATH = BASE_DIR / "models" / "agent_o.pkl"

# ------------- Pygame constants -------------

WINDOW_SIZE = 600
BOARD_SIZE = 3
CELL_SIZE = WINDOW_SIZE // BOARD_SIZE

LINE_COLOR = (0, 0, 0)
BG_COLOR = (240, 240, 240)
X_COLOR = (220, 50, 50)
O_COLOR = (50, 80, 200)
HIGHLIGHT_COLOR = (200, 200, 255)

FPS = 60


class Mode:
    HUMAN_VS_HUMAN = "Human vs Human"
    HUMAN_VS_RANDOM = "Human vs Random AI"
    HUMAN_VS_SMART = "Human vs Smart AI"


class TicTacToeGame:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("RL Tic-Tac-Toe (Pygame)")
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE + 80))
        self.clock = pygame.time.Clock()
        self.font_big = pygame.font.SysFont(None, 72)
        self.font_small = pygame.font.SysFont(None, 28)
        self.start_mode = "random" # x, o, or random
        self.scores_hvh = {"X": 0, "O": 0, "T": 0}
        self.scores_hvai = {"W": 0, "L": 0, "T": 0}  # for HvRandom / HvSmart, combined

        # Board: 1 = X, -1 = O, 0 = empty
        self.board = np.zeros((3, 3), dtype=int)
        self.current_symbol = 1  # X goes first
        self.game_over = False
        self.status_text = ""

        # who is human?
        self.human_symbol = 1  # human as X by default

        # mode
        self.mode = Mode.HUMAN_VS_SMART

        # RL agents (greedy, no learning)
        self.agent_x: Optional[RLAgent] = None
        self.agent_o: Optional[RLAgent] = None
        self._load_agents()

        # start fresh
        self._reset_board()

    # ---------- Agent loading ----------

    def _load_agents(self) -> None:
        # X agent
        if MODEL_X_PATH.exists():
            self.agent_x = RLAgent(symbol=1, eps=0.0, alpha=0.0)
            try:
                self.agent_x.load(MODEL_X_PATH)
                print(f"Loaded X model from {MODEL_X_PATH}")
            except Exception as exc:
                print(f"Failed to load X model: {exc}")
                self.agent_x = None
        else:
            print(f"No X model at {MODEL_X_PATH}; X will play randomly.")
            self.agent_x = None

        # O agent
        if MODEL_O_PATH.exists():
            self.agent_o = RLAgent(symbol=-1, eps=0.0, alpha=0.0)
            try:
                self.agent_o.load(MODEL_O_PATH)
                print(f"Loaded O model from {MODEL_O_PATH}")
            except Exception as exc:
                print(f"Failed to load O model: {exc}")
                self.agent_o = None
        else:
            print(f"No O model at {MODEL_O_PATH}; O will play randomly.")
            self.agent_o = None

    # ---------- Game control ----------

    def _reset_board(self) -> None:
        self.board.fill(0)
        self.game_over = False

        # who starts?
        if self.start_mode == "x":
            self.current_symbol = 1
        elif self.start_mode == "o":
            self.current_symbol = -1
        else:  # "random"
            self.current_symbol = random.choice((1, -1))

        self.status_text = f"{self.mode}. {'X' if self.current_symbol == 1 else 'O'} to move."

        if self.agent_x is not None:
            self.agent_x.start_episode()
        if self.agent_o is not None:
            self.agent_o.start_episode()

        # if mode is vs AI and AI starts, let AI move first
        if self.mode != Mode.HUMAN_VS_HUMAN and self.current_symbol != self.human_symbol:
            self._ai_move_if_needed()


    def _switch_mode(self, mode: str) -> None:
        self.mode = mode
        # default: human is X; can toggle later with key if you want
        self.human_symbol = 1
        self._reset_board()

    # ---------- Input handling ----------

    def _handle_mouse_click(self, pos: tuple[int, int]) -> None:
        if self.game_over:
            return

        x, y = pos
        if y > WINDOW_SIZE:
            # click in message area, ignore
            return

        row = y // CELL_SIZE
        col = x // CELL_SIZE
        if not (0 <= row < 3 and 0 <= col < 3):
            return

        if self.board[row, col] != 0:
            return

        # whose turn is it?
        if self.mode == Mode.HUMAN_VS_HUMAN:
            # both players human, just place current symbol
            self.board[row, col] = self.current_symbol
            self._after_move()
            return

        # one-side AI modes
        if self.current_symbol == self.human_symbol:
            # human's turn
            self.board[row, col] = self.current_symbol
            self._after_move()
        else:
            # clicked during AI turn → ignore
            return

    # ---------- Move logic ----------

    def _after_move(self) -> None:
        result = check_game_state(self.board)
        if result != GameState.ONGOING:
            self.game_over = True

            if self.mode == Mode.HUMAN_VS_HUMAN:
                if result == GameState.TIE:
                    self.scores_hvh["T"] += 1
                    self.status_text = "Game over: Tie."
                elif result == GameState.X:
                    self.scores_hvh["X"] += 1
                    self.status_text = "Game over: X wins."
                elif result == GameState.O:
                    self.scores_hvh["O"] += 1
                    self.status_text = "Game over: O wins."
            else:
                # human vs AI modes
                if result == GameState.TIE:
                    self.scores_hvai["T"] += 1
                    self.status_text = "Game over: Tie."
                else:
                    # determine if human won
                    winner_symbol = 1 if result == GameState.X else -1
                    if winner_symbol == self.human_symbol:
                        self.scores_hvai["W"] += 1
                        self.status_text = "Game over: Human wins."
                    else:
                        self.scores_hvai["L"] += 1
                        self.status_text = "Game over: Computer wins."

            return

        # Not terminal: switch and maybe call AI
        self.current_symbol = -self.current_symbol
        if not self.game_over:
            self._ai_move_if_needed()


    def _ai_move_if_needed(self) -> None:
        """If mode uses AI and it's AI's turn, pick and play a move."""
        if self.game_over:
            return

        if self.mode == Mode.HUMAN_VS_HUMAN:
            return

        # HUMAN_VS_RANDOM or HUMAN_VS_SMART
        if self.current_symbol == self.human_symbol:
            # human's turn
            return

        # now AI's turn
        if self.mode == Mode.HUMAN_VS_RANDOM:
            empties = np.argwhere(self.board == 0)
            if empties.size == 0:
                return
            r, c = empties[np.random.randint(len(empties))]
            row, col = int(r), int(c)
        else:  # HUMAN_VS_SMART
            ai_symbol = self.current_symbol
            agent = self.agent_x if ai_symbol == 1 else self.agent_o

            if agent is not None and board_to_state_key(self.board) in agent.q:
                state_key = board_to_state_key(self.board)
                q_sa = agent.q[state_key]
                legal_actions = [
                    (r, c)
                    for r in range(3)
                    for c in range(3)
                    if self.board[r, c] == 0
                ]
                # fallback if something weird
                if not legal_actions:
                    return
                best_val = max(q_sa.get(a, 0.0) for a in legal_actions)
                best_actions = [a for a in legal_actions if q_sa.get(a, 0.0) == best_val]
                row, col = best_actions[0]
            else:
                # no model / unseen state → random
                empties = np.argwhere(self.board == 0)
                if empties.size == 0:
                    return
                r, c = empties[np.random.randint(len(empties))]
                row, col = int(r), int(c)

        self.board[row, col] = self.current_symbol
        self._after_move()

    # ---------- Drawing ----------

    def _draw_grid(self) -> None:
        self.screen.fill(BG_COLOR)

        # grid lines
        for i in range(1, BOARD_SIZE):
            x = i * CELL_SIZE
            pygame.draw.line(self.screen, LINE_COLOR, (x, 0), (x, WINDOW_SIZE), 3)
            pygame.draw.line(self.screen, LINE_COLOR, (0, x), (WINDOW_SIZE, x), 3)

        # draw marks
        for r in range(3):
            for c in range(3):
                val = self.board[r, c]
                x_center = c * CELL_SIZE + CELL_SIZE // 2
                y_center = r * CELL_SIZE + CELL_SIZE // 2

                if val == 1:
                    # X
                    offset = CELL_SIZE // 3
                    pygame.draw.line(
                        self.screen,
                        X_COLOR,
                        (x_center - offset, y_center - offset),
                        (x_center + offset, y_center + offset),
                        4,
                    )
                    pygame.draw.line(
                        self.screen,
                        X_COLOR,
                        (x_center + offset, y_center - offset),
                        (x_center - offset, y_center + offset),
                        4,
                    )
                elif val == -1:
                    # O
                    radius = CELL_SIZE // 3
                    pygame.draw.circle(
                        self.screen,
                        O_COLOR,
                        (x_center, y_center),
                        radius,
                        4,
                    )

    def _draw_status(self) -> None:
        pygame.draw.rect(
            self.screen, (230, 230, 230), (0, WINDOW_SIZE, WINDOW_SIZE, 80)
        )

        start_mode_text = f"Start: {self.start_mode.upper()}"
        mode_text = f"Mode: {self.mode}"
        instr_text = "1: HvH  2: HvRandom  3: HvSmart  S: StartMode  R: Reset  ESC: Quit"

        if self.mode == Mode.HUMAN_VS_HUMAN:
            score_text = f"Score HvH - X:{self.scores_hvh['X']} O:{self.scores_hvh['O']} T:{self.scores_hvh['T']}"
        else:
            score_text = f"Score Human vs AI - W:{self.scores_hvai['W']} L:{self.scores_hvai['L']} T:{self.scores_hvai['T']}"

        mode_surf = self.font_small.render(mode_text, True, (0, 0, 0))
        start_surf = self.font_small.render(start_mode_text, True, (0, 0, 0))
        instr_surf = self.font_small.render(instr_text, True, (0, 0, 0))
        status_surf = self.font_small.render(self.status_text, True, (0, 0, 0))
        score_surf = self.font_small.render(score_text, True, (0, 0, 0))

        self.screen.blit(mode_surf, (10, WINDOW_SIZE + 2))
        self.screen.blit(start_surf, (10, WINDOW_SIZE + 20))
        self.screen.blit(score_surf, (10, WINDOW_SIZE + 38))
        self.screen.blit(instr_surf, (10, WINDOW_SIZE + 56))
        # status text can also be drawn; adjust y to taste
        # self.screen.blit(status_surf, (10, WINDOW_SIZE + 74))


    # ---------- Main loop ----------

    def run(self) -> None:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        pygame.quit()
                        sys.exit(0)
                    elif event.key == pygame.K_r:
                        self._reset_board()
                    elif event.key == pygame.K_1:
                        self._switch_mode(Mode.HUMAN_VS_HUMAN)
                    elif event.key == pygame.K_2:
                        self._switch_mode(Mode.HUMAN_VS_RANDOM)
                    elif event.key == pygame.K_3:
                        self._switch_mode(Mode.HUMAN_VS_SMART)


                    elif event.key == pygame.K_s:
                        # cycle start mode: random -> X -> O -> random
                        if self.start_mode == "random":
                            self.start_mode = "x"
                        elif self.start_mode == "x":
                            self.start_mode = "o"
                        else:
                            self.start_mode = "random"
                        self._reset_board()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_mouse_click(event.pos)

            self._draw_grid()
            self._draw_status()

            pygame.display.flip()
            self.clock.tick(FPS)


def main() -> None:
    game = TicTacToeGame()
    game.run()


if __name__ == "__main__":
    main()
