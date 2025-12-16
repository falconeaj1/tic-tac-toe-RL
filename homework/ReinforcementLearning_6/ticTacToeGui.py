from __future__ import annotations

import sys
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pygame

from rlAgent import RLAgent, board_to_state_key  # e.g. rl_agent.py
from ticTacToe import GameState, check_game_state  # e.g. ticTacToe.py

BASE_DIR = Path(__file__).resolve().parent
MODEL_X_PATH = BASE_DIR / "models" / "agent_x.pkl"
MODEL_O_PATH = BASE_DIR / "models" / "agent_o.pkl"

BOARD_PIXELS = 800           # pixels for the 3x3 board
STATUS_HEIGHT = 160          # pixels for the status/controls area (bigger)  # CHANGED
WINDOW_WIDTH = BOARD_PIXELS
WINDOW_HEIGHT = BOARD_PIXELS + STATUS_HEIGHT

BOARD_SIZE = 3
CELL_SIZE = BOARD_PIXELS // BOARD_SIZE

LINE_COLOR = (0, 0, 0)
BG_COLOR = (240, 240, 240)
X_COLOR = (220, 50, 50)
O_COLOR = (50, 80, 200)
FPS = 60


class Mode:
    HUMAN_VS_HUMAN = "Human vs Human"
    HUMAN_VS_RANDOM = "Human vs Random AI"
    HUMAN_VS_SMART = "Human vs Smart AI"
    SMART_VS_RANDOM = "Smart AI vs Random AI"


class TicTacToeGame:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("RL Tic-Tac-Toe (Pygame)")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))  # CHANGED
        self.clock = pygame.time.Clock()
        self.font_big = pygame.font.SysFont(None, 72)
        self.font_small = pygame.font.SysFont(None, 24)

        # Board: 1 = X, -1 = O, 0 = empty
        self.board = np.zeros((3, 3), dtype=int)
        self.current_symbol = 1
        self.smart_symbol = 1  # default, will be randomized in _reset_board()
        self.game_over = False
        self.status_text = ""

        # human_symbol: 1 = X, -1 = O, 0 = no human (AI vs AI)
        self.human_symbol = 1

        # who starts? "random", "x", "o"
        self.start_mode = "random"

        # default mode
        self.mode = Mode.HUMAN_VS_SMART

        # RL agents
        self.agent_x: Optional[RLAgent] = None
        self.agent_o: Optional[RLAgent] = None
        self._load_agents()

        # Scores
        self.scores_hvh = {"X": 0, "O": 0, "T": 0}          # HvH
        self.scores_hvai = {"W": 0, "L": 0, "T": 0}         # human vs AI
        self.scores_smartrand = {"Smart": 0, "Random": 0, "T": 0}  # NEW

        self._reset_board()

    # ---------- Agent loading ----------

    def _load_agents(self) -> None:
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

        # who starts? (game rule: X always starts)
        if self.start_mode == "x":
            self.current_symbol = 1
        elif self.start_mode == "o":
            self.current_symbol = -1
        else:
            self.current_symbol = random.choice((1, -1))

        # SMART_VS_RANDOM: no human; randomize smart side, and force X to start
        if self.mode == Mode.SMART_VS_RANDOM:
            self.human_symbol = 0  # no human
            # X always starts (by game rules)
            self.current_symbol = 1
            # randomly decide whether smart is X or O
            self.smart_symbol = random.choice((1, -1))
        else:
            # in modes with human, default human back to X if needed
            if self.human_symbol == 0:
                self.human_symbol = 1

        self.status_text = (
            f"{self.mode}. {'X' if self.current_symbol == 1 else 'O'} to move."
        )

        if self.agent_x is not None:
            self.agent_x.start_episode()
        if self.agent_o is not None:
            self.agent_o.start_episode()

        # if AI should start in HvRandom or HvSmart, let AI move first
        if self.mode in (Mode.HUMAN_VS_RANDOM, Mode.HUMAN_VS_SMART):
            if self.current_symbol != self.human_symbol:
                self._ai_move_if_needed()


    def _switch_mode(self, mode: str) -> None:
        self.mode = mode
        if mode in (Mode.HUMAN_VS_HUMAN, Mode.HUMAN_VS_RANDOM, Mode.HUMAN_VS_SMART):
            self.human_symbol = 1
        else:
            self.human_symbol = 0  # AI vs AI
        self._reset_board()

    # ---------- Input handling ----------

    def _handle_mouse_click(self, pos: tuple[int, int]) -> None:
        if self.game_over:
            return

        if self.mode == Mode.SMART_VS_RANDOM:
            return  # no human in this mode

        x, y = pos
        if y > BOARD_PIXELS:
            return

        row = y // CELL_SIZE
        col = x // CELL_SIZE
        if not (0 <= row < 3 and 0 <= col < 3):
            return
        if self.board[row, col] != 0:
            return

        if self.mode == Mode.HUMAN_VS_HUMAN:
            self.board[row, col] = self.current_symbol
            self._after_move()
            return

        # AI modes with human
        if self.current_symbol == self.human_symbol:
            self.board[row, col] = self.current_symbol
            self._after_move()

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
            elif self.mode in (Mode.HUMAN_VS_RANDOM, Mode.HUMAN_VS_SMART):
                if result == GameState.TIE:
                    self.scores_hvai["T"] += 1
                    self.status_text = "Game over: Tie."
                else:
                    winner_symbol = 1 if result == GameState.X else -1
                    if winner_symbol == self.human_symbol:
                        self.scores_hvai["W"] += 1
                        self.status_text = "Game over: Human wins."
                    else:
                        self.scores_hvai["L"] += 1
                        self.status_text = "Game over: Computer wins."
            elif self.mode == Mode.SMART_VS_RANDOM:
                if result == GameState.TIE:
                    self.scores_smartrand["T"] += 1
                    self.status_text = "Game over: Tie."
                elif result == GameState.X:
                    # X won; is X the smart side?
                    if self.smart_symbol == 1:
                        self.scores_smartrand["Smart"] += 1
                        self.status_text = "Game over: Smart (X) wins."
                    else:
                        self.scores_smartrand["Random"] += 1
                        self.status_text = "Game over: Random (X) wins."
                elif result == GameState.O:
                    # O won; is O the smart side?
                    if self.smart_symbol == -1:
                        self.scores_smartrand["Smart"] += 1
                        self.status_text = "Game over: Smart (O) wins."
                    else:
                        self.scores_smartrand["Random"] += 1
                        self.status_text = "Game over: Random (O) wins."


            return

        # not terminal, switch and let AI move if needed
        self.current_symbol = -self.current_symbol
        self._ai_move_if_needed()

    def _ai_move_if_needed(self) -> None:
        if self.game_over:
            return

        if self.mode == Mode.HUMAN_VS_HUMAN:
            return

        # Smart vs Random: both AI
        if self.mode == Mode.SMART_VS_RANDOM:
            ai_symbol = self.current_symbol
            use_smart = ai_symbol == self.smart_symbol
        else:
            # Human vs AI modes: only move when it's the AI's turn
            if self.current_symbol == self.human_symbol:
                return
            ai_symbol = self.current_symbol
            use_smart = self.mode == Mode.HUMAN_VS_SMART

        if use_smart:
            agent = self.agent_x if ai_symbol == 1 else self.agent_o
            if agent is not None and board_to_state_key(self.board) in agent.q:
                state_key = board_to_state_key(self.board)
                q_sa = agent.q[state_key]
                legal = [
                    (r, c)
                    for r in range(3)
                    for c in range(3)
                    if self.board[r, c] == 0
                ]
                if not legal:
                    return
                best_val = max(q_sa.get(a, 0.0) for a in legal)
                best_actions = [a for a in legal if q_sa.get(a, 0.0) == best_val]
                row, col = best_actions[0]
            else:
                # fallback to random if no Q for this state
                empties = np.argwhere(self.board == 0)
                if empties.size == 0:
                    return
                r, c = empties[np.random.randint(len(empties))]
                row, col = int(r), int(c)
        else:
            # random side moves
            empties = np.argwhere(self.board == 0)
            if empties.size == 0:
                return
            r, c = empties[np.random.randint(len(empties))]
            row, col = int(r), int(c)

        self.board[row, col] = self.current_symbol
        self._after_move()
        return


    # ---------- Drawing ----------

    def _draw_grid(self) -> None:
        self.screen.fill(BG_COLOR)

        # grid lines
        for i in range(1, BOARD_SIZE):
            x = i * CELL_SIZE
            pygame.draw.line(self.screen, LINE_COLOR, (x, 0), (x, BOARD_PIXELS), 3)
            pygame.draw.line(self.screen, LINE_COLOR, (0, x), (BOARD_PIXELS, x), 3)

        # pieces
        for r in range(3):
            for c in range(3):
                val = self.board[r, c]
                x_center = c * CELL_SIZE + CELL_SIZE // 2
                y_center = r * CELL_SIZE + CELL_SIZE // 2
                if val == 1:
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
                    radius = CELL_SIZE // 3
                    pygame.draw.circle(
                        self.screen,
                        O_COLOR,
                        (x_center, y_center),
                        radius,
                        4,
                    )

    def _draw_status(self) -> None:
        # background for status area
        pygame.draw.rect(
            self.screen,
            (230, 230, 230),
            (0, BOARD_PIXELS, WINDOW_WIDTH, STATUS_HEIGHT),
        )

        start_mode_text = f"Start: {self.start_mode.upper()}"
        mode_text = f"Mode: {self.mode}"
        instr_text = "1:HvH  2:HvRand  3:HvSmart  4:SmartvRand  S:StartMode  R:Reset  ESC:Quit"
        status_text = self.status_text

        if self.mode == Mode.HUMAN_VS_HUMAN:
            score_text = (
                f"HvH Score - X:{self.scores_hvh['X']}  "
                f"O:{self.scores_hvh['O']}  T:{self.scores_hvh['T']}"
            )
        elif self.mode in (Mode.HUMAN_VS_RANDOM, Mode.HUMAN_VS_SMART):
            score_text = (
                f"Human vs AI Score - W:{self.scores_hvai['W']}  "
                f"L:{self.scores_hvai['L']}  T:{self.scores_hvai['T']}"
            )
        else:
            score_text = (
                f"Smart vs Random Score - Smart:{self.scores_smartrand['Smart']}  "
                f"Random:{self.scores_smartrand['Random']}  T:{self.scores_smartrand['T']}"
            )

        y0 = BOARD_PIXELS + 4
        line_h = 22

        mode_surf = self.font_small.render(mode_text, True, (0, 0, 0))
        start_surf = self.font_small.render(start_mode_text, True, (0, 0, 0))
        score_surf = self.font_small.render(score_text, True, (0, 0, 0))
        instr_surf = self.font_small.render(instr_text, True, (0, 0, 0))
        status_surf = self.font_small.render(status_text, True, (0, 0, 0))

        self.screen.blit(mode_surf, (10, y0))
        self.screen.blit(start_surf, (10, y0 + line_h))
        self.screen.blit(score_surf, (10, y0 + 2 * line_h))
        self.screen.blit(instr_surf, (10, y0 + 3 * line_h))
        self.screen.blit(status_surf, (10, y0 + 4 * line_h))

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
                    elif event.key == pygame.K_4:
                        self._switch_mode(Mode.SMART_VS_RANDOM)
                    elif event.key == pygame.K_s:
                        if self.start_mode == "random":
                            self.start_mode = "x"
                        elif self.start_mode == "x":
                            self.start_mode = "o"
                        else:
                            self.start_mode = "random"
                        self._reset_board()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_mouse_click(event.pos)

            # auto-play in Smart vs Random mode
            if self.mode == Mode.SMART_VS_RANDOM and not self.game_over:
                self._ai_move_if_needed()

            self._draw_grid()
            self._draw_status()
            pygame.display.flip()
            self.clock.tick(FPS)


def main() -> None:
    game = TicTacToeGame()
    game.run()


if __name__ == "__main__":
    main()
