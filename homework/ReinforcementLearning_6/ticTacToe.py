from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import random
import argparse
from enum import Enum
from rlAgent import RLAgent

BASE_DIR = Path(__file__).resolve().parent
MIN_EPS = 0.01

class GameMode(Enum):
    HUMAN_VS_HUMAN = "hvh"
    HUMAN_VS_COMPUTER = "hvc"
    TRAIN = "train"   # computer vs computer

    def __str__(self) -> str:
        return self.value

class PlayerKind(Enum):
    HUMAN = "human"
    RANDOM_AI = "rand"
    SMART_AI = "smart"   # RL or other later

    def __str__(self) -> str:
        return self.value

class Order(Enum):
    HUMAN_FIRST = "human_first"
    HUMAN_SECOND = "human_second"
    RANDOM = "random"

    def __str__(self) -> str:
        return self.value

class GameState(Enum):
    X = "x wins"
    O = "o wins"
    TIE = "TIE"
    ONGOING = "ongoing"

    def __str__(self) -> str:
        return self.value

@dataclass
class Player:
    kind: PlayerKind
    symbol: int   # 1 for X, -1 for O
    name: str     # for printing (“Human”, “Computer”, etc.)
       

def check_game_state(state: np.ndarray) -> GameState:
    """User will always play as player X and order will be random.
    1 is player, -1 other player or computer, 0 is unplayed

    Args:
        state (list[list]): _description_
    """
    possible_values = [state[0,0] + state[1,1] + state[2,2], state[2,0] + state[1,1] + state[0,2]]
    for i in range(3):
        possible_values += [sum(state[i,:]), sum(state[:,i])]
    if max(possible_values) == 3:
        return GameState.X
    elif min(possible_values) == -3:
        return GameState.O
    elif np.any(state == 0):
        return GameState.ONGOING
    return GameState.TIE

def get_human_move(state: np.ndarray, player: Player) -> tuple[int, int]:
    while True:
        try:
            r, c = map(
                int,
                input(f"{player.name} ({'X' if player.symbol == 1 else 'O'}), "
                      "enter row and col (0-2): ").split()
            )
            if 0 <= r <= 2 and 0 <= c <= 2:
                if state[r, c] == 0:
                    return r, c
                print("That cell is not empty.")
            else:
                print("Row/col must be 0, 1, or 2.")
        except ValueError:
            print("Enter two integers, like: 1 2")

def get_random_computer_move(state: np.ndarray) -> tuple[int, int]:
    empty_spaces = np.argwhere(state == 0)
    r, c = random.choice(empty_spaces)
    return int(r), int(c)

def get_smart_ai_move(state: np.ndarray, player: Player) -> tuple[int, int]:
    # placeholder for future reinforcement learning or minimax
    # for now just reuse random move so code runs
    # TODO: actually use a model and make sure separate from this code (modular)
    return get_random_computer_move(state)

def print_board(arr: np.ndarray) -> None:
    """Prints a pretty board (gpt generated)

    Args:
        arr (np.ndarray): _description_
    """
    symbols = {1: "X", -1: "O", 0: " "}
    
    # top border
    print("┌───┬───┬───┐")
    
    for i, row in enumerate(arr):
        rendered = [symbols.get(int(v), " ") for v in row]
        print(f"│ {rendered[0]} │ {rendered[1]} │ {rendered[2]} │")
        
        if i < arr.shape[0] - 1:
            print("├───┼───┼───┤")  # middle separators

    # bottom border
    print("└───┴───┴───┘")


def get_move_for_player(state: np.ndarray, player: Player, agent_x: RLAgent, agent_o: RLAgent) -> tuple[int, int]:
    if player.kind == PlayerKind.HUMAN:
        return get_human_move(state, player)
    elif player.kind == PlayerKind.RANDOM_AI:
        row, col = get_random_computer_move(state)
        print(f"{player.name} plays {row, col}")
        return row, col
    elif player.kind == PlayerKind.SMART_AI:
        # decide which agent to use based on symbol
        if player.symbol == 1 and agent_x is not None:
            row, col = agent_x.select_action(state)
        elif player.symbol == -1 and agent_o is not None:
            row, col = agent_o.select_action(state)
        else:
            # fallback to random if no model
            row, col = get_random_computer_move(state)
        print(f"{player.name} plays {(row, col)}")
        return row, col
    else:
        raise ValueError(f"Unknown player kind: {player.kind}")


def make_players(mode: GameMode, order: Order, ai_kind: PlayerKind) -> tuple[Player, Player]:
    if mode == GameMode.HUMAN_VS_HUMAN:
        p1 = Player(kind=PlayerKind.HUMAN, symbol=1, name="Player 1")
        p2 = Player(kind=PlayerKind.HUMAN, symbol=-1, name="Player 2")
        return p1, p2

    if mode == GameMode.HUMAN_VS_COMPUTER:
        human = Player(kind=PlayerKind.HUMAN, symbol=1, name="Human")
        computer = Player(kind=ai_kind, symbol=-1, name="Computer")

        if order == Order.HUMAN_FIRST:
            return human, computer
        elif order == Order.HUMAN_SECOND:
            human.symbol = -1
            computer.symbol = 1
            return computer, human
        elif order == Order.RANDOM:
            if random.choice([True, False]):
                human.symbol = -1
                computer.symbol = 1
                return computer, human
            return human, computer

    if mode == GameMode.TRAIN:
        # computer vs computer
        p1 = Player(kind=ai_kind, symbol=1, name="Computer X")
        p2 = Player(kind=ai_kind, symbol=-1, name="Computer O")
        return p1, p2

    raise ValueError(f"Unsupported mode: {mode}")

def play_single_game(p1: Player, p2: Player, agent_x: RLAgent | None, agent_o: RLAgent | None) -> int:
    """Play game and return winner (1 for player1)

    Args:
        p1 (Player): _description_
        p2 (Player): _description_

    Returns:
        GameState
    """
    state = np.zeros((3, 3), dtype=int)
    current = p1
    print("==========\n" * 3 + "NEW GAME\n" + "==========")
    while True:
        print_board(state)
        row, col = get_move_for_player(state, current, agent_x, agent_o)
        state[row,col] = current.symbol
        result = check_game_state(state)
        if result == GameState.ONGOING:
            current = p2 if current is p1 else p1
            continue

        if result == GameState.TIE:
            print("TIED GAME!")
        else:
            print(f"{current.name} - {str(result)}")
        print_board(state)
        return result


def play_tic_tac_toe_games(mode: GameMode, order: Order, ai_kind: PlayerKind,
                           model_x_path: Path, model_o_path: Path) -> None:
    """Play tic tac toe in 2 player, random computer, or ideal computer modes

    Args:
        mode (Player): Enum of mode style
    """
    wins = 0 # if vs computer, else player1
    losses = 0
    ties = 0
    keep_playing = True
    agent_x: RLAgent | None = None
    agent_o: RLAgent | None = None

    if ai_kind == PlayerKind.SMART_AI and mode != GameMode.HUMAN_VS_HUMAN:
        # Greedy policy, no exploration here
        agent_x = RLAgent(+1, eps=0.0, alpha=0.0)
        agent_o = RLAgent(-1, eps=0.0, alpha=0.0)

        if model_x_path.exists():
            print(f"Loading X model from {model_x_path}. Continuing training...")
            agent_x.load(model_x_path)
        else:
            print(f"No X model at {model_x_path}; X will use a random policy.")

        if model_o_path.exists():
            print(f"Loading O model from {model_o_path}. Continuing training...")
            agent_o.load(model_o_path)
        else:
            print(f"No O model at {model_o_path}; O will use a random policy.")
        

    while keep_playing:
        player1, player2 = make_players(mode, order, ai_kind)
        if mode == GameMode.HUMAN_VS_COMPUTER:
            # TODO: Fix, somehow when using human vs computer and order player_second, human sometimes goes first!
            pov_player = player1 if player1.kind == PlayerKind.HUMAN else player2
        else:
            pov_player = player1  # hvh: arbitrary but consistent

        result = play_single_game(player1, player2, agent_x, agent_o)
        if result == GameState.TIE:
            ties += 1
        else:
            winner_symbol = 1 if result == GameState.X else -1
            winner = player1 if player1.symbol == winner_symbol else player2
            if winner is pov_player:
                wins += 1
            else:
                losses += 1

        print(f"Score (from {pov_player.name} perspective): {wins}W {losses}L {ties}T")
        keep_playing = input("Play again? [y/N] ").strip().lower() == "y"

def play_training_episode(agent_x: RLAgent, agent_o: RLAgent) -> int:
    """
    Play one self-play game between agent_x (symbol=+1) and agent_o (symbol=-1).
    No printing. Returns +1 if X wins, -1 if O wins, 0 if tie (from X's perspective).
    """
    state = np.zeros((3, 3), dtype=int)
    agent_x.start_episode()
    agent_o.start_episode()

    current_symbol = 1

    while True:
        # Player x
        if current_symbol == 1:
            row, col = agent_x.select_action(state)
        else:
            row, col = agent_o.select_action(state)
        state[row, col] = current_symbol
        result = check_game_state(state)

        if result == GameState.ONGOING:
            current_symbol = -current_symbol
            continue
        if result == GameState.X:
            reward_x = +1
        elif result == GameState.O:
            reward_x = -1
        else: # GameState.TIE
            reward_x = 0

        reward_o = -reward_x

        agent_x.update_from_episode(reward_x)
        agent_o.update_from_episode(reward_o)

        return reward_x

def train_RL_agents(agent_x_path: Path, agent_o_path: Path, num_episodes: int) -> None:
    """Loads agent models, if exists else creates, and trains for num_episodes

    Args:
        agent_x_path (Path): Path to .pkl file for x model
        agent_o_path (Path): Path to .pkl file for o model
        num_episodes (int): how long to train for.
    """
    agent_x = RLAgent(+1, eps=0.25, alpha=1.0)
    agent_o = RLAgent(-1, eps=0.25, alpha=1.0)

    if agent_x_path.exists():
        print(f"Loading X model from {agent_x_path}")
        agent_x.load(agent_x_path)
    else:
        print(f"No X model at {agent_x_path}; Initializing a new model.")

    if agent_o_path.exists():
        print(f"Loading O model from {agent_o_path}")
        agent_o.load(agent_o_path)
    else:
        print(f"No O model at {agent_o_path}; Initializing a new model.")
    
    rewards_x = []
    for ep_num in range(num_episodes):
        rewards_x.append(play_training_episode(agent_x, agent_o))
        if ep_num % 100 == 0 and ep_num > 0:
            agent_x.eps = max(MIN_EPS, agent_x.eps * 0.9)
            agent_o.eps = max(MIN_EPS, agent_o.eps * 0.9)

    # GPT suggestion for plotting, averages 1000 episodes for a point and then plots
    agent_x.save(agent_x_path)
    agent_o.save(agent_o_path)
    plt.plot(np.convolve(rewards_x, np.ones(1000)/1000, mode="valid"))
    plt.title("X Agent Running Average Reward")
    plt.show()




if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        type=lambda s: GameMode(s.lower()),
        choices=list(GameMode),
        required=True,
        help="Choose playing style"
    )

    parser.add_argument(
        "--order",
        type=lambda s: Order(s.lower()),
        choices=list(Order),
        default=Order.RANDOM,
        help="Choose player order"
    )

    parser.add_argument(
        "--playerKind",
        type=lambda s: PlayerKind(s.lower()),
        choices=list(PlayerKind),
        default=PlayerKind.RANDOM_AI,
        help="Choose playing style"
    )

    parser.add_argument(
        "--model_x_path",
        type=Path,
        default= BASE_DIR / "models/agent_x.pkl",
        help="Path to save/load the X-agent model.",
    )
    parser.add_argument(
        "--model_o_path",
        type=Path,
        default=BASE_DIR / "models/agent_o.pkl",
        help="Path to save/load the O-agent model.",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=5000,
        help="Number of training episodes (default: 5000)."
    )
    args = parser.parse_args()

    if args.mode == GameMode.HUMAN_VS_HUMAN and args.playerKind != PlayerKind.HUMAN:
        print("Warning: --playerKind is ignored in HUMAN_VS_HUMAN mode.")

    if args.mode == GameMode.TRAIN:
        print("Training beginning. Ignoring --order and --playerKind arguments.")
        train_RL_agents(args.model_x_path, args.model_o_path, args.num_episodes)
    else:
        play_tic_tac_toe_games(args.mode,  args.order, args.playerKind, args.model_x_path, args.model_o_path)
    
    
    