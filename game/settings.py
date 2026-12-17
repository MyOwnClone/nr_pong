import sys
from dataclasses import dataclass
from enum import Enum

sys.path.append("..")

from phys.phys_settings import SCREEN_WIDTH


class PaddleMode(Enum):
    PLAYER  = 0
    AI      = 1
    RANDOM  = 2
    UPDOWN  = 3
    NONE    = 4


class SimulationMode(Enum):
    POSITION    = 0
    DIRECTION   = 1

class RenderingMode(Enum):
    BLACK_AND_WHITE     = 0
    COLOR               = 1
    GRADIENT            = 2

class GameMode(Enum):
    NONE                    = 0
    PLAYER                  = 1
    AI_CONTROLLED           = 2
    RANDOMLY_CONTROLLED     = 4
    MIXED_SWAP_ON_RESET     = 8 # paddle switch left ai controlled, right randomly controlled -> left randomly controlled, right ai controlled
    RANDOM_ON_RESET         = 16 # assign random paddle mode on reset
    RANDOMIZE               = 32
    RANDOMIZE_NEAR_EDGES    = 64
    TEST                    = 128

class Color(Enum):
    blue    = (0, 0, 255)
    red     = (255, 0, 0)
    green   = (0, 255, 0)
    black   = (0, 0, 0)
    white   = (255, 255, 255)

@dataclass
class GameSettings:
    # rendering 
    fps                     : int           = 0 # 60 # used values: 720, 360, 60; 0 means no framerate cap
    window_title            : str           = "NR PONG"
    max_position            : str           = SCREEN_WIDTH

    # misc
    ai_frame_skip           : int           = 2
    position_noise          : int           = 0
    last_pos_count          : int           = 4
    reset_probability       : int           = 3 # in promiles, not in percentage, to have larger random range without using random floats
    reset_cooldown_s        : int           = 5 # FIXME: when framerate settings change, cooldowns in seconds can mean different things, cooldown 10s in FPS 30 means 300 frames, in 60 fps means 600 frames
    print_distances         : bool          = False
    check_same_distance     : bool          = True
    print_different_distances:bool          = True
    print_paddle_changes    : bool          = True
    randomize_paddle_speed  : bool          = False

    # edges, bounces
    debounce_frames         : int           = 10
    near_edge_range         : int           = 40

    game_mode               : GameMode      = GameMode.RANDOMIZE_NEAR_EDGES
    rendering_mode          : RenderingMode = RenderingMode.GRADIENT

    reset_paddles_randomly  : bool          = False
    paddle_reset_prob       : int           = 3
    paddle_reset_cooldown_s : int           = 5 # FIXME: when framerate settings change, cooldowns in seconds can mean different things, cooldown 10s in FPS 30 means 300 frames, in 60 fps means 600 frames

    # sampling settings
    sample_state_and_pix    : bool          = False
    sample_ball             : bool          = False
    print_ball_samples      : bool          = False
    print_min_max           : bool          = False

    # randomisatiom
    randomize_on_reset      : bool          = True
    random_seed             : int           = 42
    randomize_seed          : bool          = False


    render_fonts            : bool          = False

@dataclass
class GameStats:
    paddle_speed_change_count : float = 0
    paddle_speed_sum          : float = 0  

def get_mean_paddle_speed():
    if GameStats.paddle_speed_change_count == 0:
        return GameStats.paddle_speed_sum

    return GameStats.paddle_speed_sum/GameStats.paddle_speed_change_count

def get_dataset_folder_name(game_mode: GameMode, rendering_mode: RenderingMode)->str:
    if game_mode == GameMode.RANDOMIZE_NEAR_EDGES:
        game_mode_str = "randomized_near_edges"
    elif game_mode == GameMode.RANDOMIZE:
        game_mode_str = "randomized"
    elif game_mode == GameMode.PLAYER:
        game_mode_str = "player_controlled"
    elif game_mode == GameMode.AI_CONTROLLED:
        game_mode_str = "ai_controlled"
    elif game_mode == GameMode.RANDOMLY_CONTROLLED:
        game_mode_str = "randomly_controlled"
    elif game_mode == GameMode.MIXED_SWAP_ON_RESET:
        game_mode_str = "mixed_swap_on_reset"
    elif game_mode == GameMode.RANDOM_ON_RESET:
        game_mode_str = "random_on_reset"
    elif game_mode == GameMode.TEST:
        game_mode_str = "test"
    else:
        raise ValueError("Unknown game mode!")

    if rendering_mode == RenderingMode.GRADIENT:
        rendering_mode_str = "grad"
    elif rendering_mode == RenderingMode.COLOR:
        rendering_mode_str = "color"
    elif rendering_mode == RenderingMode.BLACK_AND_WHITE:
        rendering_mode_str = "black_and_white"
    else:
        raise ValueError("Unknown rendering mode!")

    return f"{game_mode_str}_{rendering_mode_str}"
    