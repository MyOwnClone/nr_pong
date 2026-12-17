from dataclasses import dataclass
from enum import Enum
from tkinter import VERTICAL, Scale
from typing import Type
from enum import IntEnum

import torch

from phys import phys_data
from pix.pix_models import PixelShuffler_64


class SimulationMode(Enum):
    NONE            = 0
    DETERMINISTIC   = 1
    NN              = 2
    HYBRID          = 4


class PaddleMode(Enum):
    NONE            = 0
    FOLLOW          = 1
    PLAYER          = 2


@dataclass
class Params:
    # image parameters
    image_size              : int                   = 64 #64 #32
    image_shape             : tuple[int, int]       = (image_size, image_size)

    # model parameters
    n_input_vector_side     : int                   = 2 #4
    n_input_vector_items    : int                   = 2*2 #100 #n_input_vector_side*n_input_vector_side
    color_channels          : int                   = 3 #3 #1 #3
    in_channels             : int                   = 1
    rendering_model_cls     : Type                  = PixelShuffler_64  #NrPongPixModelV10_64_Modular #NrPongPixModelV9_64_Modular # NrPongPixModelV2 #  # NrPongPixModelV2 # NrPongPixModelV1

    # shared runtime parameters
    max_pos_value           : int                   = 400 # value is decided during dataset generation

    # rendering parameters
    framerate               : int                   = 60
    refresh_interval_ms     : int                   = 1000//framerate
    canvas_size             : int                   = 600
    tick_interval           : float                 = 0.1
    dcgan_like_inputs       : bool                  = False
    print_rendering_input   : bool                  = False
    render_trajectory       : bool                  = True
    render_positions        : bool                  = True

    # window parameters
    window_width            : int                   = canvas_size
    window_height           : int                   = 1000
    always_on_top           : bool                  = False

    # simulation settings
    simulation_mode         : SimulationMode        = SimulationMode.NN # NN, DETERMINISTIC or NONE: if you set this to NONE and wanna control even the left paddle, you need to set npc_paddle_mode to NonPlayerPaddleMode.NONE
    print_simulation_updates: bool                  = False
    random_reset_position   : bool                  = True
    npc_paddle_mode         : PaddleMode            = PaddleMode.FOLLOW #FOLLOW # NonPlayerPaddleMode.NONE
    player_paddle_mode      : PaddleMode            = PaddleMode.FOLLOW

    # inputs
    player_paddle_discrete: bool                    = False

    # defaults
    default_left            : int                   = 200
    default_right           : int                   = 200
    default_ball_x          : int                   = 200
    default_ball_y          : int                   = 200

    separation_length       : int                   = 6 #12 #6  #9 #6


def center_window(app_params, window):
    x = (window.winfo_screenwidth() - app_params.window_width) // 2
    y = (window.winfo_screenheight() - app_params.window_height) // 2
    window.geometry(f"+{x}+{y}")


def create_slider(params: Params, master, label, default_value, side, orient=VERTICAL, pady=0, from_value=0, max_value=400, callback=None):
    slider                  = Scale(master, from_=from_value, to=max_value, tickinterval=params.tick_interval, orient=orient, label=label, command=callback)
    slider.set(default_value)
    slider.pack(side=side, pady=pady)
    return slider


def get_phys_state(separation_length, sample):
    sample_tensor   = phys_data.v4_item_to_tensor(sample, max_as_attrib=True)
    input_sequence  = []

    # copy input sample separation_length times
    for n in range(separation_length):
        input_sequence.append(sample_tensor.clone())
    input_sequence  = torch.stack(input_sequence)
    return input_sequence
