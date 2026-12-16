import copy
import random
from dataclasses import dataclass, field
from typing import Any, Dict
import time

import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from math2d import Circle, Rectangle, Vector2d, rect_circle_collision_clamp
from phys.phys_settings import MARGIN, PADDLE_HEIGHT, BALL_DIAMETER, PADDLE_WIDTH, SCREEN_WIDTH, SCREEN_HEIGHT
from settings import PaddleMode, GameSettings, GameMode

import objects
import settings

@dataclass
class GameState:
    paddles         : list[objects.Paddle]          = None
    ball            : objects.Ball                  = None
    game_objects    : list                          = None
    ball_color      : settings.Color                = None
    paddle_colors   : list[settings.Color]          = None
    paddle_modes    : tuple[PaddleMode, PaddleMode] = None
    ball_positions  : list[tuple[int, int]]         = field(default_factory=lambda: [])
    scores          : list[int]                     = field(default_factory=lambda: [0, 0])
    left_lost       : bool                          = False
    right_lost      : bool                          = False
    paddle_collision_count :int                     = 0
    paddle_lost_count       :int                    = 0
    got_reset_01    : bool                          = False
    bounced_01      : bool                          = False

    reset_time      : float                         = -1
    reset_count     : int                           = 0

    paddle_reset_time : list[float]                 = field(default_factory=lambda: [-1, -1])

    paddle_mode_stats: Dict                         = field(default_factory=lambda: {})
    frames_between_restarts : int                   = 0
    sum_frames_between_restarts : int               = 0 

    def update(self)->None:
        self.got_reset_01 = False
        self.frames_between_restarts += 1

    def get_opposite_paddle_mode(self, mode):
        if mode == PaddleMode.AI:
            return PaddleMode.RANDOM
        elif mode == PaddleMode.RANDOM:
            return PaddleMode.AI

    def get_random_auto_paddle_mode(self):
        auto_modes = [PaddleMode.RANDOM, PaddleMode.AI]
        return random.choice(auto_modes)

    def get_random_paddle_mode(self):
        # paddle mode none has 2x larger probability than each other item, we wanna show the model that ball movement is decoupled from paddle movement
        # auto_modes = [PaddleMode.RANDOM, PaddleMode.AI, PaddleMode.NONE, PaddleMode.NONE, PaddleMode.UPDOWN, PaddleMode.UPDOWN]  # V16 dataset
        auto_modes = [PaddleMode.RANDOM, PaddleMode.UPDOWN, PaddleMode.AI, PaddleMode.NONE] # V17-V18 dataset
        return random.choice(auto_modes)

    def randomly_reset_paddle_modes_inner(self, idx):
        self.paddle_reset_time[idx] = time.time()
        old_mode = self.paddle_modes[idx]
        new_mode = self.get_random_paddle_mode()
        self.paddle_modes[idx] = new_mode
        old_center = self.paddles[idx].center
        old_color = self.paddles[idx].color
        self.paddles[idx] = objects.paddle_mode_to_cls(new_mode)((old_center[0], old_center[1]))
        self.paddles[idx].color = old_color # TODO: simplify and unify state handling in game.py `game_objects` `paddles`

        if GameSettings.print_paddle_changes:
            print(f"Randomly changing {idx} paddle from {old_mode} to {new_mode}")

    def randomly_reset_paddle_modes(self)->None:
        if not GameSettings.reset_paddles_randomly:
            return

        random_sample = random.randint(0, 1000)
        if random_sample < GameSettings.paddle_reset_prob and self.paddle_reset_time[0] == -1 or (time.time() - self.paddle_reset_time[0]) > GameSettings.paddle_reset_cooldown_s:
            self.randomly_reset_paddle_modes_inner(0)

        random_sample = random.randint(0, 1000)
        if random_sample < GameSettings.paddle_reset_prob and self.paddle_reset_time[1] == -1 or (time.time() - self.paddle_reset_time[1]) > GameSettings.paddle_reset_cooldown_s:
            self.randomly_reset_paddle_modes_inner(1)

        # update stats
        for idx in range(2):
            mode_name = str(self.paddle_modes[idx])
            self.paddle_mode_stats[mode_name] = self.paddle_mode_stats.get(mode_name,0)+1

        self.game_objects = [self.ball, self.paddles[0], self.paddles[1]]
            

    def reset(self, verbose=False)->None:
        self.sum_frames_between_restarts += self.frames_between_restarts
        self.frames_between_restarts = 0

        self.reset_count += 1
        if verbose:
            print(f"Got reset, number of restarts: {self.reset_count}")
        self.got_reset_01 = True
        self.reset_time = time.time()

        # initialize ball
        self.ball = objects.Ball()
        self.ball.set_color(self.ball_color)
        self.ball_positions = [] # we want to clear past ball positions because reset moves things around and past ball positions would "jump" in the "eyes" of the model
        self.paddles = [None, None]

        # initialize paddles
        for idx in range(len(self.paddle_modes)):
            # position the paddles, either randomly or at edge's centers
            x_pos = int(SCREEN_WIDTH * idx)
            y_pos = int(random.randint(PADDLE_HEIGHT // 2, SCREEN_HEIGHT - PADDLE_HEIGHT // 2) if GameSettings.randomize_on_reset else SCREEN_HEIGHT // 2)
            # instantiate paddles based on their class (AI, random, player)
            if GameSettings.game_mode == GameMode.MIXED_SWAP_ON_RESET and not GameSettings.reset_paddles_randomly:
                old_paddle_mode = self.paddle_modes[idx]
                new_paddle_mode = self.get_opposite_paddle_mode(old_paddle_mode)
                self.paddle_modes[idx] = new_paddle_mode
                if GameSettings.print_paddle_changes:
                    print(f"Swapped paddle mode for paddle {idx} from {old_paddle_mode} to {new_paddle_mode}")
                self.paddles[idx] = objects.paddle_mode_to_cls(new_paddle_mode)((x_pos, y_pos))
            elif GameSettings.game_mode == GameMode.RANDOM_ON_RESET and not GameSettings.reset_paddles_randomly:
                old_paddle_mode = self.paddle_modes[idx]
                new_paddle_mode = self.get_random_auto_paddle_mode()
                self.paddle_modes[idx] = new_paddle_mode
                if GameSettings.print_paddle_changes:
                    print(f"Randomly changed paddle mode for paddle {idx} from {old_paddle_mode} to {new_paddle_mode}")
                self.paddles[idx] = objects.paddle_mode_to_cls(new_paddle_mode)((x_pos, y_pos))
            else:
                self.paddles[idx] = objects.paddle_mode_to_cls(self.paddle_modes[idx])((x_pos, y_pos))

            self.paddles[idx].set_color(self.paddle_colors[idx])

        # put objects near the edges if special mode is set
        if GameSettings.game_mode == GameMode.RANDOMIZE_NEAR_EDGES:
            # position the ball
            ball_edge = random.randint(0, 3) # top, bottom, left or right edge?

            if ball_edge == 0: # top horizontal edge
                self.ball.center = (
                    random.randint(BALL_DIAMETER // 2 + MARGIN, SCREEN_WIDTH - BALL_DIAMETER // 2 - MARGIN),  # x
                    random.randint(0, GameSettings.near_edge_range) # y
                )
            elif ball_edge == 1: # bottom horizontal edge
                self.ball.center = (
                    random.randint(BALL_DIAMETER // 2 + MARGIN, SCREEN_WIDTH - BALL_DIAMETER // 2 - MARGIN),  # x
                    random.randint(SCREEN_HEIGHT - GameSettings.near_edge_range, SCREEN_HEIGHT) # y
                )
            elif ball_edge == 2: # left vertical edge
                self.ball.center = (
                    random.randint(0, GameSettings.near_edge_range),  # x
                    random.randint(0, SCREEN_HEIGHT) # y
                )
            elif ball_edge == 3: # right vertical edge
                self.ball.center = (
                    random.randint(SCREEN_WIDTH - GameSettings.near_edge_range, SCREEN_WIDTH),  # x
                    random.randint(0, SCREEN_HEIGHT) # y
                )

            # position the paddles
            for idx, _ in enumerate(self.paddle_modes):
                # avoid ball colliding with paddle
                while True:
                    top_edge_prob = random.randint(0, 100)
                    # top edge
                    if top_edge_prob < 50:
                        self.paddles[idx].center = (
                            SCREEN_WIDTH * idx,  # x
                            random.randint(0, GameSettings.near_edge_range + PADDLE_HEIGHT // 2) # y
                        )
                    # bottom edge
                    else:
                        self.paddles[idx].center = (
                            SCREEN_WIDTH * idx,  # x
                            random.randint(SCREEN_HEIGHT - GameSettings.near_edge_range - PADDLE_HEIGHT // 2, SCREEN_HEIGHT) # y
                        )

                    collides = rect_circle_collision_clamp(Rectangle(center=Vector2d(self.paddles[idx].center[0], self.paddles[idx].center[1]), width=PADDLE_WIDTH, height=PADDLE_HEIGHT), Circle(pos=Vector2d(self.ball.center[0], self.ball.center[1]), radius=BALL_DIAMETER//2))
                    if not collides: # if ball does not collide with paddle, end, otherwise, regenerate
                        break
        # NOT RANDOMIZE_NEAR_EDGES, either no randomisation or random positions without snapping to edges
        else:
            if GameSettings.randomize_on_reset:
                self.ball.center = (
                    random.randint(BALL_DIAMETER // 2 + MARGIN, SCREEN_WIDTH - BALL_DIAMETER // 2 - MARGIN),  # x
                    random.randint(BALL_DIAMETER // 2 + MARGIN, SCREEN_HEIGHT - BALL_DIAMETER // 2 - MARGIN)) # y
            else:
                self.ball.center = (
                    SCREEN_WIDTH // 2,  # x
                    SCREEN_HEIGHT // 2  # y
                )

        # save objects
        self.game_objects = [self.ball, self.paddles[0], self.paddles[1]]
        self.save_ball_positions()

    def save_ball_positions(self):
        position_to_export = (self.ball.center[0], self.ball.center[1])
        self.ball_positions.append(position_to_export)

    @staticmethod
    def get_pix_field_names()->list[str]:
        return [
            "left_paddle_y", 
            "right_paddle_y", 
            "ball_x", 
            "ball_y", 
            "max_position",
            "screenshot_filename"
            ]

    def get_pix_field_values(self)->list[Any]:
        return [
            self.paddles[0].center[1],     # "left_paddle_y"
            self.paddles[1].center[1],     # "right_paddle_y"
            self.ball.center[0],           # "ball_x"
            self.ball.center[1],           # "ball_y"
            GameSettings.max_position,          # "max_position"
            ""                                  # "screenshot_filename"
            ]

    @staticmethod
    def get_phys_field_names() -> list[str]:
        return [
            # paddle vertical positions            
            "left_paddle_y",
            "right_paddle_y",

            # ball position
            "ball_x",
            "ball_y",
            
            # direction
            "dir_x",
            "dir_y",

            "left_lost",
            "right_lost",

            "dir_changed",

            "max_position",

            "got_reset_01",
            "bounced_01",

        ]

    def get_phys_field_values(self) -> list[Any]:
        local_history = copy.deepcopy(self.ball_positions)

        ball_xy = local_history.pop()

        result = [
            self.paddles[0].center[1],  # "left_paddle_y"
            self.paddles[1].center[1],  # "right_paddle_y"

            ball_xy[0],                     # ball_x"
            ball_xy[1],                     # ball_y"

            self.ball.dir[0],               # "dir_x"
            self.ball.dir[1],               # "dir_y"

            int(self.left_lost),            # "left_lost",
            int(self.right_lost),           # "right_lost",

            int(self.ball.dir_changed),     # "dir_changed",

            GameSettings.max_position,      # "max_position"
            
            int(self.got_reset_01),         # "got_reset_01"
            int(self.bounced_01),           # "bounced_01"
        ]

        return result