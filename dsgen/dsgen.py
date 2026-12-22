# origin: https://coderslegacy.com/python/python-pygame-tutorial/
# use conda env: pygame
import os
import random
import sys
import time
import pprint

import pygame

import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import common_utils

import state
import utils
from phys.phys_settings import SCREEN_WIDTH, SCREEN_HEIGHT, MAX_POS_VALUE
from settings import GameSettings, Color, RenderingMode, PaddleMode, get_dataset_folder_name, GameMode, get_mean_paddle_speed
from argparse import ArgumentParser, Namespace


def args2mode(args: Namespace) -> str:
    title = "custom mode"
    if args.phys:
        title = "sampling phys"
        GameSettings.reset_paddles_randomly = True # v8 dataset = True, <v8 = False
        GameSettings.game_mode      = GameMode.AI_CONTROLLED #  V8 dataset = GameMode.AI_CONTROLLED,  V7 dataset = GameMode.RANDOM_ON_RESET
        GameSettings.rendering_mode = RenderingMode.BLACK_AND_WHITE
        GameSettings.sample_ball = True
        GameSettings.sample_state_and_pix = False
        GameSettings.reset_probability = 0 #3 # v8 dataset has zero, < v8 == 3, v9 == 0
        GameSettings.fps = 5000 #600 #60 #600 # v8 dataset=600, v7 dataset = 60, v5 dataset = 600
        GameSettings.render_fonts = False # True
        GameSettings.randomize_paddle_speed = True # v18 dataset
    elif args.gradient:
        title = "sampling grad"
        GameSettings.game_mode = GameMode.RANDOMIZE
        GameSettings.rendering_mode = RenderingMode.GRADIENT
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = True
        GameSettings.reset_probability = 0
        GameSettings.reset_cooldown_s = 0
        GameSettings.render_fonts = False
        GameSettings.fps = 5000
    elif args.gradient_edge:
        title = "sampling grad edge"
        GameSettings.game_mode = GameMode.RANDOMIZE_NEAR_EDGES
        GameSettings.rendering_mode = RenderingMode.GRADIENT
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = True
        GameSettings.reset_probability = 0
        GameSettings.reset_cooldown_s = 0
        GameSettings.render_fonts = False
        GameSettings.fps = 5000
    elif args.black_white:
        title = "sampling bw"
        GameSettings.game_mode = GameMode.RANDOMIZE
        GameSettings.rendering_mode = RenderingMode.BLACK_AND_WHITE
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = True
        GameSettings.reset_probability = 0
        GameSettings.reset_cooldown_s = 0
        GameSettings.render_fonts = False
    elif args.black_white_edge:
        title = "sampling br edge"
        GameSettings.game_mode = GameMode.RANDOMIZE_NEAR_EDGES
        GameSettings.rendering_mode = RenderingMode.BLACK_AND_WHITE
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = True
        GameSettings.reset_probability = 0
        GameSettings.reset_cooldown_s = 0
        GameSettings.render_fonts = False
    elif args.test:
        title = "test"
        GameSettings.game_mode = GameMode.TEST
        GameSettings.rendering_mode = RenderingMode.BLACK_AND_WHITE
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = False
        GameSettings.reset_probability = 0
        GameSettings.reset_cooldown_s = 0
        GameSettings.render_fonts = False
        GameSettings.fps = 30
    else:
        title = "gameplay"
        GameSettings.game_mode = GameMode.PLAYER
        GameSettings.fps = 60
        GameSettings.rendering_mode = RenderingMode.GRADIENT
        GameSettings.sample_ball = False
        GameSettings.sample_state_and_pix = False
        GameSettings.reset_probability = 0
        GameSettings.render_fonts = True
    return title

def parse_args() -> Namespace:
    parser = ArgumentParser()

    parser.add_argument("--phys",
                        help="generate ball physics samples", action="store_true")

    parser.add_argument("--test",
                            help="Just does basic initialization and then immediately exists if all is well", action="store_true")

    parser.add_argument("--gradient",
                        help="generate pix samples with gradient, randomize", action="store_true")

    parser.add_argument("--gradient-edge",
                        help="generate pix samples with gradient, randomize near edge", action="store_true")

    parser.add_argument("--black-white",
                        help="generate pix samples black and white, randomize", action="store_true")

    parser.add_argument("--black-white-edge",
                        help="generate pix samples black and white, randomize near edge", action="store_true")

    parser.add_argument("--alternative-png-support",
                        help="Use if you get `NotImplementedError: saving images of extended format is not available` error.", action="store_true")

    parser.add_argument("--dataset_export_path", help="Set path where dataset should be created. Note that VSCode may crash when opening folders with too many files and therefore it's better to keep the dataset off the project folder.")

    args = parser.parse_args()
    return args

def main()->None:
    if GameSettings.randomize_seed:
        GameSettings.seed = time.time()

    random.seed(GameSettings.seed)

    # parse CLI arguments
    args = parse_args()

    # set GameSettings based on CLI args
    title = args2mode(args)

    print(title)
    GameSettings.window_title = title
    pprint.pprint(GameSettings.__repr__(GameSettings))


    # misc init
    start = time.time()
    saved_samples = 0

    # pygame init
    pygame.init()
    font = None
    try:
        pygame.font.init()
        font = pygame.font.SysFont('Arial', 12)
    except NotImplementedError as e:        
        print(f"Font rendering will be disabled: {e}")
    # rendering init
    frame_per_sec   = pygame.time.Clock()
    display_surface = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    display_surface.fill(Color.black.value)
    pygame.display.set_caption(GameSettings.window_title)

    print(f"Using alternative png support: {args.alternative_png_support:}")

    if args.test:
        print(f"Initialisation successfull. Test passed.")
        sys.exit(0)

    left_paddle_mode = None
    right_paddle_mode = None

    # state init
    match GameSettings.game_mode:
        case GameMode.MIXED_SWAP_ON_RESET:
            right_paddle_mode = PaddleMode.AI
            left_paddle_mode = PaddleMode.RANDOM
        case GameMode.RANDOM_ON_RESET:
            right_paddle_mode = PaddleMode.AI
            left_paddle_mode = PaddleMode.RANDOM
        case GameMode.PLAYER:
            left_paddle_mode = PaddleMode.AI
            right_paddle_mode = PaddleMode.PLAYER
        case GameMode.AI_CONTROLLED:
            left_paddle_mode = PaddleMode.AI
            right_paddle_mode = PaddleMode.AI
        case GameMode.RANDOMLY_CONTROLLED:
            left_paddle_mode = PaddleMode.RANDOM
            right_paddle_mode = PaddleMode.RANDOM
        case GameMode.TEST:
            left_paddle_mode = PaddleMode.UPDOWN
            right_paddle_mode = PaddleMode.UPDOWN
        case _:
            left_paddle_mode = PaddleMode.RANDOM
            right_paddle_mode = PaddleMode.RANDOM

    game_state = state.GameState(paddle_modes=[left_paddle_mode, right_paddle_mode ])

    # set object colors based on rendering mode
    if GameSettings.rendering_mode == RenderingMode.BLACK_AND_WHITE:
        game_state.ball_color = Color.white
        game_state.paddle_colors = [Color.white, Color.white]
    else:
        game_state.ball_color = Color.blue
        game_state.paddle_colors = [Color.red, Color.green]

    game_state.reset(verbose=True)

    # path name preparation
    pix_dataset_path    = os.path.join("pix", get_dataset_folder_name(GameSettings.game_mode, GameSettings.rendering_mode))
    phys_dataset_path   = os.path.join("phys")

    # sampling preparation
    if GameSettings.sample_state_and_pix:
        if not args.dataset_export_path:
            raise RuntimeError(f"--dataset_export_path needs to be set!")
        pix_dataset_path = os.path.join(args.dataset_export_path, pix_dataset_path)
        pix_header_filename = os.path.join(pix_dataset_path, "header.csv")
        utils.save_as_csv(filename=pix_header_filename, append=False, values=game_state.get_pix_field_names())
        common_utils.save_metadata(os.path.join(pix_dataset_path, "metadata.json"), common_utils.Metadata(max_pos_value=MAX_POS_VALUE))

    if GameSettings.sample_ball:
        if not args.dataset_export_path:
            raise RuntimeError(f"--dataset_export_path needs to be set!")
        phys_dataset_path = os.path.join(args.dataset_export_path, phys_dataset_path)
        phys_header_filename = os.path.join(phys_dataset_path, "header.csv")
        utils.save_as_csv(filename=phys_header_filename, append=False, values=game_state.get_phys_field_names())
        common_utils.save_metadata(os.path.join(phys_dataset_path, "metadata.json"), common_utils.Metadata(max_pos_value=MAX_POS_VALUE))

    ball_x_min, ball_x_max, ball_y_min, ball_y_max = 1000,0,1000,0
    paused = False
    # game loop
    while True:
        # event handling
        for event in pygame.event.get():
            # window closed
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            # key press
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_p:
                    paused = not paused

                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

                if event.key == pygame.K_F5:
                    game_state.reset(verbose=True)

                if event.key == pygame.K_F12:
                    utils.save_screenshot(display_surface, "", "screenshots", ".png")

        if paused: continue

        # game logic update        

        random_reset_range = random.randint(0, 1000)
        if GameSettings.game_mode == GameMode.RANDOMIZE or GameSettings.game_mode == GameMode.RANDOMIZE_NEAR_EDGES or random_reset_range < GameSettings.reset_probability:
            cooldown_in_effect = game_state.reset_time != -1 and (time.time() - game_state.reset_time) < GameSettings.reset_cooldown_s
            if GameSettings.reset_cooldown_s == 0 or not cooldown_in_effect:
                game_state.reset(verbose=False)
        else:
            game_state.update()

            for obj in game_state.paddles:
                obj.update(game_state)

            game_state.ball.update(game_state)

        # rendering
        if GameSettings.rendering_mode == RenderingMode.GRADIENT:
            utils.draw_gradient_rect(display_surface, Color.black.value, Color.white.value, pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT))
        else:
            display_surface.fill(Color.black.value)

        for obj in game_state.game_objects:
            obj.draw(display_surface, font)


        if GameSettings.reset_paddles_randomly:
            game_state.randomly_reset_paddle_modes()

        # sampling
        pix_csv_filename = ""
        pix_screenshot_filename = ""
        phys_csv_filename = ""
        if GameSettings.sample_state_and_pix:
            pix_csv_filename, pix_screenshot_filename = utils.save_pix_sample(pix_dataset_path, game_state, display_surface, alternative_png_support=args.alternative_png_support)
        if GameSettings.sample_ball:
            phys_csv_filename = utils.save_phys_sample(phys_dataset_path, game_state)            

        if GameSettings.print_ball_samples:
            print(f"sample={game_state.get_phys_field_values()}")

        if GameSettings.print_min_max:
            ball_x = game_state.get_phys_field_values()[2]
            ball_y = game_state.get_phys_field_values()[3]
            ball_x_min = min(ball_x_min, ball_x)
            ball_x_max = max(ball_x_max, ball_x)
            ball_y_min = min(ball_y_min, ball_y)
            ball_y_max = max(ball_y_max, ball_y)
            print(f"ball_x_min={ball_x_min}, ball_x_max={ball_x_max}, ball_y_min={ball_y_min}, ball_y_max={ball_y_max}")

        if GameSettings.sample_ball or GameSettings.sample_state_and_pix:
            saved_samples += 1
            filenames = f"{pix_csv_filename} {pix_screenshot_filename} {phys_csv_filename}"
            if saved_samples % 1000 == 0:
                print(f"Saved {saved_samples:_} samples, {utils.get_human_readable_time_diff(start, time.time())} since start, filenames: {filenames}, scores: left {game_state.scores[0]}, right: {game_state.scores[1]}, paddle collided: {game_state.paddle_collision_count}, paddle lost: {game_state.paddle_lost_count}, reset count: {game_state.reset_count}, paddle mode stats: {game_state.paddle_mode_stats}, mean frames between restarts: {int(game_state.sum_frames_between_restarts / game_state.reset_count)}, mean paddle speed: {get_mean_paddle_speed():.2f}")

        # TODO: add display flip:
        # pygame.display.flip()
        # TODO: also enable vsync: pygame.SCALED flag and the vsync=1 argument to set_mode().

        # vsync + tick
        pygame.display.update()

        if GameSettings.fps > 0:
            frame_per_sec.tick(GameSettings.fps)

if __name__ == "__main__":
    main()