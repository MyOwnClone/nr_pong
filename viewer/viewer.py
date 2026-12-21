import copy
import tkinter as tk
import warnings

import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..")) # add parent folder to path

import common_utils
warnings.simplefilter(action='ignore', category=FutureWarning)
from tkinter import *

from viewer_utils import SimulationMode, PaddleMode, Params, center_window, create_slider, get_phys_state

from PIL import ImageTk, Image, ImageDraw

from game.utils import get_random_dir
from pix import pix_data
from phys import phys_data, phys_models
from phys.phys_data import FeatureIdx
from common_train import *
from phys.phys_settings import *
from math2d import *


class Window(Frame):
    def __init__(self, params: Params, device: torch.device, rendering_model : torch.nn.Module, physics_model : torch.nn.Module):
        Frame.__init__(self, None)
        # prepare inference variables
        self.device                                     = device
        self.rendering_model                            = rendering_model
        self.physics_model                              = physics_model
        self.got_reset                                  = False
        self.scores                                     = [0, 0]

        # prepare states
        self.input_sequence                             = None
        self.params                                     = params
        self.dir                                        = None
        self.pix_state : pix_data.InputSample           = None
        self.reset()
        self.last_paddle_bounce_time                    = time.time()
        self.past_positions                             = []
        self.running                                    = True
        self.dir_changed: bool                          = False
        self.right_paddle_past_value                    = -1

        # prepare UI
        self.pack(fill=BOTH, expand=1)
        self.img                = Label(self, image=None, width=self.params.canvas_size, height=self.params.canvas_size)
        self.img.pack(side=tk.TOP)

        self.game_controls_frame = Frame(self)
        self.left_slider        = create_slider(self.params, self.game_controls_frame, "left paddle",    self.params.default_left,   from_value=PADDLE_HEIGHT // 2,  max_value=params.max_pos_value - PADDLE_HEIGHT // 2)
        self.left_slider.grid(row=1, column=0)
        self.right_slider       = create_slider(self.params, self.game_controls_frame, "right paddle",   self.params.default_right,  from_value=PADDLE_HEIGHT // 2,  max_value=params.max_pos_value - PADDLE_HEIGHT // 2, callback=self.player_slider_discretization if params.player_paddle_mode == PaddleMode.PLAYER and params.player_paddle_discrete else None)
        self.right_slider.grid(row=1, column=2)
        self.ball_x_slider      = create_slider(self.params, self.game_controls_frame, "ball x",         self.params.default_ball_x, from_value=0,                   max_value=params.max_pos_value, orient=HORIZONTAL )
        self.ball_x_slider.grid(row=0, column=1)
        self.ball_y_slider      = create_slider(self.params, self.game_controls_frame, "ball y",         self.params.default_ball_y, from_value=0,                   max_value=params.max_pos_value, orient=VERTICAL)
        self.ball_y_slider.grid(row=2, column=1)
        self.game_controls_frame.pack(side=tk.BOTTOM)

        self.options_frame = Frame(self)        
        self.render_trajectory_chk = Checkbutton(self.options_frame, text="Render trajectory", command=self.toggle_trajectory_rendering)
        if self.params.render_trajectory:
            self.render_trajectory_chk.select()
        self.render_trajectory_chk.grid(row=0, column=0)
        self.render_positions_chk = Checkbutton(self.options_frame, text="Render positions", command=self.toggle_positions_rendering)
        if self.params.render_positions:
            self.render_positions_chk.select()
        self.render_positions_chk.grid(row=0, column=1)
        left_paddle_modes = ["None", "Follow"]
        right_paddle_modes = ["None", "Follow", "Player"]
        self.left_paddle_mode_opt = StringVar(value="Follow")
        self.right_paddle_mode_opt = StringVar(value="Follow")

        self.left_paddle_mode_option = OptionMenu(self.options_frame, self.left_paddle_mode_opt, *left_paddle_modes)
        self.left_paddle_mode_option.grid(row=1, column=1)
        self.left_paddle_mode_label = Label(self.options_frame, anchor="w")        
        self.left_paddle_mode_label.config(text="Left paddle mode:")
        self.left_paddle_mode_label.grid(row=1, column=0)

        self.right_paddle_mode_option = OptionMenu(self.options_frame, self.right_paddle_mode_opt, *right_paddle_modes)
        self.right_paddle_mode_option.grid(row=2, column=1)
        self.right_paddle_mode_label = Label(self.options_frame, anchor="w")        
        self.right_paddle_mode_label.config(text="Rigth paddle mode:")
        self.right_paddle_mode_label.grid(row=2, column=0)        

        self.reset_btn          = Button(self.options_frame, text="Reset", command=self.reset)
        self.reset_btn.grid(row=3, column=0)
        self.pause_btn          = Button(self.options_frame, text="Pause/Unpause", command=self.toggle_pause)
        self.pause_btn.grid(row=3, column=1)

        self.options_frame.pack(side=tk.BOTTOM)

        self.refresh()

    def toggle_positions_rendering(self):
        self.params.render_positions = not self.params.render_positions

    def toggle_trajectory_rendering(self):
        self.params.render_trajectory = not self.params.render_trajectory

    def player_slider_discretization(self, value):
        value = int(value)
        if self.right_paddle_past_value > 0:
            diff = abs(value - self.right_paddle_past_value)
            if diff > PADDLE_SPEED:
                if value > self.right_paddle_past_value: # going down
                    new_val = self.right_paddle_past_value + PADDLE_SPEED
                elif value < self.right_paddle_past_value:
                    new_val = self.right_paddle_past_value - PADDLE_SPEED
            else:
                new_val = value
            
            self.right_slider.set(new_val)
            self.right_paddle_past_value = new_val

        else:
            self.right_paddle_past_value = value
        

    def toggle_pause(self):
        self.running = not self.running

    def reset(self):
        self.dir                = get_random_dir()

        if self.params.random_reset_position:
            self.pix_state      = pix_data.InputSample(
                                    left_paddle_y   = random.randint(PADDLE_HEIGHT//2, SCREEN_HEIGHT-PADDLE_HEIGHT//2),
                                    right_paddle_y  = random.randint(PADDLE_HEIGHT//2, SCREEN_HEIGHT-PADDLE_HEIGHT//2),
                                    ball_x          = random.randint(BALL_DIAMETER//2 + MARGIN, SCREEN_WIDTH-BALL_DIAMETER//2-MARGIN),
                                    ball_y          = random.randint(BALL_DIAMETER//2 + MARGIN, SCREEN_HEIGHT-BALL_DIAMETER//2-MARGIN),
                                    max_position    = self.params.max_pos_value
                                )
        else:
            self.pix_state      = pix_data.InputSample(
                                    left_paddle_y   = self.params.default_left, 
                                    right_paddle_y  = self.params.default_right, 
                                    ball_x          = self.params.default_ball_x, 
                                    ball_y          = self.params.default_ball_y, 
                                    max_position    = self.params.max_pos_value
                                )

        self.input_sequence = get_phys_state(self.params.separation_length, phys_data.DatasetSample_V4(
            max_position    = self.params.max_pos_value,
            left_paddle_y   = self.pix_state.left_paddle_y,
            right_paddle_y  = self.pix_state.right_paddle_y,
            ball_x          = self.pix_state.ball_x,
            ball_y          = self.pix_state.ball_y,
            bounced_01      = False,
            dir_x           = self.dir[0],
            dir_y           = self.dir[1],
            ))
        self.past_positions = []
        self.got_reset = True

    def render_image(self):
        input_vector = pix_data.prepare_input_vector(
            state_dict              = self.pix_state,
            n_input_vector_items    = self.params.n_input_vector_items,
            n_input_vector_side     = self.params.n_input_vector_side,
            color_channels          = self.params.in_channels,
        )

        if self.params.print_rendering_input:
            print(f"Pix state: {self.pix_state}")

        with torch.inference_mode():
            predicted = self.rendering_model(input_vector.unsqueeze(dim=0).to(self.device))

        data = predicted[0].cpu().numpy()
        data = np.clip(data, 0, 1)   # clip outliers, matplotlib does similar clipping during plotting ( and prints warnings )

        if self.params.color_channels == 3:
            image_format    = "RGB"
            pil_img         = Image.fromarray(np.uint8(data.reshape(self.params.image_size, self.params.image_size, self.params.color_channels)*255), image_format)
        else:
            #if image is grayscale, you need to reshape it as (h x w) NOT as (h x w x 1) https://stackoverflow.com/questions/63367136/pil-typeerror-cannot-handle-this-data-type-1-1-1-u1
            image_format    = "L"
            pil_img         = Image.fromarray(np.uint8(data.reshape(self.params.image_size, self.params.image_size)*255), image_format)
        
        pil_img = pil_img.resize((self.params.canvas_size, self.params.canvas_size), Image.NEAREST)    

        if self.params.render_trajectory:
            draw_img = ImageDraw.Draw(pil_img)
            for idx in range(len(self.past_positions)-1):
                pos1 = self.past_positions[idx]                
                pos2 = self.past_positions[idx+1]
                draw_img.line([pos1, pos2], fill="red", width=1)

        if self.params.render_positions:
            draw_img = ImageDraw.Draw(pil_img)
            if len(self.past_positions) > 0:
                # render ball_position
                # pos scaled by canvas size
                ball_x_canvas = (self.pix_state.ball_x/self.params.max_pos_value)*self.params.canvas_size
                ball_y_canvas = (self.pix_state.ball_y/self.params.max_pos_value)*self.params.canvas_size
                draw_img.text((ball_x_canvas, ball_y_canvas), text=f"{self.pix_state.ball_x},{self.pix_state.ball_y}", fill="red")

                # render paddle positions
                left_paddle_y = self.pix_state.left_paddle_y
                right_paddle_y = self.pix_state.right_paddle_y   

                # pos scaled by canvas size             
                left_paddle_y_canvas = (self.pix_state.left_paddle_y/self.params.max_pos_value) * self.params.canvas_size
                right_paddle_y_canvas = (self.pix_state.right_paddle_y/self.params.max_pos_value) * self.params.canvas_size

                # paddles
                draw_img.text((0, left_paddle_y_canvas), text=f"{left_paddle_y}", fill="blue")
                draw_img.text((self.params.canvas_size-25, right_paddle_y_canvas), text=f"{right_paddle_y}", fill="red")

            
        return ImageTk.PhotoImage(pil_img)

    def get_ui_paddle_mode(self, opt):
        match opt.get():
            case "None":
                return PaddleMode.NONE
            case "Player":
                return PaddleMode.PLAYER
            case "Follow":
                return PaddleMode.FOLLOW

    def update(self):
        # if not in simulation mode, all is controlled by UI sliders
        if self.params.simulation_mode == SimulationMode.NONE:
            self.pix_state.left_paddle_y        = self.left_slider.get()
            self.pix_state.right_paddle_y       = self.right_slider.get()
            self.pix_state.ball_x               = self.ball_x_slider.get()
            self.pix_state.ball_y               = self.ball_y_slider.get()
        

        match self.params.simulation_mode:
            case SimulationMode.NN:
                self.nn_simulate_physics()
            case SimulationMode.DETERMINISTIC:
                self.deterministic_simulate_physics()
            case SimulationMode.HYBRID:
                self.hybrid_simulate_physics()
            case _:
                raise RuntimeError("Unknown mode!")

        # save past positions for trajectory drawing
        ball_x_to_save = (self.pix_state.ball_x/self.params.max_pos_value)*self.params.canvas_size
        ball_y_to_save = (self.pix_state.ball_y/self.params.max_pos_value)*self.params.canvas_size
        self.past_positions.append((ball_x_to_save, ball_y_to_save))

        # update paddles or make them follow ball
        self.pix_state.left_paddle_y = self.get_paddle_pos(is_npc=True)
        self.pix_state.right_paddle_y = self.get_paddle_pos(is_npc=False)

        self.got_reset = False


    def get_paddle_pos(self, is_npc:bool = True):
        paddle_y = self.pix_state.left_paddle_y if is_npc else self.pix_state.right_paddle_y
        paddle_mode = self.params.npc_paddle_mode if is_npc else self.params.player_paddle_mode

        if paddle_mode == PaddleMode.FOLLOW:
            if paddle_y < self.pix_state.ball_y:
                paddle_y += PADDLE_SPEED
            if paddle_y > self.pix_state.ball_y:
                paddle_y -= PADDLE_SPEED
            if paddle_y < PADDLE_HEIGHT // 2:
                paddle_y = PADDLE_HEIGHT // 2
            if paddle_y > self.params.max_pos_value - PADDLE_HEIGHT // 2:
                paddle_y = self.params.max_pos_value - PADDLE_HEIGHT // 2
        else:
            paddle_y = self.left_slider.get() if is_npc else self.right_slider.get()

        return paddle_y


    def render(self):
        if self.rendering_model:
            img_data = self.render_image()
        else:
            img_data = None
        self.img.config(image=img_data)
        self.img.image = img_data
        self.img.place(x=0, y=0)
        self.after(self.params.refresh_interval_ms, self.refresh)

    def refresh(self):
        # update paddle mode based on user preferences from UI
        self.params.player_paddle_mode  = self.get_ui_paddle_mode(self.right_paddle_mode_opt)            
        self.params.npc_paddle_mode     = self.get_ui_paddle_mode(self.left_paddle_mode_opt)

        self.winfo_toplevel().wm_title(f"{self.params.app_title}: left: {self.scores[0]} right: {self.scores[1]}")

        if self.running:
            self.update()
        self.render()

    def nn_simulate_physics(self):
        if not self.physics_model:
            return

        # backup old state
        old_pix_state: pix_data.InputSample = copy.deepcopy(self.pix_state)

        # prepare model inputs, call the physics model, convert them back to the phys state

        with torch.no_grad():
            physics_model_out       = self.physics_model(self.input_sequence.unsqueeze(0).to(self.device)).to(self.device)
            physics_model_out       = physics_model_out.clamp(0, 1)

        # roll the items to the past
        self.input_sequence = torch.roll(self.input_sequence, shifts=-1, dims=0)
        # save the model prediction as most recent item
        self.input_sequence[-1] = physics_model_out[0]

        max_value = self.params.max_pos_value

        # denormalize outputs from NN
        ball_x      = int(physics_model_out[0][FeatureIdx.BALL_X].item() * max_value)
        ball_y      = int(physics_model_out[0][FeatureIdx.BALL_Y].item() * max_value)
        bounced_01  = bool(round(physics_model_out[0][FeatureIdx.BOUNCED_01].item(), 0))
        dir_x       = 1 if (int(physics_model_out[0][FeatureIdx.DIR_X].item()*2)-1) >= 0 else -1
        dir_y       = 1 if (int(physics_model_out[0][FeatureIdx.DIR_Y].item()*2)-1) >= 0 else -1

        # override paddle positions cause they are controlled by the program, not by the NN
        self.input_sequence[-1][FeatureIdx.LEFT_PADDLE_Y] = self.pix_state.left_paddle_y  / max_value
        self.input_sequence[-1][FeatureIdx.RIGHT_PADDLE_Y] = self.pix_state.right_paddle_y / max_value

        # put the rounded values back as input to the model b/c model saw rounded values in DS too
        self.input_sequence[-1][FeatureIdx.BALL_X] = ball_x / max_value
        self.input_sequence[-1][FeatureIdx.BALL_Y] = ball_y / max_value
        self.input_sequence[-1][FeatureIdx.BOUNCED_01] = float(int(bounced_01))
        self.input_sequence[-1][FeatureIdx.DIR_X] = float(int(dir_x+1)/2)
        self.input_sequence[-1][FeatureIdx.DIR_Y] = float(int(dir_y+1)/2)

        self.pix_state.ball_x   = ball_x
        self.pix_state.ball_y   = ball_y

        # the following vars are not updated by ball physics simulation, so we just use previous values
        self.pix_state.left_paddle_y    = old_pix_state.left_paddle_y
        self.pix_state.right_paddle_y   = old_pix_state.right_paddle_y
        self.pix_state.max_position     = old_pix_state.max_position

        if self.params.print_simulation_updates:
            print(f"Simulation: pos_x={self.pix_state.ball_x:.2f}, pos_y={self.pix_state.ball_y:.2f}, dir_x={dir_x:.2f}, dir_y={dir_y:.2f}, dir_changed={self.dir_changed}")

        if self.params.npc_paddle_mode is PaddleMode.FOLLOW:
            self.left_slider.set(self.pix_state.left_paddle_y)

        if self.params.player_paddle_mode is PaddleMode.FOLLOW:
            self.right_slider.set(self.pix_state.right_paddle_y)
        
        self.ball_x_slider.set(self.pix_state.ball_x)
        self.ball_y_slider.set(self.pix_state.ball_y)

        # outside
        self.handle_ball_outside()
       
    def handle_ball_outside(self):
        screen_width    = SCREEN_WIDTH
        # over right edge, point for left player
        if self.pix_state.ball_x > (screen_width-BALL_DIAMETER//2):
            self.reset()
            self.scores[0] += 1
        # over left edge, point for right player
        if (self.pix_state.ball_x < BALL_DIAMETER//2):
            self.reset()
            self.scores[1] += 1

    def hybrid_simulate_physics(self):
        # do deterministic simulation
        self.deterministic_simulate_physics()

        # do NN simulation
        physics_model_out       = self.physics_model(self.input_sequence.unsqueeze(0).to(self.device)).to(self.device)

        max_value = self.params.max_pos_value

        ball_x      = int(physics_model_out[0][FeatureIdx.BALL_X].item() * max_value)
        ball_y      = int(physics_model_out[0][FeatureIdx.BALL_Y].item() * max_value)

        print(f"Hybrid mode: simulated ball xy={(self.pix_state.ball_x, self.pix_state.ball_y)}, predicted ball xy={(ball_x, ball_y)}")

        self.append_state_to_input_sequence()

    def append_state_to_input_sequence(self):
        # update the sequence history used for the NN with values from deterministic sim
        # roll the items to the past
        self.input_sequence = torch.roll(self.input_sequence, shifts=-1, dims=0)
        # save the model prediction as most recent item
        self.input_sequence[-1] = phys_data.v4_item_to_tensor(
            phys_data.DatasetSample_V4(
                left_paddle_y   = self.pix_state.left_paddle_y, 
                right_paddle_y  = self.pix_state.right_paddle_y, 
                ball_x          = self.pix_state.ball_x, 
                ball_y          = self.pix_state.ball_y, 
                dir_changed     = self.dir_changed, 
                bounced_01      = self.dir_changed, 
                dir_x           = self.dir[0], 
                dir_y           = self.dir[1], 
                max_position    = self.pix_state.max_position
            ), 
            max_as_attrib=True
        )

    def deterministic_simulate_physics(self):
        screen_height = SCREEN_WIDTH

        self.pix_state.ball_x += BALL_SPEED * self.dir[0]
        self.pix_state.ball_y += BALL_SPEED * self.dir[1]

        # outside
        self.handle_ball_outside()

        self.dir_changed = False

        # bounce off the top and bottom edges
        if (self.pix_state.ball_y < BALL_DIAMETER//2) or self.pix_state.ball_y > (screen_height-BALL_DIAMETER//2):
            self.dir[1] = -self.dir[1]
            self.dir_changed = True

        # collision check
        circle = Circle(pos=Vector2d(self.pix_state.ball_x, self.pix_state.ball_y), radius=BALL_DIAMETER//2)
        left_paddle_rect = Rectangle(center=Vector2d(0, self.pix_state.left_paddle_y), width=PADDLE_WIDTH, height=PADDLE_HEIGHT)
        right_paddle_rect = Rectangle(center=Vector2d(SCREEN_WIDTH, self.pix_state.right_paddle_y), width=PADDLE_WIDTH, height=PADDLE_HEIGHT)

        time_diff = time.time() - self.last_paddle_bounce_time
        if (rect_circle_collision_clamp(left_paddle_rect, circle) or rect_circle_collision_clamp(right_paddle_rect, circle)) and time_diff > 1:
            self.dir[0] = -self.dir[0]
            self.last_paddle_bounce_time = time.time()
            self.dir_changed = True

        # set UI slider positions
        self.left_slider.set(self.pix_state.left_paddle_y)
        self.ball_x_slider.set(self.pix_state.ball_x)
        self.ball_y_slider.set(self.pix_state.ball_y)

        self.append_state_to_input_sequence()

    def on_up_key(self, event):
        if self.pix_state.right_paddle_y > (PADDLE_HEIGHT//2):
            self.pix_state.right_paddle_y -= PADDLE_SPEED
            self.right_slider.set(self.pix_state.right_paddle_y)

    def on_down_key(self, event):
        if self.pix_state.right_paddle_y < SCREEN_HEIGHT-(PADDLE_HEIGHT//2):
            self.pix_state.right_paddle_y += PADDLE_SPEED
            self.right_slider.set(self.pix_state.right_paddle_y)

if __name__ == "__main__":
    # initialize app and device
    app_params= Params()
    inference_device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"

    app_params.max_pos_value = common_utils.load_dict_from_file("metadata.json")["max_pos_value"]

    print(f"Device: {inference_device}")
    print(f"Loading models...")

    # model loading
    rendering_model_name    = "pix/models/nr-pong-pix_PixelShuffler_64_lr001_hd96_bs8_dsfrac1.0,0.5_ogds_nb3_20.12_2026_13_56_epoch_40_loss_tr_5.649908e-03_tst_5.426513e-03.pth_20.12_2026_16_10_.pth" #"pix/models/nr-pong-pix_PixelShuffler_64_lr001_hd96_bs8_dsfrac1.0,0.5_ogds_nb3_20.12_2026_13_56_epoch_40_loss_tr_5.649908e-03_tst_5.426513e-03.pth_20.12_2026_16_10_.pth" #"pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_15_28_.pth" # "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_16_37_.pth" #"pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_16_22_.pth" #"pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_15_28_.pth" #"pix/models/grad-dsv4-shuffler-hc64-relu-tanh-fracs-1-0.5_model__31.07_2026_04_03_.pth"
    physics_model_name      = "phys/models/nr-pong-physics_ep130_LSTMLinBNBidir_lr001_hd128_nl3_bs8192_sl10_dsfr1_gcn1.0_drp0.1_20.12_2026_10_16_loss_tr_6.425435e-04_tst_5.680417e-04.pth_20.12_2026_10_17_.pth" #"phys/models/nr-pong-physics-v13_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen14__model__02.11_2026_08_08_epoch_66_loss_tr_3.401572e-04_tst_3.491572e-04.pth" #"phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs8192__model__30.10_2026_08_13_epoch_71_loss_tr_3.418375e-04_tst_3.526615e-04.pth"
    

    loaded_rendering_model  = load_model(path=rendering_model_name, device=inference_device, cls=app_params.rendering_model_cls, 
                                            in_channels             = 1, #app_params.n_input_vector_items, #1, 
                                            out_channels            = app_params.color_channels,
                                            #early_hc_koef           = 8,
                                            #middle_hc_koef          = 4,
                                            #late_hc_koef            = 2,
                                            hidden_channels         = 96,
                                            #dropout_prob            = 0,
                                            #hidden_activation_cls   = torch.nn.ReLU,
                                            #last_activation_cls     = torch.nn.Tanh,
                                         )

    app_params.separation_length = 10
    
    loaded_physics_model    = load_model(path=physics_model_name, device=inference_device, cls=phys_models.NrPongPhysLSTMLinBNBidir,
                                         input_size  = 7,
                                         out_features = 7,
                                         hidden_size = 128,  #128, #64,
                                         num_layers  = 3,  #3,
                                         separation_length=app_params.separation_length
                                         )
    print(f"Models loaded")

    # create window, app and event loop
    root = Tk()
    app = Window(params=app_params, device=inference_device, rendering_model=loaded_rendering_model, physics_model=loaded_physics_model)
    root.wm_title(app_params.app_title)
    root.geometry(f"{app_params.window_width}x{app_params.window_height}")
    root.bind("<Up>", app.on_up_key)
    root.bind("<Down>", app.on_down_key)
    root.lift() 
    if app_params.always_on_top:
        root.attributes('-topmost', True);      
    root.focus_force() # always on top & focus
    center_window(app_params, root)
    root.mainloop()