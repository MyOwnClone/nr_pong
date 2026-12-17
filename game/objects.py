import copy
import random

import pygame

import utils
from phys.phys_settings import MAX_POS_VALUE, PADDLE_HEIGHT, PADDLE_SPEED_MULT_MAX, PADDLE_SPEED_MULT_MIN, PADDLE_WIDTH, BALL_DIAMETER, BALL_SPEED, SCREEN_WIDTH, SCREEN_HEIGHT, PADDLE_SPEED, MARGIN
from settings import GameSettings, GameStats, PaddleMode

import sys
sys.path.append("../..")
from math2d import *


class BaseObject(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.color = None

class Ball(BaseObject):
    def __init__(self):
        super().__init__()
        self.dir : tuple[int, int] = utils.get_random_dir()
        self.prev_dir : tuple[int, int] = (0,0)
        self.dir_changed : bool = False

        self.radius = BALL_DIAMETER //2
        self.center = (0, 0)
        self.prev_dist = None
        self.frame_count = 0
        self.bounced = False

    def update(self, state)->None:
        game_over_verbose_reset = False
        self.frame_count += 1
        bounced_top = False
        bounced_bottom = False
        paddle_collision = False
        self.prev_dir = copy.deepcopy(self.dir)
        state.left_lost = False
        state.right_lost = False

        # move
        move_x = self.dir[0] * BALL_SPEED
        move_y = self.dir[1] * BALL_SPEED
        self.center = (self.center[0] + move_x, self.center[1]+move_y)

        state.save_ball_positions()

        # if reaches left or right edge, game round over, reset        
        if self.center[0] + self.radius >= (SCREEN_WIDTH):
            state.scores[0] += 1
            state.right_lost = True
            state.paddle_lost_count += 1
            state.reset(verbose=game_over_verbose_reset)

        if self.center[0] - self.radius <= 0:
            state.scores[1] += 1
            state.left_lost = True
            state.paddle_lost_count += 1
            state.reset(verbose=game_over_verbose_reset)
        
        # bounced top
        if self.center[1] - self.radius < 0:
            self.dir[1] = 1
            bounced_top = True

        # bounced bottom
        if self.center[1] + self.radius > SCREEN_HEIGHT:
            self.dir[1] = -1
            bounced_bottom = True
               
        # check if collides with paddles        
        circle = Circle(pos=Vector2d(self.center[0], self.center[1]), radius=BALL_DIAMETER//2)
        for idx, obj in enumerate(state.paddles):
            paddle_rect = Rectangle(center=Vector2d(obj.center[0], obj.center[1]), width=PADDLE_WIDTH, height=PADDLE_HEIGHT)
            if rect_circle_collision_clamp(paddle_rect, circle):
                paddle_on_the_left = idx == 0
                if paddle_on_the_left:
                    self.dir[0] = 1
                else:
                    self.dir[0] = -1
                paddle_collision = True        

        self.dir_changed = self.prev_dir[0] != self.dir[0] or self.prev_dir[1] != self.dir[1]

        if len(state.ball_positions) > GameSettings.last_pos_count:
            state.ball_positions.pop(0)
        
        position_count = len(state.ball_positions)
        if position_count > 2:
            for idx in range(1, position_count):
                last    = state.ball_positions[idx-1]
                cur     = state.ball_positions[idx]
                dist    = utils.get_distance(last, cur)

                if GameSettings.print_distances:
                    print(f"dist={dist}")

                if GameSettings.check_same_distance and self.prev_dist:
                    if dist != self.prev_dist and GameSettings.print_different_distances:
                        print(f"Different distance {dist} than the last {self.prev_dist}!")
                    
                self.prev_dist = dist

        if paddle_collision:
            state.paddle_collision_count += 1            

        if paddle_collision or bounced_top or bounced_bottom:
            state.bounced_01 = True
        else:
            state.bounced_01 = False

    def set_color(self, color)->None:
        self.color = color

    def draw(self, surface, font)->None:
        pygame.draw.circle(surface, self.color.value, center=(self.center[0], self.center[1]), radius=BALL_DIAMETER // 2)

        if GameSettings.render_fonts and font:
            text_surface = font.render(f"{self.center[0]},{self.center[1]}", False, (255, 0, 0), (0,0,0))
            surface.blit(text_surface, dest=(self.center[0]-text_surface.get_width(), self.center[1]-text_surface.get_height()/2))

class Paddle(BaseObject):
    def __init__(self, position):
        super().__init__()
        self.center = position

    @property
    def top(self):
        return self.center[1] - PADDLE_HEIGHT/2

    @property
    def left(self): 
        return self.center[0] - PADDLE_WIDTH/2

    @property
    def bottom(self):
        return self.center[1] + PADDLE_HEIGHT/2

    @property
    def right(self):
        return self.center[0] + PADDLE_WIDTH/2

    def set_top(self, top):
        self.center = (self.center[0],top+PADDLE_HEIGHT//2)

    def set_bottom(self, bottom):
        self.center = (self.center[0],bottom-PADDLE_HEIGHT//2)

    def get_paddle_speed(self):
        if GameSettings.randomize_paddle_speed:
            value = random.uniform(PADDLE_SPEED_MULT_MIN, PADDLE_SPEED_MULT_MAX) * PADDLE_SPEED
            #print(f"random paddle speed: {value}")
        else:
            value = PADDLE_SPEED

        GameStats.paddle_speed_sum += value
        GameStats.paddle_speed_change_count += 1
        return int(value)

    def set_color(self, color)->None:
        self.color = color

    def draw(self, surface, font)->None:
        pygame.draw.rect(surface, self.color.value, pygame.Rect(self.center[0]-PADDLE_WIDTH/2, self.center[1]-PADDLE_HEIGHT/2, PADDLE_WIDTH, PADDLE_HEIGHT))

        if GameSettings.render_fonts and font:
            text_surface = font.render(f"{self.center[0]},{self.center[1]}", False, (255, 0, 0), (0,0,0))
            pos_adjustment = -text_surface.get_width() if self.center[0] > 0 else 0
            surface.blit(text_surface, dest=(self.center[0]+pos_adjustment, self.center[1]-text_surface.get_height()/2))

class PlayerPaddle(Paddle):
    def __init__(self, pos):
        super().__init__(pos)

    def update(self, state)->None:
        pressed_keys = pygame.key.get_pressed()

        if self.top > 0:
            if pressed_keys[pygame.K_UP]:
                self.center = (self.center[0], int(self.center[1] - self.get_paddle_speed()))

        if self.bottom < SCREEN_HEIGHT:
            if pressed_keys[pygame.K_DOWN]:
                self.center = (self.center[0], int(self.center[1] + self.get_paddle_speed()))

class AIPaddle(Paddle):
    def __init__(self, position):
        super().__init__(position)
        self.update_counter = 0

    def update(self, state)->None:
        ball_y = state.ball.center[1]
        ball_y += random.randint(-GameSettings.position_noise, GameSettings.position_noise) # add noise so AI is not that precise and does not have precise knowledge of ball's position

        #if self.update_counter % GameSettings.ai_frame_skip == 0:
        if ball_y < self.center[1] and self.top > 0:
            self.center = (self.center[0], int(self.center[1]-self.get_paddle_speed()))
        elif ball_y > self.center[1] and self.bottom < SCREEN_HEIGHT:
            self.center = (self.center[0], int(self.center[1]+self.get_paddle_speed()))

        #print(f"center={self.center}")

        self.update_counter += 1

class RandomPaddle(Paddle):
    def __init__(self, position):
        super().__init__(position)

    def update(self, state)->None:
        if random.randint(0, 100) > 50 and self.top > 0:
            self.center = (self.center[0], int(self.center[1]-self.get_paddle_speed()))
        elif self.bottom < SCREEN_HEIGHT:
            self.center = (self.center[0], int(self.center[1]+self.get_paddle_speed()))

class UpDownPaddle(Paddle):
    def __init__(self, position):
        super().__init__(position)
        self.dir = random.sample([-1, 1], k=1)[0]

    def update(self, state)->None:
        pos_diff = int(self.get_paddle_speed()*self.dir)
        self.center = (self.center[0], int(self.center[1]+pos_diff))
        if self.top < 0:
            self.set_top(0)
            self.dir = -self.dir
            
        if self.bottom > SCREEN_HEIGHT:
            self.set_bottom(SCREEN_HEIGHT)
            self.dir = -self.dir        
        

def paddle_mode_to_cls(mode)->type:
    match mode:
        case PaddleMode.AI:
            return AIPaddle
        case PaddleMode.RANDOM:
            return RandomPaddle
        case PaddleMode.PLAYER:
            return PlayerPaddle
        case PaddleMode.NONE:
            return Paddle
        case PaddleMode.UPDOWN:
            return UpDownPaddle
    return None