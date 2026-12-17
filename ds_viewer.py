import pygame

import common_train
from phys.phys_settings import BALL_DIAMETER, PADDLE_HEIGHT, PADDLE_WIDTH

SCREEN_WIDTH=400
SCREEN_HEIGHT=400

RED_COLOR = (255, 0, 0)
BLACK_COLOR = (0, 0, 0)
WHITE_COLOR = (255, 255, 255)

if __name__ == "__main__":
    pygame.init()
    font = None
    try:
        pygame.font.init()
        font = pygame.font.SysFont('Arial', 12)
    except NotImplementedError as e:        
        print(f"Font rendering will be disabled: {e}")
    window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Phys DS viewer")
    frame_per_sec = pygame.time.Clock()

    all_samples = common_train.load_samples_from_csv("../monolith/data/nr_pong_v4/phys/v18", verbose=True)

    print(f"{len(all_samples):_}")

    sample_idx = 0

    playback_enabled = 0

    run = True
    while run:
        for event in pygame.event.get():
            # quit
            if event.type == pygame.QUIT:
                run = False

            # keyboard
            if event.type == pygame.KEYUP:
                if event.key == pygame.K_LEFT:                
                    sample_idx -=1                 
                    if sample_idx < 0:
                        sample_idx = len(all_samples) - 1
                    
                    print(all_samples.iloc[sample_idx])
                if event.key == pygame.K_RIGHT:
                    sample_idx +=1                 
                    if sample_idx >= len(all_samples):
                        sample_idx = 0                
                    
                    print(all_samples.iloc[sample_idx])

                if event.key == pygame.K_F5:
                    if playback_enabled == 0:
                        playback_enabled = 1
                        print(f"Playing forward")
                    else:
                        playback_enabled = 0
                        print(f"Playing disabled")

                if event.key == pygame.K_F6:
                    if playback_enabled == 0:
                        playback_enabled = 2
                        print(f"Playing backward")
                    else:
                        playback_enabled = 0
                        print(f"Playing disabled")


        if playback_enabled == 1:
            sample_idx += 1

        if playback_enabled == 2:
            sample_idx -= 1

        # clear the screen
        window.fill(0)

        # extract current sample's value
        current_sample  = all_samples.iloc[sample_idx]
        left_paddle_y   = current_sample["left_paddle_y"]
        right_paddle_y  = current_sample["right_paddle_y"]
        ball_x          = current_sample["ball_x"]
        ball_y          = current_sample["ball_y"]

        # render ball and paddles
        pygame.draw.circle(surface=window, color=WHITE_COLOR, center=(ball_x, ball_y), radius=BALL_DIAMETER//2)
        pygame.draw.rect(window, WHITE_COLOR, (-PADDLE_WIDTH/2,             left_paddle_y-PADDLE_HEIGHT/2,  PADDLE_WIDTH, PADDLE_HEIGHT))
        pygame.draw.rect(window, WHITE_COLOR, (SCREEN_WIDTH-PADDLE_WIDTH/2, right_paddle_y-PADDLE_HEIGHT/2, PADDLE_WIDTH, PADDLE_HEIGHT))

        if font:
            # render labels
            # ball position
            text_surface = font.render(f"{ball_x},{ball_y}", False, RED_COLOR, BLACK_COLOR)
            window.blit(text_surface, dest=(ball_x-text_surface.get_width()/2, ball_y-text_surface.get_height()/2))

            # left paddle position
            text_surface = font.render(f"0,{left_paddle_y}", False, RED_COLOR, BLACK_COLOR)
            window.blit(text_surface, dest=(0, left_paddle_y-text_surface.get_height()/2))

            # left paddle position
            text_surface = font.render(f"400,{right_paddle_y}", False, RED_COLOR, BLACK_COLOR)
            window.blit(text_surface, dest=(350, right_paddle_y-text_surface.get_height()/2))

        pygame.display.flip()
        frame_per_sec.tick(60)

    pygame.quit()
    exit()