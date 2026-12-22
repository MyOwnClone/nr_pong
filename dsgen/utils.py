import random
import os
import datetime
from PIL import Image
import dateutil.relativedelta
import math
import pygame

def get_random_dir()->list:
    possible_dirs = [-1, 1]
    return [random.sample(possible_dirs, 1)[0], random.sample(possible_dirs, 1)[0]]


# https://stackoverflow.com/questions/62336555/how-to-add-color-gradient-to-rectangle-in-pygame
def draw_gradient_rect(window : pygame.Surface, left_colour, right_colour, target_rect : pygame.Rect)->None:
    """ Draw a horizontal-gradient filled rectangle covering <target_rect> """
    colour_rect = pygame.Surface( ( 2, 2 ) )                                   # tiny! 2x2 bitmap
    pygame.draw.line( colour_rect, left_colour,  ( 0,0 ), ( 1,0 ) )            # left colour line
    pygame.draw.line( colour_rect, right_colour, ( 0,1 ), ( 1,1 ) )            # right colour line
    colour_rect = pygame.transform.smoothscale( colour_rect, ( target_rect.width, target_rect.height ) )  # stretch!
    window.blit( colour_rect, target_rect )

def get_all_files(directory : str, extension : str=None)->list[str]:
    result = []
    for filename in os.listdir(directory):            
        if not extension or (extension and filename.endswith(extension)):
            result.append(filename)

    return result

def get_number_suffix(filename : str, extension_w_dot : str)->int:
    filename = filename.removesuffix(extension_w_dot)
    pieces = filename.split("_")
    return pieces[1] if len(pieces) > 1 else pieces[0]
    
def get_last_number(directory : str, extension_w_dot : str)->int:
    all_files = get_all_files(directory, extension_w_dot)
    suffixes = [int(get_number_suffix(filename, extension_w_dot)) for filename in all_files]
    sorted_suffixes = sorted(suffixes, reverse=True)
    return sorted_suffixes[0] if len(sorted_suffixes) > 0 else 0

g_last_screenshot_number = -1
    
def get_next_filename(filename : str, directory : str, extension_w_dot : str)->str:
    global g_last_screenshot_number
    if g_last_screenshot_number == -1:
        g_last_screenshot_number = get_last_number(directory, extension_w_dot)

    if len(filename) > 0:
        real_filename = f"{filename}_{g_last_screenshot_number+1}{extension_w_dot}"
    else:
        real_filename = f"{g_last_screenshot_number + 1}{extension_w_dot}"

    g_last_screenshot_number += 1

    return os.path.join(directory, real_filename)
    
def save_screenshot(surface : pygame.Surface, filename : str, directory : str, extension_w_dot: str, alternative_png_support:bool=False)->str:
    # ~ for home folder is not resolved properly, fixing it here
    filename = os.path.expanduser(filename) 
    directory = os.path.expanduser(directory)
    
    if not os.path.exists(directory):
        os.mkdir(directory)    

    filename = get_next_filename(filename, directory, extension_w_dot)

    # if you get errors here, but device has a lot of free space, it will be probably a INODE problem, you are out of free inodes...
    # use `df -hi`` and check the IFree value for /dev/nvme*, if it is 0, you need to move some files out of that partition    
    if alternative_png_support:
        # this can be used when user has pygame without built in PNG support: `NotImplementedError: saving images of extended format is not available`
        # because it is doing more operations it is presumably slower, avoid if not really needed
        img = Image.frombytes("RGB",(surface.get_width(),surface.get_height()), pygame.image.tobytes(surface, "RGB",False))
        img.save(filename)
    else:
        pygame.image.save_extended(surface, filename)

    return filename

def create_dir_if_non_existent(path_and_filename : str)->None:
    path_wo_filename = os.path.dirname(path_and_filename)
    path_wo_filename = os.path.expanduser(path_wo_filename) # ~ for home folder is not resolved properly, fixing it here
    if len(path_wo_filename) > 0 and not os.path.exists(path_wo_filename):
        #os.makedirs(name=path_wo_filename, exist_ok=True)
        raise RuntimeError(f"Folder '{path_wo_filename}' does not exist! Please create it by using `./create_dataset_folder.sh`! Dataset folders need to be outside of VSCode project folder (VSCode can crash if too many files are there). Automatic folder creation is disabled to prevent overwriting user data. Please create datasets/nr_pongphys and datasets/nr_pong/pix folders in directory outside this repository. ")

def save_as_csv(filename : str, append : bool, values : list)->None:
    create_dir_if_non_existent(filename)
    filename = os.path.expanduser(filename) # ~ for home folder is not resolved properly, fixing it here
    with open(filename, "a" if append else "w") as f:
        f.write(','.join([str(value) for value in values]))
        f.write("\n")

def save_pix_sample(folder : str, state, surface : pygame.Surface, alternative_png_support:bool=False)->tuple[str, str]:    
    screenshot_filename = save_screenshot(surface, "", os.path.join(folder, "screenshots"), ".png", alternative_png_support=alternative_png_support)
    values = state.get_pix_field_values()
    values[-1] = os.path.basename(screenshot_filename)
    csv_filename = os.path.join(folder, "samples.csv")
    save_as_csv(csv_filename, append=True, values=values)
    return csv_filename, screenshot_filename

def save_phys_sample(folder : str, state)->tuple[str, str]:    
    values = state.get_phys_field_values()
    csv_filename = os.path.join(folder, "samples.csv")
    save_as_csv(csv_filename, append=True, values=values)
    return csv_filename

def get_human_readable_time_diff(start : float, end : float)->str:
    rd = dateutil.relativedelta.relativedelta(datetime.datetime.fromtimestamp(end), datetime.datetime.fromtimestamp(start))
    return f"{rd.days}d, {rd.hours}h, {rd.minutes}m, {rd.seconds}s"

def get_distance(pos0, pos1)->float:
    x = pos0[0] - pos1[0]
    y = pos0[1] - pos1[1]
    return math.sqrt(x**2 + y**2)