from enum import IntEnum
import os
from dataclasses import dataclass, asdict

import torch
from torch.utils.data.dataset import Dataset

import common_utils


@dataclass
class DatasetSample_V4:
    # paddle data
    left_paddle_y   : int       = -1
    right_paddle_y  : int       = -1

    # ball position data, -1 indicates that var is not set
    ball_x          : int       = -1
    ball_y          : int       = -1

    # direction data
    dir_x           : int       = 0
    dir_y           : int       = 0
    left_lost       : bool      = 0
    right_lost      : bool      = 0

    dir_changed     : bool      = 0

    max_position    : int       = 0

    got_reset_01     : bool     = False
    bounced_01      : bool      = False

class FeatureIdx(IntEnum):
    LEFT_PADDLE_Y = 0
    RIGHT_PADDLE_Y = 1
    BALL_X = 2
    BALL_Y = 3
    BOUNCED_01 = 4
    DIR_X = 5
    DIR_Y = 6

def v4_item_to_tensor(sample:DatasetSample_V4, max_as_attrib:bool=False, max_value:float = None)->torch.tensor:
    if max_value is not None:
        max_val = max_value
    else:
        if max_as_attrib:
            if hasattr(sample, 'max_position'):
                max_val = sample.max_position
            else:
                max_val = sample.max
        else:
            max_val = sample['max']

    left_paddle_y   = sample.left_paddle_y / max_val
    right_paddle_y  = sample.right_paddle_y / max_val
    ball_x          = sample.ball_x / max_val
    ball_y          = sample.ball_y / max_val
    dir_x           = (sample.dir_x+1)/2
    dir_y           = (sample.dir_y+1)/2
    left_lost       = int(sample.left_lost)
    right_lost      = int(sample.right_lost)

    dir_changed     = int(sample.dir_changed)    

    got_reset_01    = int(sample.got_reset_01)
    bounced_01      = int(sample.bounced_01)

    return torch.tensor([left_paddle_y, right_paddle_y, ball_x, ball_y, bounced_01, dir_x, dir_y], dtype=torch.float32)


class NrPongPhysDataset_V4(Dataset):
    def __init__(self, samples:list, separation_length:int, max_value:int):
        # reference: https://docs.pytorch.org/tutorials/beginner/data_loading_tutorial.html
        super().__init__()

        self.samples        = samples
        self.target_length  = separation_length+1 # we want 1 more for target item
        self.max_value      = max_value

    def __len__(self)->int:
        return len(self.samples)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx   = idx.tolist()

        arr = []
        iter_idx = idx

        while iter_idx >= 0:
            sample = self.samples.iloc[iter_idx]

            if not sample.got_reset_01:
                arr.append(v4_item_to_tensor(sample, max_value=self.max_value))

                if len(arr) == self.target_length:
                    break
            else:
                # if we encounter got_reset, we encounter a sequence boundary, stop - because items beyond reset belong to different run
                # we can use the got_reset item, but never go beyond it, because that is sequence delimiter
                # if len(arr) > 0 and we are in this branch it means we came to it from sequence "after" it
                # if len(arr) == 0 that would mean we started on it and then would go lower, which is ok
                if len(arr) > 0:                     
                    break   

            iter_idx -= 1

        arr.reverse()

        got_trimmed = len(arr) != self.target_length

        # if the resulting array is shorther than separation length, iether by indexing beyond the bounds or by enountering got_reset, pad it
        # pad by using the earliest item in the sequence

        padded_items = []

        if idx == 0: #
            sample = self.samples.iloc[iter_idx]
            arr.append(v4_item_to_tensor(sample, max_value=self.max_value))

        if len(arr) == 0:
            raise RuntimeError(f"len(arr) == {len(arr)}, idx = {idx}, sample.get_reset_01={sample.got_reset_01}. Hint: It is possible that no sample in the dataset exists that has get_reset_01 equal to zero.")

        if got_trimmed:
            to_pad = self.target_length - len(arr)            
            padder = arr[0]
            for _ in range(to_pad):
                padded_items.append(padder)

        result = padded_items + arr
        prediction = result[-1]
        result.pop() # remove the prediction
            
        return torch.stack(result), prediction


@dataclass
class Metadata:
    x_max_value             : int       = 0


def save_metadata(hyperparams, max_value):
    metadata = Metadata()

    metadata.x_max_value = int(max_value)

    # save metadata
    common_utils.save_dict_to_file(asdict(metadata), os.path.join("..", hyperparams.metadata_filename))
    print(f"max_value = {max_value}")
