import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset

import common_train
from common_train import load_samples_from_csv
import common_utils
from pix.pix_hyperparams import Hyperparams


@dataclass
class InputSample:
    max_position            : int
    left_paddle_y           : int
    right_paddle_y          : int
    ball_x                  : int
    ball_y                  : int
    screenshot_filename     : str = ""

def prepare_input_vector(state_dict:InputSample, n_input_vector_items:int, n_input_vector_side:int=4, color_channels:int=3, multi_copy_input_vector:bool=True, repeat_input_channels:bool=False, enable_reshape:bool=True)->torch.Tensor:
    input_vector = torch.zeros(n_input_vector_items, dtype=torch.float32)

    for idx in range(0, n_input_vector_items, 4):
        input_vector[idx + 0] = state_dict.left_paddle_y / state_dict.max_position
        input_vector[idx + 1] = state_dict.right_paddle_y / state_dict.max_position
        input_vector[idx + 2] = state_dict.ball_x / state_dict.max_position
        input_vector[idx + 3] = state_dict.ball_y / state_dict.max_position

        if not multi_copy_input_vector:
            break

    if enable_reshape:
        input_vector = input_vector.reshape(n_input_vector_side, n_input_vector_side).unsqueeze(dim=0)
    else:
        input_vector = input_vector.unsqueeze(dim=-1).unsqueeze(dim=-1)

    if repeat_input_channels and color_channels > 1:
        input_vector = input_vector.repeat(3, 1, 1)

    return input_vector


def get_samples(root_dir:str, fraction:float=1.0,  max_pos_value:int=400)->tuple[list[dict], list[str]]:
    base_path = os.path.join(os.path.abspath(''), root_dir)
    samples = load_samples_from_csv(root_dir)

    # shuffle samples
    # Default None results in sampling with the current state of np.random.
    samples = samples.sample(frac=1).reset_index(drop=True)

    if fraction < 1.0:
        fraction_size = int(len(samples) * fraction)
        samples = samples.head(fraction_size)
        print(f"Returning {fraction} fraction of the OG dataset, {len(samples):_} items...")
    else:
        print(f"Returning full dataset, {len(samples):_} items...")


    state_dicts = []
    screenshot_filenames = []

    def row_processor(row):
        row['max_position'] = max_pos_value
        sample = InputSample(**row.to_dict())
        state_dicts.append(sample)
        screenshot_filenames.append(os.path.join(base_path, 'screenshots', sample.screenshot_filename))

    _ = samples.apply(row_processor, axis=1) # https://discovery.cs.illinois.edu/guides/DataFrame-Fundamentals/run-a-function-on-rows-dataframe/

    return state_dicts, screenshot_filenames


def pix_split_samples(raw_samples, train_fraction=0.8, verbose=False)->tuple[list, list]:
    samples = [(sd, filename) for sd, filename in zip(raw_samples[0], raw_samples[1])]
    return common_train.split_samples(samples, train_fraction)


class NrPongStateAndPixSplitDataset(Dataset):
    def __init__(self, samples:list[tuple], image_size:int, n_input_vector_items:int, n_input_vector_side:int, color_channels:int=1, multi_copy_input_vector:bool=True, dcgan_like_inputs:bool=False, in_channels:int=1, max_pos_value:int = 400):
        # reference: https://docs.pytorch.org/tutorials/beginner/data_loading_tutorial.html
        super().__init__()

        self.image_size             = image_size
        self.n_input_vector_items   = n_input_vector_items
        self.n_input_vector_side    = n_input_vector_side
        self.color_channels         = color_channels
        self.dcgan_like_inputs      = dcgan_like_inputs
        self.in_channels            = in_channels

        self.state_dicts            = [sample[0] for sample in samples]
        self.screenshot_filenames   = [sample[1] for sample in samples]
        self.multi_copy_input_vector = multi_copy_input_vector
        self.max_pos_value          = max_pos_value

        print(self.state_dicts[0])
        print(self.screenshot_filenames[0])

    def __len__(self):
        return len(self.screenshot_filenames)

    def __getitem__(self, index):
        if torch.is_tensor(index):
            index = index.tolist()

        image = Image.open(self.screenshot_filenames[index])

        image = image.resize(size=(self.image_size, self.image_size), resample=Image.LANCZOS)
        if self.color_channels == 1:
            np_frame = np.array(image.getdata(band=0))
        else:
            np_frame = np.array(image.getdata())

        gt_image_for_plotting = np_frame
        gt_image = torch.from_numpy(np_frame).type(torch.float32) / 256

        state_dict = self.state_dicts[index]       
        state_dict.max_position = self.max_pos_value 

        if self.dcgan_like_inputs:
            input_vector = prepare_input_vector(state_dict=state_dict, n_input_vector_items=self.n_input_vector_items, color_channels=self.color_channels, multi_copy_input_vector = self.multi_copy_input_vector, enable_reshape=False)
        else:
            #input_vector = prepare_input_vector(state_dict=state_dict, n_input_vector_items=self.n_input_vector_items, n_input_vector_side=self.n_input_vector_side, color_channels=self.color_channels, multi_copy_input_vector= self.multi_copy_input_vector)
            input_vector = prepare_input_vector(state_dict=state_dict, n_input_vector_items =self.n_input_vector_side*self.n_input_vector_side, n_input_vector_side=self.n_input_vector_side, color_channels=self.in_channels)

        return gt_image, gt_image_for_plotting, input_vector

def merge_samples(hyperparams:Hyperparams):
    max_pos_value = common_utils.load_dict_from_file(os.path.join(hyperparams.dataset_path, "metadata.json"))["max_pos_value"]

    # is only dataset_fraction or are there multiple dataset_fractions set?
    if hyperparams.dataset_fractions is None or len(hyperparams.dataset_fractions) < 2:
        normal_samples  = get_samples(root_dir=hyperparams.dataset_path, fraction=hyperparams.dataset_fraction, max_pos_value=max_pos_value)
        edge_samples    = get_samples(root_dir=hyperparams.edge_dataset_path, fraction=hyperparams.dataset_fraction, max_pos_value=max_pos_value)
    else:
        normal_samples  = get_samples(root_dir=hyperparams.dataset_path, fraction=hyperparams.dataset_fractions[0], max_pos_value=max_pos_value)
        edge_samples    = get_samples(root_dir=hyperparams.edge_dataset_path, fraction=hyperparams.dataset_fractions[1], max_pos_value=max_pos_value)

    normal_samples[0].extend(edge_samples[0])
    normal_samples[1].extend(edge_samples[1])

    merged_samples = normal_samples

    print(f"Merged samples: {len(merged_samples[0]):_}")

    return merged_samples, normal_samples, edge_samples

def get_dataloaders(hyperparams:Hyperparams, samples)->tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    train_samples, test_samples = pix_split_samples(raw_samples=samples, train_fraction=hyperparams.train_fraction, verbose=True)
    train_dataset = NrPongStateAndPixSplitDataset(train_samples, 
                                                  image_size                = hyperparams.image_size, 
                                                  n_input_vector_items      = hyperparams.n_input_vector_items,
                                                  n_input_vector_side       = hyperparams.n_input_vector_side, 
                                                  color_channels            = hyperparams.color_channels, 
                                                  multi_copy_input_vector   = hyperparams.multi_copy_input_vector, 
                                                  dcgan_like_inputs         = hyperparams.dcgan_like_inputs, 
                                                  in_channels               = hyperparams.in_channels
                                                  )
    test_dataset = NrPongStateAndPixSplitDataset(test_samples, 
                                                 image_size                 = hyperparams.image_size, 
                                                 n_input_vector_items       = hyperparams.n_input_vector_items,
                                                 n_input_vector_side        = hyperparams.n_input_vector_side, 
                                                 color_channels             = hyperparams.color_channels, 
                                                 multi_copy_input_vector    = hyperparams.multi_copy_input_vector, 
                                                 dcgan_like_inputs          = hyperparams.dcgan_like_inputs, 
                                                 in_channels                = hyperparams.in_channels)

    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=hyperparams.batch_size, num_workers=hyperparams.num_workers, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=hyperparams.batch_size, num_workers=hyperparams.num_workers, shuffle=True)

    return train_dataloader, test_dataloader