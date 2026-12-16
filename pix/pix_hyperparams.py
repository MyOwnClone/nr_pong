from dataclasses import dataclass
from typing import Tuple

from common_train import BaseHyperparams
import torch.nn as nn

@dataclass
class Hyperparams(BaseHyperparams):
    random_seed             : int = 42
    image_size              : int = 32
    image_shape             : Tuple[int, int] = (32, 32)
    hidden_channels         : int = 8
    n_input_vector_side     : int = 4
    n_input_vector_items    : int = 4
    color_channels          : int = 1
    in_channels             : int = 1
    edge_dataset_path       : str = ""
    multi_copy_input_vector : bool = True
    early_hc_koef           : int = 4
    middle_hc_koef          : int = 8
    late_hc_koef            : int = 4
    hidden_activation_cls   : object = nn.ReLU
    last_activation_cls     : object = nn.Sigmoid
    dropout_prob            : float = 0
    dcgan_like_inputs       : bool = False