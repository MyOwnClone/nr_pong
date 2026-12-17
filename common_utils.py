import json
import os
import json
import sys
from dataclasses import dataclass, asdict
from typing import Dict

import torch
from torchmetrics.functional import structural_similarity_index_measure


def SSIM_loss_fn(ground_truth, predicted)->torch.Tensor:
    return torch.sub(1, structural_similarity_index_measure(preds=predicted, target=ground_truth))

def save_dict_to_file(dict: Dict, filename:str)->None:
    try:
        with open(filename, "w") as f:
            f.writelines(json.dumps(dict))
    except OSError as e:
        print(f"Failed to write {filename}")
        sys.exit(1)   

def load_dict_from_file(filename:str)->Dict:
    try:
        with open(filename, "r") as f:
            lines = f.readlines()
    except OSError as e:
        print(f"Failed to load {filename}")
        sys.exit(1)

    lines = "\n".join(lines)

    return json.loads(lines)

@dataclass
class Metadata:
    max_pos_value             : int       = 0


def save_metadata(filename, metadata):
    save_dict_to_file(asdict(metadata), filename)