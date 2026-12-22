import json
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict

def save_dict_to_file(dict: Dict, filename:str)->None:
    try:
        filename = os.path.expanduser(filename) # ~ for home folder is not resolved properly, fixing it here
        with open(filename, "w") as f:
            f.writelines(json.dumps(dict))
    except OSError as e:
        print(f"Failed to write {filename}")
        sys.exit(1)   

def load_dict_from_file(filename:str)->Dict:
    try:
        filename = os.path.expanduser(filename) # ~ for home folder is not resolved properly, fixing it here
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