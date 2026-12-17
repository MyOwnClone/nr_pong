from dataclasses import dataclass

from common_train import BaseHyperparams


@dataclass
class Hyperparams(BaseHyperparams):
    # dataset setting
    data_cls                    : object        = None
    dataset_first_rows_frac     : float         = 1

    # model settings
    model_input_size            : int           = 4
    model_output_size           : int           = 1
    separation_length           : int           = 3
    lstm_hidden_dimensions      : int           = 128
    lstm_num_layers             : int           = 3

    # misc settings
    stability_loss_term_weight  : float         = 0.0
    augment_after_reset_fraction: float         = 0.1
    sequence_loss               : bool          = False