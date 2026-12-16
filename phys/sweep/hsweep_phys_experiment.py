# imports
import sys
sys.path.append("..") 
sys.path.append("../..") # to include files from upper dirs
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import torch
import wandb

import phys_hyperparams
import phys_data
import phys_train
import phys_models
from common_train import enable_wandb_fix


def hsweep_phys_experiment(config=None):
    torch.set_float32_matmul_precision('high')
    with wandb.init(config=config):
        # If called by wandb.agent, as below,
        # this config will be set by Sweep Controller
        config = wandb.config
        debug_mode = False

        # lr 0.01, no LR schedule
        # hyperparams
        hyperparams = phys_hyperparams.Hyperparams(
            # learning rate
            initial_learning_rate       = config.learning_rate, #0.005, #0.01, #0.005, #0.001,
            lr_scheduler_cls            = torch.optim.lr_scheduler.ReduceLROnPlateau,
            lr_scheduler_params         = {
                                            "mode":"min", 
                                            "patience":1, 
                                            "factor":0.9, # 0.9
                                            "cooldown":1
                                            },
            weight_decay                = 1e-2, # default 1e-2 
            grad_clip_norm              = 1.0,
            augment_after_reset_fraction= 0, #for production: 0.01, # for aug testing: 0.1, #0.01, #0.001, # 0.1,
            stability_loss_term_weight  = 0.0, #0.0001, # 0.0001
            randomize_seed              = False,
            sequence_loss               = True,

            # base params
            epochs                      = config.epochs,
            dry_run                     = False,
            optimiser_cls               = torch.optim.AdamW, #torch.optim.Adam
            num_workers                 = 2, #2, # if when setting to 0, the exception still happens, so it's just lowering the probability - setting to zeros because I get occasional exceptions during sweeps in dataloaders otherwise #0 if debug_mode else 2, 
            batch_size                  = config.batch_size, #8192, #32768, #8192, #1024, #128, #128, #768, #1024, #512, #128, 
            
            # do each n_epochs
            report_epochs               = 1, # how often to compute test loss, do rendering, print stats and save checkpoints
            test_epochs                 = 1,
            checkpoint_epochs           = 0,

            # performance
            use_torch_compile           = False if debug_mode else True,
            force_cpu                   = True if debug_mode else False,

            # resume
            resume_path                 = "",

            # dataset related
            train_fraction              = 0.8,
            dataset_fraction            = 1, #1,#0.01, #1, #0.01, #1, #0.01
            dataset_first_rows_frac     = config.dataset_first_rows_frac, #0.01, #1, #0.2, # for production: 1, for aug testing: 0.000005, #0.47, #, 0.5, #1.0, # 0.5, #0.1, #0.5, #0.1, # 0.05, #0.1, #0.05, # 0.05

            # model & sequence params
            model_cls                   = phys_models.NrPongPhysLSTMLinBNBidirAttnMoreTanh,
            model_input_size            = 7,
            model_output_size           = 7,
            separation_length           = 10, #9, #6, #3,
            lstm_hidden_dimensions      = 128, #128, #128, #32, #64, #32, #64, # 32, #64, #32, #32, #16, #32, #64, # 100,
            lstm_num_layers             = 3, # 1,

            # phys params
            dataset_path                = "../../../../data/nr_pong_v4/phys/v19/", #"../../../data/nr_pong_v4/phys/linear_and_bounce/small/",
            data_cls                    = phys_data.DatasetSample_V4,

            # wandb settings
            project_name                = "nr-pong-physics-v19-sweep",
            enable_wandb                = True,
            wandb_save_checkpoints      = False,
            enable_wandb_fix            = enable_wandb_fix,

            # misc settings
            verbose                     = False,
            weight_init_type            = None, # "xavier_uniform" or "uniform_rule" are supported
        )

        phys_train.train(hyperparams)

if __name__ == "__main__":
    enable_wandb_fix()
    sweep_id = sys.argv[1]
    n_experiments = int(sys.argv[2])
    project_name = sys.argv[3]
    print(f"n_experiments={n_experiments}, sweep_id={sweep_id}, project_name={project_name}")
    wandb.agent(sweep_id, hsweep_phys_experiment, count=n_experiments, project=project_name)