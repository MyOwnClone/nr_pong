# imports
import sys
sys.path.append("..") 
sys.path.append("../..") # to include files from upper dirs
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import torch
import wandb

import pix_hyperparams
import pix_data
import pix_train
import pix_models
import common_train
from common_train import activation_from_str, optimizer_from_str
from common_train import enable_wandb_fix

def hsweep_pix_grad_experiment(config=None):
    with wandb.init(config=config):
        # If called by wandb.agent, as below,
        # this config will be set by Sweep Controller
        config = wandb.config

        # hyperparams
        IMAGE_SIZE                  = 64
        N_INPUT_VECTOR_SIDE         = 4

        hyperparams = pix_hyperparams.Hyperparams(
            # base params
            epochs                  = config.epochs,
            initial_learning_rate   = config.learning_rate,
            lr_scheduler_cls        = torch.optim.lr_scheduler.ReduceLROnPlateau,
            lr_scheduler_params     = {"mode":"min", "patience":0, "factor" : config.reduce_lr_factor, "cooldown":0},
            weight_init_type        = config.weight_init_type,
            dry_run                 = False,
            optimiser_cls           = optimizer_from_str(config.optimizer),
            num_workers             = 2,
            batch_size              = config.batch_size,
            report_epochs           = 1,
            test_epochs             = 1,
            checkpoint_epochs       = 5,
            use_torch_compile       = True,
            resume_path             = "",

            # dataset settings
            train_fraction          = 0.9,
            #dataset_fraction       = config.dataset_fraction,
            dataset_fractions       = [0.01, 0.005],
            dataset_path            = "../../../../data/nr_pong_v4/pix/randomized_grad",
            edge_dataset_path       = "../../../../data/nr_pong_v4/pix/randomized_near_edges_grad",

            # rendering params
            image_shape             = (IMAGE_SIZE,IMAGE_SIZE),
            image_size              = IMAGE_SIZE,
            n_input_vector_side     = N_INPUT_VECTOR_SIDE,
            n_input_vector_items    = N_INPUT_VECTOR_SIDE*N_INPUT_VECTOR_SIDE,
            color_channels          = 3,

            # model settings
            hidden_channels         = config.hidden_channels,
            model_cls               = pix_models.NrPongPixModelDCGAN_64_Modular,
            early_hc_koef           = config.early_hc_koef,
            middle_hc_koef          = config.middle_hc_koef,
            late_hc_koef            = config.late_hc_koef,
            hidden_activation_cls   = activation_from_str(config.hidden_activation_cls),
            last_activation_cls     = activation_from_str(config.last_activation_cls),
            dropout_prob            = config.dropout_prob,

            # runtime settings
            dcgan_like_inputs       = True,
            multi_copy_input_vector = True, #config.multi_copy_input_vector,

            # misc
            enable_wandb            = True,
            project_name            = "nr-pong-pix",
            wandb_plot_everywhere   = False,
            wandb_save_checkpoints  = False,            
        )

        device = common_train.initialize(42, True)

        merged_samples, _, _                            = pix_data.merge_samples(hyperparams)
        train_dataloader, test_dataloader               = pix_data.get_dataloaders(hyperparams, merged_samples)
        original_model, model                           = common_train.create_model(hyperparams, device, 
                                                                                        in_channels             = 1, 
                                                                                        hidden_channels         = config.hidden_channels, 
                                                                                        out_channels            = hyperparams.color_channels, 
                                                                                        early_hc_koef           = config.early_hc_koef,
                                                                                        middle_hc_koef          = config.middle_hc_koef,
                                                                                        late_hc_koef            = config.late_hc_koef,
                                                                                        hidden_activation_cls   = hyperparams.hidden_activation_cls,
                                                                                        dropout_prob            = config.dropout_prob, 
                                                                                        last_activation_cls     = hyperparams.last_activation_cls
                                                                                    )
        optimizer                                       = hyperparams.optimiser_cls(model.parameters(), lr=hyperparams.initial_learning_rate)        
        lr_scheduler                                    = hyperparams.lr_scheduler_cls(optimizer, **hyperparams.lr_scheduler_params)
        state                                           = pix_train.TrainingState(train_dataloader=train_dataloader, test_dataloader=test_dataloader, device=device, optimizer=optimizer, model=model, original_model=original_model, lr_scheduler=lr_scheduler)
        common_train.initialize_wandb(hyperparams, state)
        common_train.train(hyperparams=hyperparams, state=state, callbacks=pix_train.get_default_callbacks(hyperparams))

if __name__ == "__main__":
    enable_wandb_fix()
    sweep_id = sys.argv[1]
    n_experiments = int(sys.argv[2])
    project_name = sys.argv[3]
    print(f"n_experiments={n_experiments}, sweep_id={sweep_id}, project_name={project_name}")
    wandb.agent(sweep_id, hsweep_pix_grad_experiment, count=n_experiments, project=project_name)