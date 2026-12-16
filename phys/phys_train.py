import random
import time
from dataclasses import dataclass, field

import numpy as np
import pandas
import torch
from matplotlib import pyplot as plt

import common_train
import wandb
from common_train import BaseTrainingState, get_elapsed_human_readable_time, log, trim_model_name
from phys import phys_data
from phys.phys_hyperparams import Hyperparams


@dataclass
class TrainingState(BaseTrainingState):
    game_test_losses : list[float] = field(default_factory=list)


def match_dimensions(inputs, predictions):
    B, T, C = inputs.shape
    predictions = predictions.unsqueeze(dim=1) # add sequence dimension
    predictions = predictions.repeat(1, T, 1) # repeat sequence dimenion, basically copy one sequence multiple times, this will affect variance, but that should not matter, we just want to lower the overall variance
    return inputs, predictions

def std_per_sequence_item(hyperparams, inputs, predictions):
    BALL_X_IDX=2
    BALL_Y_IDX=3
    if hyperparams.sequence_loss:
        # since sequence loss mode is using whole sequence instead of just last item, we do not need to match dimensions
        concatenated = predictions
    else:
        concatenated = torch.cat(match_dimensions(inputs, predictions), dim=1)
    return (concatenated[:,:,BALL_X_IDX].std(dim=1)+concatenated[:,:,BALL_Y_IDX].std(dim=1))/2

def stability_loss_term(hyperparams, input_tensor, prediction):
    # input tensor - (560, 10, 7) (min(ds_size,batch_size), separation_length, input_vector_size)
    # prediction - (560, 7) (min(ds_size,batch_size), input_vector_size)
    return std_per_sequence_item(hyperparams, input_tensor, prediction)

def get_loss_including_stability(loss, hyperparams, input_tensor, prediction):
    # TODO: normalize the stability_loss_term
    weight = hyperparams.stability_loss_term_weight
    return (1-weight) * loss + weight * (stability_loss_term(hyperparams, input_tensor, prediction).sum()/hyperparams.batch_size)


def infer(state:TrainingState, hyperparams: Hyperparams, input_tensor, output_tensor, loss_fn):
    verbose = False

    if hyperparams.sequence_loss:
        running_sequence = input_tensor.clone()
        expected_sequence = input_tensor.clone()

        if verbose:
            print(f"Initial running sequence:\n{running_sequence}")
            print(f"Initial expected sequence:\n{expected_sequence}")

        for idx in range(hyperparams.separation_length):
            if verbose:
                print(f"idx: {idx}")
            model_input = running_sequence[:, idx:idx+hyperparams.separation_length, :].clone()
            output_sequence = state.model(model_input)
            #running_sequence = torch.roll(running_sequence, shifts=-1, dims=1)
            running_sequence[:,hyperparams.separation_length+idx] = output_sequence[:]       

            if verbose:
                print(f"model_input:\n{model_input}")
                print(f"output_sequence:\n{output_sequence}")
                print(f"running_sequence:\n{running_sequence}")
        
        prediction   = running_sequence[:, -hyperparams.separation_length:, :]
        expected    = expected_sequence[:, -hyperparams.separation_length:, :]

        if verbose:
            print(f"prediction: {prediction}")
            print(f"expected: {expected}")

        loss = loss_fn(prediction, expected)

        if verbose:
            print(f"loss={loss}")

    else:
        input_tensor_device = input_tensor.to(state.device)
        prediction          = state.model(input_tensor_device)

        loss            = loss_fn(prediction, output_tensor.to(state.device))

    return loss, prediction

def train_step(state:TrainingState, hyperparams: Hyperparams):
    train_loss = 0
    loss_fn = torch.nn.MSELoss()

    for input_tensor, output_tensor in state.train_dataloader:
        input_tensor = input_tensor.to(state.device)
        loss, prediction = infer(state, hyperparams, input_tensor, output_tensor, loss_fn)

        if hyperparams.stability_loss_term_weight > 0:
            loss = get_loss_including_stability(loss, hyperparams, input_tensor, prediction)

        state.optimizer.zero_grad()
        loss.backward()

        if hyperparams.grad_clip_norm is not None and hyperparams.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(state.model.parameters(), max_norm=hyperparams.grad_clip_norm)

        state.optimizer.step()

        train_loss          += loss.item()

        if hyperparams.dry_run:
            break

    train_loss = train_loss/len(state.train_dataloader)
    state.train_losses.append(train_loss)  

def test_step(state:TrainingState, hyperparams: Hyperparams):
    test_loss = 0
    loss_fn = torch.nn.MSELoss()
    for input_tensor, output_tensor in state.test_dataloader:
        input_tensor = input_tensor.to(state.device)
        loss, prediction = infer(state, hyperparams, input_tensor, output_tensor, loss_fn)

        if hyperparams.stability_loss_term_weight > 0:
            loss = get_loss_including_stability(loss, hyperparams, input_tensor, prediction)

        test_loss       += loss.item()

        if hyperparams.dry_run:
            break

    test_loss = test_loss/len(state.test_dataloader)
    state.test_losses.append(test_loss)
    state.test_epoch_counts.append(state.epoch)

def report_step(state:TrainingState, hyperparams: Hyperparams):
    if state.wandb_run:
        train_loss = state.train_losses[-1]
        test_loss = state.test_losses[-1]

        state.wandb_run.log({"train_loss":train_loss,"test_loss":test_loss, "lr":state.current_lr}) # step=state.epoch+1, commit=True

        if hyperparams.wandb_log_report:
            # "datetime", "elapsed", "epoch", "train_loss", "test_loss", "lr", "train_elapsed", "test_elapsed"
            state.wandb_text_table.add_data(common_train.get_human_readable_time(), {common_train.get_elapsed_human_readable_time(state.train_start)}, state.epoch, train_loss, test_loss, state.current_lr,  state.train_elapsed, state.test_elapsed)
            # state.wandb_run.log({"text_table": state.wandb_text_table})  # this breaks the steps in the wandb, plots start at non zero step
            common_train.wandb_log_table(state, state.wandb_text_table, "text_table")

    common_train.print_info(state, hyperparams)
    #print(f"{'*'*50}")

def checkpoint_step(state:TrainingState, hyperparams: Hyperparams):    
    checkpoint_filename = common_train.save_checkpoint(state, name=hyperparams.project_name + f"_ep{state.epoch+1}_{hyperparams.run_name}", folder="checkpoints", suffix=f"{common_train.get_losses_str(state)}")
    
    if hyperparams.wandb_save_checkpoints:
        wandb.log_model(checkpoint_filename, hyperparams.project_name, aliases=[f"epoch_{state.epoch + 1}"] ) # step=state.epoch+1, commit=True

    train_loss  = state.train_losses[-1]
    test_loss   = state.test_losses[-1]

    if hyperparams.wandb_log_checkpoint and state.wandb_checkpoint_table:
        state.wandb_checkpoint_table.add_data(common_train.get_human_readable_time(), {get_elapsed_human_readable_time(state.train_start)}, state.epoch, train_loss, test_loss, checkpoint_filename)
        common_train.wandb_log_table(state, state.wandb_checkpoint_table, "checkpoint_table")

    log(f"Saved checkpoint into {checkpoint_filename}")
    

def get_default_callbacks(hyperparams: Hyperparams)->common_train.TrainingCallbacks:
    return common_train.TrainingCallbacks(train_step_fn=train_step, test_step_fn=test_step, checkpoint_step_fn=checkpoint_step, report_step_fn=report_step)

def get_run_name(hyperparams:Hyperparams):
    # these part of names are set in stone because they are always non zero

    gcn_str = f"{hyperparams.grad_clip_norm:.1f}" if hyperparams.grad_clip_norm is not None else "None" 

    name = f"{trim_model_name(hyperparams.model_cls.__name__)}_lr{str(hyperparams.initial_learning_rate).replace("0.","")}_hd{hyperparams.lstm_hidden_dimensions}_nl{hyperparams.lstm_num_layers}_bs{hyperparams.batch_size}_sl{hyperparams.separation_length}_dsfr{hyperparams.dataset_first_rows_frac}_gcn{gcn_str}"

    # dynamic parts of the name which in case of being zero can be skipped
    if hyperparams.stability_loss_term_weight > 0:
        name += f"_stbw{hyperparams.stability_loss_term_weight}"

    if hyperparams.augment_after_reset_fraction > 0:
        name += f"_augfr{hyperparams.augment_after_reset_fraction:.4f}"

    if hyperparams.sequence_loss:
        name += f"_sqlss{int(hyperparams.sequence_loss)}"

    if hyperparams.dropout:
        name += f"_drp{hyperparams.dropout:.1f}"

    return name

def augment(separation_length : int, gt_samples: list, augment_sequences_count):
    """
    Augment for the after-reset case where there is not enough items in the history but network still has to predict movement.
    In that case first seplen-1 items are copies of the same vector A and prediction is item B coming right after A in the sequence. Behavior of the ball is worse in those cases, usually manifests in weird arcs.
    """
    # FIXME: very slow, close to O(N^2) complexity, optimize
    blocks = []
    for seq_idx in range(augment_sequences_count):
        counter = 0
        while True:        
            rand_idx = random.randint(0, len(gt_samples))
            item_to_repeat = gt_samples.iloc[rand_idx]
            if not item_to_repeat.got_reset_01: # template item can't be the reset item
                break
            counter += 1
            if counter > 100:
                print(f"augment() possibly stuck in a loop: {counter} repetitions")

        new_block = pandas.DataFrame(data=[item_to_repeat.copy()], columns=gt_samples.columns)
        new_block = pandas.DataFrame(np.repeat(new_block.values, separation_length-1, axis=0)) # note that this creates multi-index, one index column is original, but other index column has same indices for repeated items, but that should not matter for later data extraction as we are reading values by col name
        new_block.columns = gt_samples.columns
        new_block.at[0,"got_reset_01"] = 1
        new_block.loc[len(new_block)] = gt_samples.iloc[rand_idx+1].copy() # prediction is item right after item_to_repeat
        blocks.append(new_block)
    if len(blocks) > 0:
        return pandas.concat(blocks) # it is much faster to do just one concat at the end than to do this in the inner loop, this took augmentation times from tens of minutes to seconds :-D
    else:
        return pandas.DataFrame(data=[], columns=gt_samples.columns)

def augment_sample(separation_length, augment_after_reset_fraction, sample: list, name:str, verbose:bool):
    augment_seqeuences_count = int(len(sample) * augment_after_reset_fraction)
    print(f"Gonna augment {name} with {(augment_seqeuences_count*separation_length):_} new samples")
    # we're gonna create one new sequence per sample
    if verbose:
        print(f"{name} sample without augmentation:\n{sample}")
    new_sample = augment(separation_length, sample, augment_seqeuences_count)
    new_sample = pandas.concat([sample, new_sample], ignore_index=True)
    if verbose:
        print(f"{name} sample with augmentation:\n{new_sample}")
    return new_sample#.reset_index(drop=True)

def train(hyperparams: Hyperparams):
    # device and random init
    if hyperparams.randomize_seed:
        hyperparams.seed = int(time.time())
    
    print(f"Random seed: {hyperparams.seed}")

    device = common_train.initialize(hyperparams.seed, benchmark_enable=hyperparams.benchmark_enabled, force_cpu=hyperparams.force_cpu, wandb_fix_enabled=hyperparams.enable_wandb_fix)

    # prepare data
    sample_count    = common_train.get_csv_sample_count(hyperparams.dataset_path)
    item_count      = int(sample_count * hyperparams.dataset_first_rows_frac)
    
    all_samples     = common_train.load_samples_from_csv(hyperparams.dataset_path, verbose=False, first_n_rows=item_count)
    #max_value       = all_samples["ball_x"].max()
    max_value       = 400
    
    # FIXME: train test assignment should be random, but here we are always assigning same parts of DS to either train or test. Can't use shuffle directly, because that would shuffle even items inside the same sequence. We'd need sequence aware shuffle.

    if hyperparams.bin_shuffle_train_test and not hyperparams.randomize_seed:
        log(f"!!!WARNING: bin_shuffle_train_test is set, but randomize_seed is false, so you will always get just the first shuffle variant!!!!")

    # very weak randomisation giving us just two possible setups
    if hyperparams.bin_shuffle_train_test and random.randint(0, 100) < 50:
        log(f"Test samples are first {(1-hyperparams.train_fraction):.1f} fraction of DS and train samples are {hyperparams.train_fraction:.1f} fraction after it")
        # first is test and that gets in e.g. case of 0.8 train fraction: 1 - 0.8 = 0.2 => 20% of first two samples, other 80% samples after it are train
        test_samples, train_samples = common_train.split_samples(all_samples, 1-hyperparams.train_fraction, shuffle=False, first_name="test", second_name="train")
    else:
        # the usual setup, e.g. 80% train 20% test
        log(f"The usual train test split - train is first {hyperparams.train_fraction:.1f} fraction of DS and test samples are {(1-hyperparams.train_fraction):.1f} fraction after it")
        train_samples, test_samples = common_train.split_samples(all_samples, hyperparams.train_fraction, shuffle=False) 

    # augmentation for after reset cases when there is not enough past frames in the sequence
    # we need to augment both train_samples and test_samples separately
    if hyperparams.augment_after_reset_fraction > 0:
        train_samples   = augment_sample(hyperparams.separation_length, hyperparams.augment_after_reset_fraction, train_samples, "train", hyperparams.verbose)
        test_samples    = augment_sample(hyperparams.separation_length, hyperparams.augment_after_reset_fraction, test_samples, "test", hyperparams.verbose)
        print(f"Train length after augmentation: {len(train_samples):_}")
        print(f"Test length after augmentation: {len(test_samples):_}")


    dataset_sep_len     = hyperparams.separation_length 
    dataset_sep_len     *= 2 if hyperparams.sequence_loss else 1 

    train_dataset       = phys_data.NrPongPhysDataset_V4(train_samples,  separation_length=dataset_sep_len, max_value=max_value)
    test_dataset        = phys_data.NrPongPhysDataset_V4(test_samples,   separation_length=dataset_sep_len, max_value=max_value)

    train_dataloader    = torch.utils.data.DataLoader(train_dataset,    batch_size=hyperparams.batch_size, shuffle=True,     num_workers = hyperparams.num_workers )
    test_dataloader     = torch.utils.data.DataLoader(test_dataset,     batch_size=hyperparams.batch_size, shuffle=False,    num_workers = hyperparams.num_workers )
    plot_dataloader     = torch.utils.data.DataLoader(test_dataset,     batch_size=hyperparams.batch_size, shuffle=False,    num_workers = hyperparams.num_workers )

    x_coord_hist        = []
    y_coord_hist        = []
    bounced01_hist      = []

    MAX_PLOT_SAMPLES    = 5000

    quit = False

    for input_tensor, _ in plot_dataloader:
        for seq_idx in range(len(input_tensor)):
            sequence    = input_tensor[seq_idx]            
            x_coord     = sequence[0][2].item()
            y_coord     = sequence[0][3].item()
            bounced01   = sequence[0][4].item()
            x_coord_hist.append(x_coord)
            y_coord_hist.append(y_coord)
            bounced01_hist.append(bounced01)
            quit        = len(x_coord_hist) >= MAX_PLOT_SAMPLES
            if quit: break
        if quit: break

    plt.plot(x_coord_hist, label="x coord dataset")
    plt.plot(y_coord_hist, label="y coord dataset")
    plt.show()

    plt.plot(bounced01_hist, label="bounced?")
    plt.show()

    # save metadata
    phys_data.save_metadata(hyperparams, max_value)

    # create model
    if str(hyperparams.model_cls).find("BN") > 0: # has batch norm? set sep length
        original_model, model = common_train.create_model(
                                                        hyperparams, device, 
                                                        input_size          = hyperparams.model_input_size, 
                                                        hidden_size         = hyperparams.lstm_hidden_dimensions, 
                                                        num_layers          = hyperparams.lstm_num_layers, 
                                                        out_features        = hyperparams.model_output_size,
                                                        separation_length   = hyperparams.separation_length,
                                                        dropout             = hyperparams.dropout,
                                                    )  
    elif str(hyperparams.model_cls).find("InitialTrainable") > 0:
        original_model, model = common_train.create_model(
                                                        hyperparams, device, 
                                                        input_size          = hyperparams.model_input_size, 
                                                        hidden_size         = hyperparams.lstm_hidden_dimensions, 
                                                        num_layers          = hyperparams.lstm_num_layers, 
                                                        out_features        = hyperparams.model_output_size,
                                                        batch_size          = hyperparams.batch_size,
                                                        dropout             = hyperparams.dropout,
                                                    )
    else:    
        original_model, model = common_train.create_model(
                                                        hyperparams, device, 
                                                        input_size          = hyperparams.model_input_size, 
                                                        hidden_size         = hyperparams.lstm_hidden_dimensions, 
                                                        num_layers          = hyperparams.lstm_num_layers, 
                                                        out_features        = hyperparams.model_output_size,
                                                        dropout             = hyperparams.dropout,
                                                    )

    # training
    optimizer   = hyperparams.optimiser_cls(model.parameters(), lr=hyperparams.initial_learning_rate, weight_decay=hyperparams.weight_decay)
    if hyperparams.lr_scheduler_cls:
        lr_scheduler = hyperparams.lr_scheduler_cls(optimizer, **hyperparams.lr_scheduler_params)
    else:
        lr_scheduler = None
    state       = TrainingState(
                                        train_dataloader= train_dataloader, 
                                        test_dataloader = test_dataloader, 
                                        device          = device, 
                                        optimizer       = optimizer, 
                                        original_model  = original_model, 
                                        model           = model,
                                        lr_scheduler    = lr_scheduler)

    common_train.process_hyperparams(hyperparams, get_run_name(hyperparams))     
    common_train.initialize_wandb(hyperparams, state)
    common_train.train(hyperparams=hyperparams, state=state, callbacks=get_default_callbacks(hyperparams))

    return state
