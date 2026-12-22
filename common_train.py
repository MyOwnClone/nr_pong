"""
Generic training code, reusable, decoupled from the data and model type
"""

import datetime
import gc
import os
import platform
import pprint
import random
import time
from dataclasses import dataclass, field, asdict
from datetime import timedelta
from typing import Tuple, Type, Callable, List

import dateutil
import numpy as np
import pandas
import torch
import torch.nn as nn
import wandb
from playsound3 import playsound
from scipy import interpolate
from tqdm.auto import tqdm


@dataclass
class BaseHyperparams:
    # basic hyperparams
    epochs                  : int                       = 0
    initial_learning_rate   : float                     = 1e-3
    override_lr             : float                     = None # if LR is loaded from checkpoint, but this is set, it overrides the checkpoint's LR
    schedule                : list[tuple[int, float]]   = field(default_factory=list)
    lr_scheduler_params     : dict                      = None
    reduce_lr_factor        : float                     = 0.9
    use_epoch_from_checkpoint : bool                    = True # set to false if resuming checkpoint from warmup which has more epochs done then subsequent full training
    weight_decay            : float                     = 1e-2
    grad_clip_norm          : float                     = None
    dropout                 : float                     = 0.0

    # classes
    lr_scheduler_cls        : Type                      = None
    optimiser_cls           : Type                      = None
    model_cls               : Type                      = None

    # dataloader settings
    num_workers             : int                       = 8
    batch_size              : int                       = 32

    # custom steps
    report_epochs           : int                       = 1
    test_epochs             : int                       = 1
    checkpoint_epochs       : int                       = 1
    extrapol_epochs         : int                       = 10
    extrapol_threshold      : float                     = 0.3 # linear approx extrapolations are very imprecise if the training is unstable, so at the beginning the predictions are mostly useless, but the later when the training is stable, they can predict next losses in kinda useful way. Threshold says after how large fraction of all the epochs, the predictions show up. So 0.5 means after 50% of epochs (when the loss curve should be hopefully stable, approx should be useful) the approx shows up, after each extrapol_epochs. -1 means never show

    # performance 
    use_torch_compile       : bool                      = True
    force_cpu               : bool                      = False
    benchmark_enabled       : bool                      = False

    resume_path             : str                       = field(default="")

    # dataset settings
    train_fraction          : float                     = 0.8
    dataset_fraction        : float                     = 1
    dataset_fractions       : List[float]               = None
    dataset_path            : str                       = ""

    # wandb
    # FIXME: these should be technically decoupled as they are more related to the traning harness and are not technically hyperparams
    enable_wandb            : bool                      = False
    enable_wandb_fix        : bool                      = False
    project_name            : str                       = ""
    run_name                : str                       = ""
    run_name_suffix         : str                       = None
    wandb_entity            : str                       = "tomas-vymazal-org"
    wandb_plot_everywhere   : bool                      = False  # if wandb is enabled, should plots go only to wandb or to local notebook too?
    wandb_save_checkpoints  : bool                      = True
    wandb_log_report        : bool                      = False
    wandb_log_checkpoint    : bool                      = True

    # misc
    dry_run                 : bool                      = False
    warmup_enabled          : bool                      = False
    metadata_filename       : str                       = "metadata.json"
    seed                    : int                       = 42
    randomize_seed          : bool                      = False
    verbose                 : bool                      = False
    
    # FIXME: these should be technically decoupled as they are more related to the traning harness and are not technically hyperparams
    epoch_announce_sound    : str                       = "boink.mp3"
    epoch_lower_loss_sound  : str                       = "success.mp3"
    epoch_greater_loss_sound: str                       = "fail.mp3"


    # weight init
    weight_init_type        : Callable                  = None

    # stats - not a hyperparam but we want it quickly visible in wandb overview
    stat_parameter_count    : int                       = 0

@dataclass
class BaseTrainingState:
    # basic state
    epoch                   : int                                   = 0
    epochs                  : int                                   = 0
    train_losses            : list[float]                           = field(default_factory=list)
    test_losses             : list[float]                           = field(default_factory=list)

    # timing        
    train_elapsed           : float                                 = 0
    test_elapsed            : float                                 = 0
    test_epoch_counts       : list[float]                           = field(default_factory=list)
    train_start             : float                                 = 0

    # dataloaders       
    train_dataloader        : torch.utils.data.DataLoader           = None
    test_dataloader         : torch.utils.data.DataLoader           = None

    device                  : torch.device                          = None
    optimizer               : torch.optim.Optimizer                 = None
    lr_scheduler            : torch.optim.lr_scheduler.LRScheduler  = None
    original_model          : nn.Module                             = None
    model                   : nn.Module                             = None
    current_lr              : float                                 = 0

    # wandb
    wandb_run               : object                                = None
    wandb_text_table        : object                                = None
    wandb_checkpoint_table  : object                                = None

@dataclass
class TrainingCallbacks:
    train_step_fn           : Callable                              = None
    test_step_fn            : Callable                              = None
    checkpoint_step_fn      : Callable                              = None
    report_step_fn          : Callable                              = None
    custom_step_arr         : list[Tuple[int, Callable]]            = field(default_factory=list)
    get_run_name            : Callable                              = None

def get_human_readable_time()->str:
    return datetime.datetime.now().strftime('%d.%m.%Y, %H:%M:%S')

def get_elapsed_human_readable_time(start):
    return elapsed_to_string(dateutil.relativedelta.relativedelta(datetime.datetime.now(), start)) 

def get_elapsed_human_readable_time_from_seconds(seconds):
    return elapsed_to_string(dateutil.relativedelta.relativedelta(seconds=seconds))

def elapsed_to_string(elapsed):
    result = ""
    if elapsed.days:
        result += f"{elapsed.days:.0f}d:"
    if elapsed.hours:
        result += f"{elapsed.hours:.0f}h:"
    if elapsed.minutes:
        result += f"{elapsed.minutes:.0f}m:"

    return result + f"{elapsed.seconds:.0f}s"


def print_info(state : BaseTrainingState, hyperparams:BaseHyperparams)->None:
    has_test_loss = len(state.test_losses) > 0
    if state.lr_scheduler:
        current_lr = state.lr_scheduler.get_last_lr()[0]
    else:
        current_lr = hyperparams.initial_learning_rate

    last_epoch_elapsed = state.test_elapsed + state.train_elapsed
    next_epoch_predicted = datetime.datetime.now() + timedelta(seconds=last_epoch_elapsed)
    next_str = next_epoch_predicted.strftime('%H:%M:%S')

    if state.epoch == 0:
        ten_epochs_estimate = last_epoch_elapsed * 10
        ten_epochs_eta = (datetime.datetime.now() + timedelta(seconds=ten_epochs_estimate)).strftime('%H:%M:%S')
        hundred_epochs_estimate = last_epoch_elapsed * 100
        hundred_epochs_eta = (datetime.datetime.now() + timedelta(seconds=hundred_epochs_estimate)).strftime('%H:%M:%S')
        all_epochs = last_epoch_elapsed*hyperparams.epochs
        all_epochs_eta = (datetime.datetime.now() + timedelta(seconds=all_epochs)).strftime('%H:%M:%S')
        log(f"time estimates:\n-10 epochs will take:\t\t{get_elapsed_human_readable_time_from_seconds(ten_epochs_estimate)},\t\tETA:\t{ten_epochs_eta}\n-100 epochs will take:\t\t{get_elapsed_human_readable_time_from_seconds(hundred_epochs_estimate)},\t\tETA:\t{hundred_epochs_eta}\n-all {hyperparams.epochs} epochs will take:\t{get_elapsed_human_readable_time_from_seconds(all_epochs)},\t\tETA:\t{all_epochs_eta}")

    message =   f"|| Ep: {state.epoch + 1}/{state.epochs} || Rt: {get_elapsed_human_readable_time(state.train_start)} || Next: {next_str} || LR: {current_lr:e} "
    message +=  f"|| Time: train: {get_elapsed_human_readable_time_from_seconds(state.train_elapsed)} "
    if has_test_loss: message += f"test: (on {hyperparams.test_epochs} eps.) {get_elapsed_human_readable_time_from_seconds(state.test_elapsed)} "
    message +=  f"|| Loss: train"
    if has_test_loss: message += f", test"
    message +=  f": {state.train_losses[-1]:.7f}"
    if has_test_loss: message += f", {state.test_losses[-1]:.7f}"

    log(message)

def log(message):
    string_to_log = f"{get_human_readable_time()}: {message}"
    with open("train.log", "a") as f:
        f.write(string_to_log + "\n")

    print(string_to_log)

def print_loss_extrapolation(hyperparams:BaseHyperparams, state: BaseTrainingState, halfstep = 10):
    degree = 3

    extrapols = []
    remaning_epochs = hyperparams.epochs - state.epoch

    for metric in [state.train_losses, state.test_losses]:
        in_1_future         = linear_fit_extrapolate(metric, degree=degree, steps_to_future=1)[-1] if remaning_epochs > 0 else -1
        in_halfstep_future  = linear_fit_extrapolate(metric, degree=degree, steps_to_future=10)[-1] if remaning_epochs >= halfstep else -1
        in_end              = linear_fit_extrapolate(metric, degree=degree, steps_to_future=hyperparams.epochs - state.epoch)[-1]
        #print(f"in end {in_end}")
        extrapols.append((in_1_future, in_halfstep_future, in_end))

    result_str = f"Approx. extrapolated losses (linear fit) - "
    result_str += "Train: "
    result_str += f"in 1 epoch (ep {state.epoch+1+1}) {extrapols[0][0]:.6f}, " if extrapols[0][0] >= 0 else ""
    result_str += f"in {halfstep} epochs (ep {state.epoch+10}) {extrapols[0][1]:.6f}, " if extrapols[0][1] >= 0 else ""
    result_str += f"in the end (ep {hyperparams.epochs}) {extrapols[0][2]:.6f}, " if extrapols[0][2] >= 0 else ""

    result_str += "Test: "
    result_str += f"in 1 epoch (ep {state.epoch+1+1}) {extrapols[1][0]:.6f}, " if extrapols[1][0] >= 0 else ""
    result_str += f"in {halfstep} epochs (ep {state.epoch+10}) {extrapols[1][1]:.6f}, " if extrapols[1][1] >= 0 else ""
    result_str += f"in the end (ep {hyperparams.epochs}) {extrapols[1][2]:.6f} " if extrapols[1][2] >= 0 else ""

    log(result_str)
    

def train(hyperparams:BaseHyperparams, state: BaseTrainingState, callbacks: TrainingCallbacks):
    if callbacks.train_step_fn is None or callbacks.test_step_fn is None:
        raise ValueError("train_step_fn and test_step_fn cannot be None!")

    if len(hyperparams.resume_path) > 0:
        print(f"Resuming from checkpoint: {hyperparams.resume_path}")
        load_checkpoint(hyperparams, state, hyperparams.resume_path)

    state.train_start = datetime.datetime.now()
    state.epochs = hyperparams.epochs

    starting_lr = hyperparams.initial_learning_rate if hyperparams.override_lr is None else hyperparams.override_lr
    if state.lr_scheduler:
        starting_lr = state.lr_scheduler.get_last_lr()[0]

    log(f"Started training, initial lr: {starting_lr}, hyperparams: {pprint.pformat(asdict(hyperparams), sort_dicts=True, underscore_numbers=True)}")

    training_range = range(state.epoch, hyperparams.epochs)
    for current_epoch in tqdm(training_range):
        state.model.train()
        state.epoch             = current_epoch

        # save current LR
        if state.lr_scheduler:
            state.current_lr    = state.lr_scheduler.get_last_lr()[0]
        else:
            state.current_lr    = hyperparams.initial_learning_rate

        # training
        train_epoch_start       = time.time()
        callbacks.train_step_fn(state, hyperparams)
        state.train_elapsed     = time.time() - train_epoch_start

        # testing
        test_epoch_start        = time.time()

        if state.epoch == 0 or state.epoch % hyperparams.test_epochs == 0 or state.epoch == hyperparams.epochs - 1:
            state.model.eval()
            with torch.no_grad():
                callbacks.test_step_fn(state, hyperparams)

        state.test_epoch_counts.append(state.epoch)
        state.test_elapsed = time.time() - test_epoch_start

        if callbacks.custom_step_arr:
            for custom_step_epochs, custom_step_fn in callbacks.custom_step_arr:
                if custom_step_fn and custom_step_epochs > 0 and (state.epoch % custom_step_epochs == 0 or state.epoch == hyperparams.epochs - 1):
                    custom_step_fn(state, hyperparams)

        # save checkpoint
        if callbacks.checkpoint_step_fn and hyperparams.checkpoint_epochs > 0 and (state.epoch % hyperparams.checkpoint_epochs == 0 or state.epoch == hyperparams.epochs - 1):
            callbacks.checkpoint_step_fn(state, hyperparams)

        if hyperparams.extrapol_threshold >= 0 and hyperparams.extrapol_epochs > 0 and (state.epoch % hyperparams.extrapol_epochs == 0) and (state.epoch) > 1: # in 1st epoch, we do not have much to extrapolate from
            fraction_done = state.epoch / hyperparams.epochs
            if fraction_done >= hyperparams.extrapol_threshold:
                print_loss_extrapolation(hyperparams, state)
            
        # reporting and plotting
        if callbacks.report_step_fn and (state.epoch == 0 or state.epoch % hyperparams.report_epochs == 0 or state.epoch == hyperparams.epochs - 1):
            callbacks.report_step_fn(state, hyperparams)


        # change LR through LR scheduler
        if state.lr_scheduler:
            if isinstance(state.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # are test losses available? they may not be if hyperparams.test_epochs > hyperparams.train_epochs
                if len(state.test_losses) > 0:
                    state.lr_scheduler.step(state.test_losses[-1])
                # if test_losses are not available, use train_losses
                if len(state.train_losses) > 0:
                    state.lr_scheduler.step(state.train_losses[-1])
            else:
                state.lr_scheduler.step()


        if hyperparams.dry_run:
            break

        if hyperparams.epoch_lower_loss_sound and hyperparams.epoch_greater_loss_sound and len(state.test_losses) >= 2:
            is_lower_loss = state.test_losses[-1] < state.test_losses[-2] # is latest loss lower than previous

            if is_lower_loss:
                playsound(hyperparams.epoch_lower_loss_sound, block=False)
            else:
                playsound(hyperparams.epoch_greater_loss_sound, block=False)
        elif hyperparams.epoch_announce_sound and len(hyperparams.epoch_announce_sound) > 0:
            playsound(hyperparams.epoch_announce_sound, block=False) # https://github.com/szmikler/playsound3
    
    if state.wandb_run: state.wandb_run.log({"train_log":state.wandb_text_table})

def get_sample_csv_filename(dataset_path):
    return os.path.join(dataset_path, "samples.csv")

def get_header_csv_filename(dataset_path):
    return os.path.join(dataset_path, "header.csv")


def load_samples_from_csv(dataset_path:str, first_n_rows:int=None, verbose:bool=False)->object:
    csv_samples         = pandas.read_csv(get_sample_csv_filename(dataset_path), header=None, nrows=first_n_rows) # header=None indicates that first row is data, not a header
    csv_header          = pandas.read_csv(get_header_csv_filename(dataset_path)) 
    csv_samples.columns = [name for name in csv_header]
    """if verbose:
        print(csv_samples.describe())"""
    return csv_samples

def get_csv_sample_count(dataset_path:str)->int:
    csv_samples         = pandas.read_csv(get_sample_csv_filename(dataset_path), header=None)
    return len(csv_samples)


def split_samples(samples:list, train_fraction : float = 0.8, shuffle:bool = True, first_name:str="train", second_name:str = "test")->tuple[list, list]:
    if shuffle:
        random.shuffle(samples)

    train_sample_count, _   = int(len(samples)*train_fraction), int(len(samples)*(1-train_fraction))

    train_samples           = samples[:train_sample_count]

    if not isinstance(train_samples, list):
        train_samples.reset_index(inplace=True)

    test_samples            = samples[train_sample_count:]

    if not isinstance(test_samples, list):
        test_samples.reset_index(inplace=True)

    print(f"List dataset split: {first_name}: {len(train_samples):_}, {second_name}: {len(test_samples):_}")

    return train_samples, test_samples

def load_model(path:str, device : torch.device, cls: object, state_dict=None, **kwargs)->nn.Module:
    loaded_model = cls(**kwargs).to(device)
    if state_dict:
        loaded_model.load_state_dict(state_dict)
    else:
        loaded_model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    loaded_model.eval()
    return loaded_model

def load_model_from_checkpoint(path:str, device:torch.device, cls:object, **kwargs)->nn.Module:
    loaded_model    = cls(**kwargs).to(device)
    checkpoint      = torch.load(path, weights_only=False, map_location=device)
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.eval()
    return loaded_model

def save_model(model:nn.Module, name="", details:str="", folder:str="models", suffix:str ="")->str:
    path = prepare_model_path(details, folder, name, suffix)
    torch.save(model.state_dict(), path)
    print(f"Saved model/checkpoint into the {path}")
    return path

def load_checkpoint(hyperparams:BaseHyperparams, state:BaseTrainingState, path:str)->None:
    checkpoint = torch.load(path, weights_only=False)
    state.original_model.load_state_dict(checkpoint["model_state_dict"])
    state.original_model.eval()

    if hyperparams.use_epoch_from_checkpoint:
        state.epoch = checkpoint["epoch"]+1
        print(f"Using epoch from checkpoint: {state.epoch}")
    else:
        print(f"Ignoring epoch from checkpoint")

    # FIXED: if i want to override LR from checkpoint, i need to skip loading BOTH lr_scheduler AND optimiser state
    if state.optimizer:
        if hyperparams.override_lr is None:
            state.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print(f"Resuming optimizer state, as override_lr is None")
        else:
            print(f"Optimizer state not resumed, override_lr is not None")

    else:
        raise RuntimeError("state.optimiser is None, optimiser needs to be created prior to loading checkpoint!!!")

    if state.optimizer and state.lr_scheduler:
        if hyperparams.override_lr:
            print("Override LR is set, ignoring LR in checkpoint")
        else:
            state.lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("Override LR is not set, using LR from checkpoint")

    if state.lr_scheduler:
        if hyperparams.override_lr:
            current_lr  = hyperparams.override_lr
        else:
            current_lr  = state.lr_scheduler.get_last_lr()[0]
    else:
        current_lr      = hyperparams.initial_learning_rate if hyperparams.override_lr is None else hyperparams.override_lr

    print(f"Loaded checkpoint, lr={current_lr}, epoch: {state.epoch}")


def save_checkpoint(state:BaseTrainingState, name:str="", details:str="", folder:str="models", suffix:str ="")->str:
    path = prepare_model_path(details, folder, name, suffix)

    checkpoint = {
        'epoch'                 : state.epoch,
        'model_state_dict'      : state.original_model.state_dict() if state.original_model else state.model,
        'optimizer_state_dict'  : state.optimizer.state_dict()      if state.optimizer      else None,
        'scheduler_state_dict'  : state.lr_scheduler.state_dict()   if state.lr_scheduler   else None,
    }

    torch.save(checkpoint, path)

    return path


def prepare_model_path(details: str, folder: str, name: str, suffix: str) -> str:
    now                 = time.strftime('%d.%m_%Y_%H_%M')
    save_folder_name    = folder

    if not os.path.exists(save_folder_name):
        os.makedirs(save_folder_name)

    path = f"{save_folder_name}/{name}_{now}_"
    if details and len(details) > 0:
        path += f"{details}_"
    path += f"{suffix}"
    
    return path+".pth"

def count_parameters(model:torch.nn.Module)->int:
    return sum (p.numel() for p in model.parameters() if p.requires_grad)

def trim_model_name(full_name: str):
    return full_name.replace("NrPongPhys", "")

def get_run_name(hyperparams:BaseHyperparams):
    name = f"{trim_model_name(hyperparams.model_cls.__name__)}_lr{str(hyperparams.initial_learning_rate).replace("0.","")}_bs{hyperparams.batch_size}_"

    if hyperparams.run_name_suffix and len(hyperparams.run_name_suffix) > 0:
        name += hyperparams.run_name_suffix

    return name

def process_hyperparams(hyperparams:BaseHyperparams, run_name):
    hyperparams.run_name = run_name
    if hyperparams.run_name_suffix and len(hyperparams.run_name_suffix) > 0:
        hyperparams.run_name += hyperparams.run_name_suffix

def initialize_wandb(hyperparams:BaseHyperparams, state: BaseTrainingState):
    if hyperparams.enable_wandb:
        state.wandb_run         = wandb.init(entity=hyperparams.wandb_entity, project=hyperparams.project_name, job_type="train", config=hyperparams, reinit="finish_previous", name=hyperparams.run_name)
        state.wandb_text_table  = wandb.Table(columns=["datetime", "elapsed", "epoch", "train_loss", "test_loss", "lr", "train_elapsed", "test_elapsed"])
        state.wandb_checkpoint_table = wandb.Table(columns=["datetime", "elapsed", "epoch", "train_loss", "test_loss", "checkpoint_name"])


def wandb_log_table(state: BaseTrainingState, table, table_name):
    new_table = wandb.Table(
        columns=table.columns, data=table.data
    )

    state.wandb_run.log({table_name: new_table}, commit=False)
        

# CAN SLOW DOWN TRAINING should fix wandb hanging the training on Linux when num_workers > 0, enable only if you encounter the hang problem, leave disabled otherwise
def enable_wandb_fix()->None:
    print("Enabling wandb hanging fix")
    # according to this issue, wandb can hang when PyTorch DataLoader with num_workers > 0: "[Bug]: wandb >= 0.25.1 deadlocks PyTorch DataLoader workers, causing indefinite training hangs (public API ServiceApi weakref.finalize deadlocks in forked child processes)" https://github.com/wandb/wandb/issues/12079
    # to fix that we should use forkserver
    # sadly this seems to be much slower than defaults    
    import multiprocessing
    try:
        method = 'forkserver'
        if platform.system() == 'Windows':
            method = 'spawn'

        multiprocessing.set_start_method(method)  # https://stackoverflow.com/questions/46021456/configure-multiprocessing-in-python-to-use-forkserver
    except RuntimeError as e:
        print(f"multiprocessing.set_start_method() is already set, skipping")

def initialize(random_seed:int = 42, benchmark_enable : bool=False, wandb_fix_enabled: bool = False, force_cpu: bool = False)->torch.device:
    if wandb_fix_enabled:
        enable_wandb_fix()

    if force_cpu:
        device = "cpu"
    else:
        device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
    print(f"Device: {device}")

    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.mps.manual_seed(random_seed)
    np.random.seed(random_seed)

    torch.backends.cudnn.benchmark = benchmark_enable
    return device

def create_model(hyperparams:BaseHyperparams, device:torch.device, **kwargs)->tuple[nn.Module, nn.Module]:
    original_model = hyperparams.model_cls(**kwargs).to(device)

    if hyperparams.weight_init_type != None:
        apply_weight_init(original_model, weight_init_from_str(hyperparams.weight_init_type))

    parameter_count = count_parameters(original_model)
    log(f"Model parameter count: {parameter_count:_}")

    hyperparams.stat_parameter_count = parameter_count

    if hyperparams.use_torch_compile:
        log(f"Using Torch compiled model")
        compiled_model = torch.compile(original_model).to(device)
    else:
        log(f"Torch compile disabled, compiled_model=original_model")
        compiled_model = original_model

    log(f"Created model: {original_model}")

    return original_model, compiled_model


def activation_from_str(s:str)->torch.nn.Module:
    """used to convert WandB hyperparam sweep params to actual classses"""
    match s:
        case "relu":
            return nn.ReLU
        case "leakyrelu":
            return nn.LeakyReLU
        case "tanh":
            return nn.Tanh
        case "gelu":
            return nn.GELU
        case "selu":
            return nn.SELU
        case "sigmoid":
            return nn.Sigmoid
        case _:
            raise RuntimeError(f"Unknown activation string: {s}")
        

def weight_init_uniform_custom_rule(m)->None:
    """
    origin: https://stackoverflow.com/questions/49433936/how-do-i-initialize-weights-in-pytorch 
    The general rule for setting the weights in a neural network is to set them to be close to zero without being too small.
    Good practice is to start your weights in the range of [-y, y] where y=1/sqrt(n) (n is the number of inputs to a given neuron).
    
    """
    classname = m.__class__.__name__

    with torch.no_grad():
        if classname.find('Linear') != -1:     
            print(f"Applying uniform_rule weight init to {m}.")
            n = m.in_features
            y = 1/np.sqrt(n)
            m.weight.data.uniform_(-y, y)             

            if m.bias is not None:
                m.bias.data.fill_(0)
        elif classname.find("ConvTranspose") != -1:
            print(f"Applying uniform_rule weight init to {m}.")
            n = m.in_channels
            y = 1/np.sqrt(n)
            m.weight.data.uniform_(-y, y)   

            if m.bias is not None:
                m.bias.data.fill_(0)

        elif classname.find("BatchNorm") != -1:
            print(f"Applying uniform_rule weight init to {m}.")
            n = m.num_features
            y = 1/np.sqrt(n)
            m.weight.data.uniform_(-y, y)   

            if m.bias is not None:
                m.bias.data.fill_(0)

        elif classname == "LSTM":
            print(f"Applying uniform_rule weight init to {m}.")
            for name, param in m.named_parameters():
                if "weight" in name or "bias" in name:
                    n = m.input_size
                    y = 1/np.sqrt(n)
                    param.data.uniform_(-y, y)
                    print(f"\tApplying uniform_rule weight init to {name} with {n} input features")
        elif classname == "AttentionLayer":
            print(f"Applying uniform_rule weight init to {m}.")
            for name, param in m.named_parameters():
                if "weight" in name or "bias" in name:
                    n = m.hidden_size
                    y = 1/np.sqrt(n)
                    param.data.uniform_(-y, y)
                    print(f"\tApplying uniform_rule weight init to {name} with {n} input features")



# from: https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html#weight-initialization
def dcgan_weight_init(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


def apply_weight_init(m, init_func):
    if init_func is None:
        return

    def initialize_weights(module):
        is_compatible_layer     = False
        if isinstance(module, nn.Linear):
            is_compatible_layer = True
        elif isinstance(module, nn.ConvTranspose2d):
            is_compatible_layer = True
        elif isinstance(module, nn.BatchNorm2d) and init_func != torch.nn.init.xavier_uniform_: # xavier uniform cannot initialize batchnorm2d
            is_compatible_layer = True
        elif isinstance(module, nn.LSTM):
            if init_func == torch.nn.init.xavier_uniform_:
                print(f"Applying weight init: {init_func.__name__} to {module}")
                for name, param in m.named_parameters():
                    if "weight" in name and param.ndim >= 2:
                        print(f"Applying weight init: {init_func.__name__} to {name}")
                        nn.init.xavier_uniform_(param)
                    if "bias" in name:
                        print(f"Applying weight init: uniform_ to {name}")
                        nn.init.uniform_(param)

        if is_compatible_layer:
            print(f"Applying weight init: {init_func.__name__} to {module}")
            init_func(module.weight)

            if module.bias is not None:
                module.bias.data.fill_(0)

    if init_func == dcgan_weight_init or init_func == weight_init_uniform_custom_rule:
        m.apply(init_func)    
    else:
        m.apply(initialize_weights)

        
def weight_init_from_str(s:str) -> Callable:
    """used to convert WandB hyperparam sweep params to actual classses"""
    match s:
        case "uniform":
            return torch.nn.init.uniform_
        case "uniform_rule":
            return weight_init_uniform_custom_rule
        case "xavier_uniform":
            return torch.nn.init.xavier_uniform_
        case "normal":
            return torch.nn.init.normal_
        case "dcgan_weight_init":
            return dcgan_weight_init
        case "None":
            return None
        # Kaiming is disabled for now at it requires to set nonlinearity, which depends on which activation the layer has
        # recommended to use only with 'relu' or 'leaky_relu' (default). https://docs.pytorch.org/docs/2.13/nn.init.html#torch.nn.init.kaiming_uniform_
        #case "kaiming":
        #    return torch.nn.init.kaiming_uniform_
        case _:
            raise RuntimeError(f"Unknown weight init string: {s}")
        
def optimizer_from_str(s:str) -> torch.optim.Optimizer:
    match s:
        case "adam":
            return torch.optim.Adam
        case "adamw":
            return torch.optim.AdamW
        case "sgd":
            return torch.optim.SGD
        case _:
            raise RuntimeError(f"Unknown optimizer string: {s}")

def get_losses_str(state:BaseTrainingState):
    return f"loss_tr_{state.train_losses[-1]:e}_tst_{state.test_losses[-1]:e}"

def release_memory(state:BaseTrainingState):
    del state.model, state.original_model, state.optimizer  # remove references to GPU tensors/models
    gc.collect()
    torch.cuda.empty_cache()

# origin: https://stackoverflow.com/questions/19406049/extrapolating-data-with-numpy-python
def linear_fit_extrapolate(losses, degree, steps_to_future):
    """losses_np = np.array(losses)
    x = np.arange(1, len(losses_np)+1, dtype=np.float64)
    fit = np.polyfit(x=x, y=losses_np, deg=degree)
    line = np.poly1d(fit)
    new_points = [n for n in range(len(losses_np)+1, len(losses_np)+1+steps_to_future)]
    return line(new_points)"""
    x = [x for x in range(1, len(losses)+1)]
    f = interpolate.interp1d(x=x, y=losses, fill_value = "extrapolate")
    result = f(len(losses)+steps_to_future) 
    result = max(0, result) # loss cannot be lower than zero
    return [result]