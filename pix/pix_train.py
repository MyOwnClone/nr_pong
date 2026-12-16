import io
import datetime
from dataclasses import dataclass

import dateutil

from matplotlib import pyplot as plt
import PIL
from PIL import Image
import wandb
import torch

import common_train
from pix import pix_data
from pix_hyperparams import Hyperparams
from common_train import BaseTrainingState, get_elapsed_human_readable_time, print_info, save_model, TrainingCallbacks, log
from common_utils import SSIM_loss_fn


@dataclass
class TrainingState(BaseTrainingState):
    predicted_for_plotting: object = None
    input_vector: object = None
    gt_image_for_plotting: object = None


def plot_renders_and_graphs(state: TrainingState, hyperparams: Hyperparams)->None:
    if state.wandb_run and not hyperparams.wandb_plot_everywhere:
        plt.ioff() # disable plotting in notebook if wandb_plot_everywhere=False

    # show plots
    plt.figure(figsize=(4, 3))
    # compose title
    if hyperparams.dcgan_like_inputs:
        left    = state.input_vector[0, 0, 0, 0]
        right   = state.input_vector[0, 1, 0, 0]
        ball_x  = state.input_vector[0, 2, 0, 0]
        ball_y  = state.input_vector[0, 3, 0, 0]
    else:
        left    = state.input_vector[0, 0, 0, 0]
        right   = state.input_vector[0, 0, 0, 1]
        ball_x  = state.input_vector[0, 0, 1, 0]
        ball_y  = state.input_vector[0, 0, 1, 1]
    mean_train_loss = state.train_losses[-1]
    title = f"Epoch: {state.epoch + 1}/{hyperparams.epochs}: left={left:.2f},right={right:.2f},ball_x={ball_x:.2f},ball_y={ball_y:.2f}, mean train loss: {mean_train_loss:.5f}"
    if len(state.test_losses) > 0:
        title += f", mean test loss: {state.test_losses[-1]:.5f}"
    plt.suptitle(title)
    plt.subplot(1, 2, 1)

    # render GT image
    plt.title("GT (test set)")
    if hyperparams.color_channels == 1:
        plt.imshow(state.gt_image_for_plotting[0].reshape(hyperparams.image_size, hyperparams.image_size), cmap="grey")
    else:
        plt.imshow(state.gt_image_for_plotting[0].reshape(hyperparams.image_size, hyperparams.image_size, hyperparams.color_channels))
    plt.subplot(1, 2, 2)

    # render predicted image
    plt.title("Predicted (test set)")
    if hyperparams.color_channels == 1:
        plt.imshow(state.predicted_for_plotting[0].detach().cpu(), cmap="grey")
    else:
        plt.imshow(state.predicted_for_plotting[0].reshape(hyperparams.image_size, hyperparams.image_size, hyperparams.color_channels).detach().cpu())
    
    # send image to wandb
    if state.wandb_run:
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=200, bbox_inches='tight') # bbox_inches='tight' prevents image from being cropped (plt.show() would not crop the image, but savefig() would)
        buf.seek(0)
        image = PIL.Image.open(buf)
        state.wandb_run.log({"images": wandb.Image(image, caption=f"images-{state.epoch}")}) # step=state.epoch+1, commit=False
     
    # if more epochs, plot loss curves
    if state.epoch > 0 and (state.wandb_run is None or (state.wandb_run and hyperparams.wandb_plot_everywhere)):
        title = f"Epoch: {state.epoch + 1}/{hyperparams.epochs}"
        plt.figure(figsize=(4, 3))
        plt.suptitle(title)
        plt.plot(state.train_losses, label="train loss")
        plt.plot(state.test_epoch_counts, state.test_losses, label="test loss")
        plt.legend()

    # plt.show() if wandb_run disabled or if wandb_plot_everywhere set
    if not state.wandb_run or (state.wandb_run and hyperparams.wandb_plot_everywhere):    
        plt.show()

    plt.close() # to fix this: RuntimeWarning: More than 20 figures have been opened. Figures created through the pyplot interface (`matplotlib.pyplot.figure`) are retained until explicitly closed and may consume too much memory. (To control this warning, see the rcParam `figure.max_open_warning`). Consider using `matplotlib.pyplot.close()`.


def train_step(state: TrainingState, hyperparams: Hyperparams)->None:
    train_loss = 0
    for gt_image, _, input_vector in state.train_dataloader:
        predicted = state.model(input_vector.to(state.device))  # with batchnorm

        B, C, W, H = predicted.shape

        # loss and optimisation
        gt_image = gt_image.reshape(B, C, hyperparams.image_size, hyperparams.image_size) # FIXME: on Mac, I get the shape mismatch here, gt_image is 4096*4, on Windows and Linux seems ok
        loss = SSIM_loss_fn(predicted=predicted, ground_truth=gt_image.to(state.device))

        train_loss += loss

        state.optimizer.zero_grad()
        loss.backward()

        if hyperparams.grad_clip_norm is not None and hyperparams.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(state.model.parameters(), max_norm=hyperparams.grad_clip_norm)

        state.optimizer.step()

        if hyperparams.dry_run:
            break

    train_loss /= len(state.train_dataloader)
    state.train_losses.append(train_loss.detach().cpu())


def test_step(state: TrainingState, hyperparams: Hyperparams)->None:
    test_loss = 0
    for gt_image, gt_image_for_plotting, input_vector in state.test_dataloader:
        predicted = state.model(input_vector.to(state.device))  # with batchnorm
        predicted_for_plotting = predicted.squeeze()

        B, C, W, H = predicted.shape

        # loss and optimisation
        gt_image = gt_image.reshape(B, C, hyperparams.image_size, hyperparams.image_size)
        loss = SSIM_loss_fn(predicted=predicted, ground_truth=gt_image.to(state.device))

        test_loss += loss

        if hyperparams.dry_run:
            break

    test_loss /= len(state.test_dataloader)
    state.test_losses.append(test_loss.detach().cpu())
    state.gt_image_for_plotting = gt_image_for_plotting
    state.predicted_for_plotting = predicted_for_plotting
    state.input_vector = input_vector


def report_step(state: TrainingState, hyperparams: Hyperparams)->None:
    if state.input_vector is not None and state.gt_image_for_plotting is not None:
        elapsed = dateutil.relativedelta.relativedelta(datetime.datetime.now(), state.train_start)
        elapsed_str = f"Elapsed: {elapsed.days}d:{elapsed.hours}h:{elapsed.minutes}m{elapsed.seconds}s"
        print(elapsed_str)

        plot_renders_and_graphs(state, hyperparams)

        if state.wandb_run:
            train_loss = state.train_losses[-1]
            test_loss = state.test_losses[-1]

            state.wandb_run.log({"train_loss":train_loss,"test_loss":test_loss, "lr":state.current_lr}) # step=state.epoch+1, commit=False

            if hyperparams.wandb_log_report:
                # "datetime", "elapsed", "epoch", "train_loss", "test_loss", "lr", "train_elapsed", "test_elapsed"
                state.wandb_text_table.add_data(common_train.get_human_readable_time(), elapsed_str, state.epoch, train_loss, test_loss, state.current_lr,  state.train_elapsed, state.test_elapsed)
                # state.wandb_run.log({"text_table": state.wandb_text_table})  # this breaks the steps in the wandb, plots start at non zero step            
                common_train.wandb_log_table(state, state.wandb_text_table, "text_table")

        # print losses
        print_info(state, hyperparams)
        #print(f"{'*' * 50}")


def trim_model_name(full_name: str):
    return full_name.replace("NrPongPix", "")

def get_run_name(hyperparams:Hyperparams):
    name = f"{trim_model_name(hyperparams.model_cls.__name__)}_lr{str(hyperparams.initial_learning_rate).replace("0.","")}_bs{hyperparams.batch_size}"
    return name

def checkpoint_step(state: TrainingState, hyperparams: Hyperparams)->None:
    checkpoint_filename = common_train.save_checkpoint(state, name=hyperparams.project_name+f"_{hyperparams.run_name}", folder="checkpoints", suffix=f"epoch_{state.epoch+1}_{common_train.get_losses_str(state)}")

    if hyperparams.wandb_save_checkpoints:
        log(f"Saved checkpoint into WandB: {checkpoint_filename}")
        wandb.log_model(checkpoint_filename, hyperparams.project_name, aliases=[f"epoch_{state.epoch+1}"]) # step=state.epoch+1, commit=True

    train_loss = state.train_losses[-1]
    test_loss = state.test_losses[-1]
    if hyperparams.wandb_log_checkpoint and state.wandb_checkpoint_table:
        state.wandb_checkpoint_table.add_data(common_train.get_human_readable_time(), {get_elapsed_human_readable_time(state.train_start)}, state.epoch, train_loss, test_loss, checkpoint_filename)
        common_train.wandb_log_table(state, state.wandb_checkpoint_table, "checkpoint_table")

    log(f"Saved checkpoint into {checkpoint_filename}")

def get_default_callbacks(hyperparams: Hyperparams) -> TrainingCallbacks:
    return TrainingCallbacks(train_step_fn=train_step, test_step_fn=test_step, checkpoint_step_fn=checkpoint_step, report_step_fn=report_step, custom_step_arr=[])

def verify_output_resolution(hyperparams: Hyperparams, model: torch.nn.Module, device: torch.device):
    if hyperparams.dcgan_like_inputs:
        input_sample = pix_data.prepare_input_vector(state_dict=pix_data.InputSample(400, 1, 1, 1, 1), n_input_vector_items = hyperparams.n_input_vector_items, color_channels=hyperparams.color_channels, enable_reshape=False, multi_copy_input_vector = hyperparams.multi_copy_input_vector)
    else:
        input_sample = pix_data.prepare_input_vector(state_dict=pix_data.InputSample(400, 1, 1, 1, 1), n_input_vector_items = hyperparams.n_input_vector_side*hyperparams.n_input_vector_side, n_input_vector_side= hyperparams.n_input_vector_side, color_channels= hyperparams.in_channels)
    input_sample = input_sample.to(device)
    output = model(input_sample.unsqueeze(0))

    output_shape            = output[0].shape

    output_channel_count    = output_shape[0]
    output_width            = output_shape[1]
    output_height           = output_shape[2]

    print(f"Expected channel count: {hyperparams.color_channels}, real channel count: {output_channel_count}")
    print(f"Expected width : {hyperparams.image_size}, real width: {output_width}")
    print(f"Expected height : {hyperparams.image_size}, real height: {output_height}")

    assert(output_channel_count == hyperparams.color_channels and output_width == hyperparams.image_size and output_height == hyperparams.image_size)

