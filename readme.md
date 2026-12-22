# NrPong - arcade game (manually*) recreated as two neural networks

## Play in browser: https://myownclone.github.io/nr_pong_webviewer/

***"Manually"** -  means no coding agents or LLMs were involved in researching and making this project. One exception is occasional use of Google AI search and Duck Duck Go's AI summary. All the code is handmade, research, trial and errors were done by me personally. Note that this is also unrelated to all the recent AI game ports and clones. I made this project by first manually coding Pong game myself, then generating training data from it, then training the neural networks.

How does the emulated pong look in inference desktop app using PyTorch and Tkinter:

![inference model screenshot](docs/readme/tkinter-pytorch.png) ![inference model gif](docs/readme/desktop-inference.gif)

Same neural network pong exported as ONNX running in browser:

![web viewer](docs/readme/web-onnx.png) ![web onnx inference gif](docs/readme/onnx-inference.gif)

# !!!VSCode users!!!
**Note that VSCode does not like too many files in project directories, in which case Python, Markdown and other extensions get stuck and e.g. Python debugger won't start.**

**Therefore I recommend storing the dataset OUTSIDE of the project folder.**


## Development workflow
All research and development was done manually. Please note that major part of the development was done in my internal monorepo and I have only moved this project to its own dedicated repo when the project neared it's completion.

## Visual parity with original
- I am aware that the rendering does not look like the original game of Pong, which was Black and white. This is intentional to use colors and gradient in the background to make the look more attractive. There is also an option to train a black and white renderer (if you generate black and white training dataset first). 
- Original Pong also had different sized elements, divider line in the middle and score rendering. Divider line is ommited intentionally. Score rendering can be done by viewer application and is in fact implemented in viewer.py.


## Requirements

- Git
- Python 3.13 
    - For dataset generation: 3.13.12 recommended so you get pygame with png export
- Inference tested on Mac, Linux (Ubuntu 26.4), Windows.
- Training tested on Linux (Ubuntu 26.4) and Mac. For faster training, dedicated GPU is recommended.
- 6GB for generated datasets.
- Weights and biases account for accessing training plots. You can use `enable_wandb=False` to disable WandB integration.


## Installation

### Clone the repo

`git clone --branch release-v1 --single-branch https://github.com/MyOwnClone/nr_pong`

`cd nr_pong` switch to the repository folder

### Dependencies for dataset generation - use `create_ds_generation_venv.sh`
1. Set permissions for shell script `chmod u+x create_ds_generation_venv.sh`
2. Run the script `./create_ds_generation_venv.sh`
3. You should see "DS Gen dependency instalation succeded, test passed". Otherwise check the error messages.

### Dependencies for training and inference - use `create_train_infer_venv.sh`
1. Set permissions for shell script `chmod u+x create_train_infer_venv.sh`
2. Run the script `./create_train_infer_venv.sh`
    - If you get error message saying: `If this fails your Python may not be configured for Tk`, see https://stackoverflow.com/questions/5459444/tkinter-python-may-not-be-configured-for-tk and use recommended solution for your Linux distribution. TLDR is: use `sudo apt-get install python-tk python3-tk tk-dev` for Debian based distros and `sudo pacman -S tk` for Arch based ones.
3. You should see "Train and infer dependency instalation succeded, test passed". Otherwise check the error messages.


## How to run and replicate

### Optional - Generate both phys and pix datasets yourself

0. Preparation
    - Make sure to follow [Dependencies for dataset generation](#Dependencies-for-dataset-generation)
    - !!!Dataset folder should be placed outside this repository, otherwise VSCode may hang or fail to run commands!!!
    - Make the preparation script executable: `chmod u+x create_dataset_folders.sh`
    - Run the preparation script which creates necessary datasets folders for you, you need to pass your prefered dataset location path to it:
    - `./create_dataset_folders.sh <your-preferred-dataset-folder>`
        - Example: `./create_dataset_folders.sh ~/datasets/`
        - Script will list the folders that will get created and will wait for confirmation (make sure the target folders do not exist already to prevent overwriting your data)
        - Press "y" to confirm
        - Script will create ds folder and will print commands that you can use for dataset generation (steps 1-3).
    - If you wanna use VSCode launch items, make sure to select `.ds-gen-venv` as interpreter.
    - Activate the ds-gen venv: `source .ds-gen-venv/bin/activate`
1. Generate color images in normal mode:
    - Bash `python3 dsgen/dsgen.py --gradient --dataset_export_path=<ds-folder>`, for example: `python3 dsgen/dsgen.py --gradient --dataset_export_path=~/datasets/nr_pong/new/`
    - Or use VSCode launch item: `DS Gen -> Sample Pix - Gradient`. You need to edit respective config in `.vscode/launch.json` and add `--dataset_export_path=<dataset_folder>`
    - Wait till the app generates at least 2M samples.
2. Generate edge case images:
    - Bash `python3 dsgen/dsgen.py --gradient-edge --dataset_export_path=<ds-folder>`, for example: `python3 dsgen/dsgen.py --gradient-edge --dataset_export_path=~/datasets/nr_pong/new/`
    - Or use VSCode launch item: `DS Gen -> Sample Pix - Gradient Near Edges`. You need to edit respective config in `.vscode/launch.json` and add `--dataset_export_path=<dataset_folder>`
    - Wait till the app generates at least 500k samples.
3. Run ball physics and collision detection samples
    - Bash `python3 dsgen/dsgen.py --phys --dataset_export_path=<ds-folder>`, for example: `python3 dsgen/dsgen.py --phys --dataset_export_path=~/datasets/nr_pong/new/`
    - Or use VSCode launch item: `DS Gen -> Sample ball physics`. You need to edit respective config in `.vscode/launch.json` and add `--dataset_export_path=<dataset_folder>`
    - Generate at least 8M samples.


### Optional - Training
0. Preparation
    - Make sure to follow [Dependencies for training and inference](#Dependencies-for-training-and-inference)
    - bash: `source .train-infer-venv/bin/activate`
1. Either generate datasets yourself or download it, see links above. 
2. Use the `pix/train_pix_color_grad.ipynb` notebook, 
    - Adjust `dataset_path` and `edge_dataset_path` hyperparams paths first 
    - Make them point to the folders which contains `samples.csv`, `header.csv` and `metadata.json` and `screenshots` subfolders, 
    - `dataset_path` is for `randomized_grad` samples - generated with `--gradient argument`
    - `edge_dataset_path` is for `randomized_near_edges_grad` samples, generated with `--gradient-edge` argument  ),
    - Then run all cells, this will train renderer model.
    - This took 2d 18h on RTX5090. Reaching test_loss 0.00542, by using batch size of 8, hypeparameters set in the notebook and recommended DS size. Larger batch size lead to higher loss and did not improve training time substantially. This seems very long and sample efficiency is not great, leaving optimisation for possible future research.
    - For reference, see WandB link for the training run: https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-pix/runs/n3lf2pr0?nw=nwusertomasvymazal
3. Use the `phys/train_physics.ipynb` notebook
    - Adjust the `dataset_path` paths hyperparam first (make it point to the folder which contains `samples.csv`, `header.csv` and `metadata.json` ), 
    - Then run all cells, this will train the physics model. 
    - This took 1d 3h on RTX5090, 130 epochs, to test_loss 0.000568, by using batch size 8192, hypeparameters set in the notebook and recommended DS size. This seems very long and sample efficiency is not great, leaving optimisation for possible future research.
    - For reference, see WandB link for the training run: https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-physics/runs/x7mwzra7/overview?nw=nwusertomasvymazal

### Inference


#### Run the game - if you trained your models
0. Preparation
    - Make sure to follow [Dependencies for training and inference](#Dependencies-for-training-and-inference)
    - bash: `source .train-infer-venv/bin/activate`
1. Run `phys/checkpoint2model.ipynb` and `pix/checkpoint2model.ipynb` to convert the training checkpoints to models. Checkpoints are created during training and their filenames are logged. Note the model paths after conversion.
2. Change the `physics_model_name` and `rendering_model_name` in `viewer.py` to their trained model filenames.
3. Run `python3 viewer/viewer.py` or VSCode launch item: "Viewer"

#### Run the game - Inference in desktop UI app
0. Preparation
    - Make sure to follow [Dependencies for training and inference](#Dependencies-for-training-and-inference)
    - bash: `source .train-infer-venv/bin/activate`
1. Run `python3 viewer/viewer.py` or VSCode launch item: "Viewer"

#### Run the game - Inference in browser
0. Preparation
    - Make sure to follow [Dependencies for training and inference](#Dependencies-for-training-and-inference)
    - bash: `source .train-infer-venv/bin/activate`
1. [If you trained your models] Run `nr_pong/onnx_export.ipynb` to convert your rendering and phys model checkpoints to ONNX models. Copy the ONNX files to the webviewer subfolder.
2. Use `cd webviewer` to switch to the webviewer folder.
2. Run `python3 -m http.server` so `index.html`, onnx files and others are served in a way that browser can access them.
3. Open http://0.0.0.0:8000/index.html in your browser browser.

## What is this?
This project shows what it takes to emulate the visuals and behavior of classic arcade game in neural network substrate.
It shows this emulation process end to end, from writing the deterministic version of the game to generate training dataset, to training the AI models, to running them in inference mode in place of the "real" game.
Users can observe the "template" PyGame's code, can generate training dataset using that template game, can train the models using provided PyTorch code and then run those models to emulate the behavior of the original game using the provided inference code and desktop UI application. This project also shows how to export the neural nets to ONNX format and how they can be presented to the user in browser, allowing them to play the game.

## Game vs Neural network
The actual comparison of the Python game vs the neural network implementation are heavily unfavorable towards neural net implementation: Python code is around 40kB, neural networks implementing similar functionality have around 20MBs. That is multiple OOM larger on just a storage metrics, but the neural network implementation also needs more compute and memory.

## What is done by neural networks and what is done by deterministic code
- Performed by neural networks
    - Game board rendering
    - Ball movement, collision detection with paddles and bouces off the horizontal edges
- Performed by deterministic code
    - Paddle "AI" in follow mode (Y axis movement to match ball Y coord). This is mostly to demonstrate synergy between determinisitc code and neural network "simulation". Neural network could be also trained for this, but would be very simplistic.
    - Input handling
    - Game over detection, score counting, random positioning
    - GUI around the game board
    - Neural network inference itself of course :-)

## Why do this at all?
It took me less than an hour to code the PyGame version of the game Pong, which I have used to generate the training dataset. It took me tens of hours to research how to turn the dataset and the game into neural network and even more tens of hours to train the neural network models. This sounds like a collosal waste of time. But it wasn't, as I have gained deeper understanding of what it takes for the neural network to emulate a behavior of deterministic application.
This project therefore exists as:
1. Technical curiosity a tech demo
2. Research into turning deterministic videogames to stochastic deep learning models 
3. Research into neural rendering 
4. Research into time series modelling to simulate game physics using recurrent neural networks. 
5. Shows how to do this all end-to-end - code the game in deterministic programming language, prepare dataset from it and train AI models to emulate that game.

## Libraries used
- For dataset generation: `PyGame`
- For training: `PyTorch, matplotlib, scipy, WandB, Pandas, Pillow, playsounds3` (for epoch completeness notifications) + my custom wrapper around all of this (`common_train`), `torchmetrics` (for SSIM loss used in renderer training)
- For inference: `Tkinter`
- For browser inference: `ONNX Runtime - ORT`

## FAQ
- Q: Could the renderer resolution be better?
- A: Yes, it would just require larger neural network (more layers, more parameters), which would take longer time to train.

## Datasets

| Type | Recommended number of samples  | Notes | How to generate |
| --- | --- | --- | --- |
| Renderer (pix) - grad | 2M | Grad - color with gradient as a background, colored paddles and ball, normal positions | DS Gen->Sample Pix - Gradient or `python3 dsgen/dsgen.py --gradient --dataset_export_path=<ds-folder>` |
| Renderer (pix) - grad near edges | 500k | Grad near edges - color with gradient as a background, colored paddles and ball, samples where paddles and ball are near screen edges, which are normally undersampled | DS Gen->Sample Pix - Gradient near edges or `python3 dsgen/dsgen.py --gradient-edge --dataset_export_path=<ds-folder>`|
| Ball physics + collision detection + bounces | 8M | | DS Gen ->Sample ball physics or `python3 dsgen/dsgen.py --phys --dataset_export_path=<ds-folder>` |

### Dataset downloads
Both datasets can be generated by users (see [How to run and replicate](#How-to-run-and-replicate)) or downloaded below.
!!!Place the datasets outside this repository otherwise VSCode may hang!!!

### Pix
Providing two versions of datasets generated with different versions of this codebase. Older dataset produces slightly less noise producing renderer models when ball approaches image boundaries. This can be either due to bug later introduces to this codebase or just due to the randomness involved in dataset generation.
- older - RECOMMENDED: less edge case noise produced by resulting model - use `dataset_fractions=[1, 0.5]`
    - https://www.icloud.com/iclouddrive/0454rKa5FWCdpLcOiLGRf7fGg#nr-pong-pix-dataset-21-7-2026.tar
    - 2M normal image samples, 1M edge case image samples (but only half is used in training)
- newer - slightly more edge case noise produced by resulting model - use `dataset_fractions=[1, 1]`
    - https://www.icloud.com/iclouddrive/034G_PLdlk7UhFSfiwbgC84Ww#nr-pong-pix-dataset-21-12-2026.tar
    - 2M normal image samples, 500k edge case image samples

### Phys
- Download: https://www.icloud.com/iclouddrive/0f1gXIOaHmyoxJtG3BIj4j57Q#nr-pong-phys-dataset-21.12.2026

## Neural network architectures

| Model |  Parameter count   |  Layers   | Details |
| --- | --- | --- | --- |
| Renderer (pix), PixelShuffler_64 | 4 739 427 | 3x (Conv2D->PixelShuffler->BatchNorm2D->ReLU) Conv2D + TanH | Hidden channels: 96 |
| Physics (phys), LSTMLinBNBidir | 932 635  | LSTM->BatchNorm1D->TanH->Linear | LSTM (bidirectional, 3 layers, 128 hidden dimensions) |

### Rendering model - `pix`
- Takes ball and paddle positions as input vector and produces 2D matrix of 3 channel pixel values (RGB).
- Inspired by DCGAN, where model received noise vector and "upscaled" it through inverse convolutions to full image.
    - This upscaling from 1D input to 2D image through multiple consecutive layers is the central principle used in the rendering model
- Originally used ConvTransposed2D layer (similar to DCGAN), but while it worked in rough terms, it generated grid overlay pattern - an artifacting - over the resulting image.
- I later investigated different modes to render the scene without the grid artifacts and through research and trial and error ended up with combination of Convolutional layers and Pixel Shuffler layer.
    - Conv layer upscales the number of internal channels up, while keeping the spatial dimensions (width and height) the same.
    - Pixel shuffler layer than basically trades the internal channels for higher spatial dimensions, resulting in upscaling effect described above.
- There is an important problem of sampling all the various game states and making sure you actually reach all the possible gamestates during dataset generation/sampling. If we just sampled normal gameplay, the states where the ball or paddles were at the edges of the screen would be undersampled. This lead to the appearance of noise every time the ball would go near the bounds or out of bounds of the game board. Therefore, separate dataset generation providing `_near_edges` samples is provided. This mostly solves the noise issues when approaching OOB positions.
    - The above also shows that the current approach could be a limitation for any more complex games where there is e.g. movement of the screen, objects disappearing and reappearing or when some game states occure only occasionally or are hardly reachable. These would not get enough samples and renderer would show wrong/noise image for those states. Similar limitation applies to physics model.
- Usage of TanH is counter intuitive, it produces values of range -1 to 1, which do not map directly to usual pixel range of 0-1 (0-255 denormalized). Sigmoid would make more sense here, but when training model using that as final activation, loss did not improve over the TanH activations.


### Physics model - `phys`
- Simulates ball's movement, bounces and collision detection with paddles.
- Is similar to multivariate time series prediction problem, where based on sequence of past values (or a vector of values in this case), we predict the next value vector.
- Sequence consists of N past state vectors. Each vector describes the scene: paddle positions, ball position and direction, whether the game was reset after loss, etc.
- Physics model predicts new state vector for time N+1. This is used for rendering the scene in the current frame. This new prediction is then appended to the list of past prediction and they are together fed to the simulation neural network for next step.
- Time series problem calls for Recurrent Neural Network Implementation. While I evaluated both vanilla RNNs and Gated Recurrent Units (GRU), the most promising results were provided by LSTM layers.
- Stability of the ball movement presented an isssue. Ball would sometimes move in arcs or spirals even though linear movement was expected.. After many trials and errors, Bidir mode for the LSTM provided much needed stabilisation.

## Project structure
- `dataset` - `pix` - rendering dataset, `phys` - ball physics dataset
- `experiments` - various short experiment jupyter notebooks
- `dsgen` - subproject which is used to generate training datasets both for rendering and physics. It is essentially an implementation of Pong game in PyGame, which serves as precursor for neural network pong. Neural network pong is trained based on data sampled from this game.
- `models` - contains trained models
- `phys` - training code, jupyter notebooks and supporting code for training the physics model
- `pix` - training code, jupyter notebooks and supporting code for training the renderer model
- `viewer` - subproject that contains application that runs locally on user's computer allowing them to play/observe the game. It runs the renderer and physics neural networks in inference mode.
- `webviewer` - subproject that contains web application that can run in user's browser allowing them to play/observe the game. It runs the renderer and physics neural networks in inference mode. Both models need to be exported to ONNX to support this. The webviewer application itself is written in pure JS and uses ONNX runtime as only dependency. No NodeJS needed.
- `common_train.py` and `common_utils.py` - thin layer built on top of PyTorch, matplotlib, Pillow and Weights and biases, used for training, features:
    - time estimations for when next epoch is completed, and how much time the whole training will take (based on timing for 1st epoch)
    - WandB integration
    - smart naming of checkpoints and WandB runs based on selected hyperparameters
    - audio notifications upon epoch completion, distinct sounds for lower loss than previous (success sound) and greater loss than previous (failure sound)
    - custom reporting, checkpoint and test callbacks
    - support for training resume from older checkpoints
    - simple custom logger
- `train_utils.py` - thin wrapper around SSIM_loss_fn used in pix training
- `ds_scatter.py` - helper tool which shows scatter plot of all positions sampled in the phys dataset
- `ds_viewer.py` - helper tool which allows user to browse physics dataset samples
- `math2d.py` - collision detection that is used in the `game` subproject, which is used for generating training dataset. Also used in viewer.py when user sets deterministic simulation mode instead of neural network sim.
- `metadata.json` - instead of repeating constant column/values (e.g. maximal position value used for de/normalisation) in each row of the dataset, these can be extracted to the `metadata.json` file and later injected to the Dataset classes.
- `.mp3 files` - used as notification when training epoch completes (similar to Google Collab notifications). There are distinct sounds for loss going lower and higher.

## Known Issues
- Noisy rendering artefacts depend on particular dataset generated: When doing reproducibility training on newly generated dataset, renderer provided slightly noisier image then when using original dataset (which was generated using earlier version of this codebase). This can be either due to behavioral changes introduced later in the code, or just due to the randomness of generation process.
- Occasional noise appearing on the game screen, more often when ball approaches edges of the screen. In theory, could be solved by generating more samples of the "near edges" dataset and then training using that.
- Low sample efficiency - both rendering and physics model require in order of millions of samples to be successfully trained. Same applies to training times, which are around 20hrs on RTX 5090. For a problem of this complexity, sample efficiency should be much higher and training times much lower. Higher batch sizes speed up the training, but not significantly enough.
- Model size/parameter count - both rendering and physics models require order of magnitude more parameters that would be intuitively expected for a problem of this class.

# Future research
- Investigate use of different activation functions for renderer model, Sigmoid would be more fitting for 0-1 output range.
- Joint model: use one model for both rendering and physics
- Investigate how this approach scales to different arcade games.

# Could this scale to more complex games?
- Similar approach can be used to other similarly complex arcade games, presumably the ones with just one screen without "camera" movement. Anything more complex with objects disappearing and reappearing would probably require different neural architecture and overal setup.
- Rendering wise this approach scales to more complex scenes, I already tested it few years back. I prepared a dataset within Unity with 3D character and trained ad hoc neural renderer that was able to render this scene, including vertical axis rotation of the 3d model and model casting proper shadows.

# References

## Misc:
- World Models paper: Recurrent World Models Facilitate Policy Evolution: https://worldmodels.github.io/
    - Served as conceptual inspiration and PoC that something similar can be achieved

## Renderer model:
- original inspiration: https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
- torch.nn.ConvTranspose2d vs torch.nn.Upsample https://discuss.pytorch.org/t/torch-nn-convtranspose2d-vs-torch-nn-upsample/30574
- How to get rid of checkerboard artifacts https://stackoverflow.com/questions/59101333/how-to-get-rid-of-checkerboard-artifacts
## Physics - 2D ball movement and collision detection model
- Char RNN tutorial https://docs.pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html
- Char RNN classification tutorial: https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html
- Seq2seq translation tutorial https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html#exercises

## hyperparam sweeps
- Configuration https://docs.coreweave.com/products/wandb/sweeps/define-sweep-configuration
- Parameter distributions https://docs.coreweave.com/products/wandb/sweeps/sweep-config-keys#distribution-options-for-random-and-bayesian-search

# Misc:
- Different weight init methods https://stackoverflow.com/questions/49433936/how-do-i-initialize-weights-in-pytorch
- RNN weight init methods: https://discuss.pytorch.org/t/how-to-initialize-weights-bias-of-rnn-lstm-gru/2879

# AI usage statement
- No coding AI/LLM or AI agent was used in making this project.
- The only AI involved in development of this project were occasional "AI overview" or "AI search" search results in Google Search or Duck Duck Go.

# Data used:
- training epoch completion notification sounds are from: https://samplefocus.com/