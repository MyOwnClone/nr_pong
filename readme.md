## Development workflow
All research and development was done manually.

## Neural network architectures

### Rendering model - `pix`
- Takes ball and paddle positions as input vector and produces 2D matrix of 3 channel pixel values (RGB).
- Inspired by DCGAN, where model received noise vector and "upscaled" it through inverse convolutions to full image.
    - This upscaling from 1D input to 2D image through multiple consecutive layers is the central principle used in the rendering model
- Originally used ConvTransposed2D layer (similar to DCGAN), but while it worked in rough terms, it generated grid overlay pattern - an artifacting - over the resulting image.
- I later investigated different modes to render the scene without the grid artifacts and through research and trial and error ended up with combination of Convolutional layers and Pixel Shuffler layer.
    - Conv layer upscales the number of internal channels up, while keeping the spatial dimensions (width and height) the same.
    - Pixel shuffler layer than basically trades the internal channels for higher spatial dimensions, resulting in upscaling effect described above.
- There is an important problem of sampling all the various game states. If we just sampled normal gameplay, the states where the ball or paddles were at the edges of the screen would be undersampled. This lead to the appearance of noise every time the ball would go near the bounds or out of bounds of the game board. Therefore, separate dataset generation providing `_near_edges` samples is provided. This mostly solves the noise issues when approaching OOB positions.
    - The above also shows that the current approach could be a limitation for any more complex games where there is e.g. movement of the screen, objects disappearing and reappearing or when some game states occure only occasionally or are hardly reachable. These would not get enough samples and renderer would show wrong/noise image for those states. Similar limitation applies to physics model.

### Physics model - `phys`
- Simulates ball movement, bounces and collision detection with paddles.
- Is similar to multivariate time series prediction problem, where based on sequence of past values (or a vector of values in this case), we predict the next value vector.
- Sequence consists of N past state vectors. Each vector describes the scene: paddle positions, ball position and direction, whether the game was reset after loss, etc.
- Physics model predicts new state vector for time N+1. This is used for rendering the scene in the current frame. This new prediction is then appended to the list of past prediction and they are together fed to the simulation neural network for next step.
- Time series problem calls for Recurrent Neural Network Implementation. While I evaluated both vanilla RNNs and Gated Recurrent Units (GRU), the most promising results were provided by LSTM layers.
- Stability of the ball movement presented an isssue. Ball would sometimes move in arcs or spirals even though linear movement was expected.. After many trials and errors, Bidir mode for the LSTM provided much needed stabilisation.

## Project structure
- `bash` - helper bash scripts
- `dataset` - `pix` - rendering dataset, `phys` - ball physics dataset
- `experiments` - various short experiment jupyter notebooks
- `game` - subproject which is used to generate training datasets both for rendering and physics. It is essentially an implementation of Pong game in PyGame, which serves as precursor for neural network pong. Neural network pong is trained based on data sampled from this game.
- `models` - contains trained models
- `phys` - training code, jupyter notebooks and supporting code for training the physics model
- `pix` - training code, jupyter notebooks and supporting code for training the renderer model
- `viewer` - subproject that contains application that runs locally on user's computer allowing them to play/observe the game. It runs the renderer and physics neural networks in inference mode.
- `webviewer` - subproject that contains web application that can run in user's browser allowing them to play/observe the game. It runs the renderer and physics neural networks in inference mode. Both models need to be exported to ONNX to support this. The webviewer application itself is written in pure JS and uses ONNX runtime as only dependency. No NodeJS needed.
- `common_train.py` and `common_utils.py` - thin layer built on top of PyTorch, matplotlib, Pillow and Weights and biases, used for training.
- `ds_scatter.py` - helper tool which shows scatter plot of all positions sampled in the phys dataset
- `ds_viewer.py` - helper tool which allows user to browse physics dataset samples
- `math2d.py` - collision detection that is used in the `game` subproject, which is used for generating training dataset. Also used in viewer.py when user sets deterministic simulation mode instead of neural network sim.
- `metadata.json` - instead of repeating constant column/values (e.g. maximal position value used for de/normalisation) in each row of the dataset, these can be extracted to the `metadata.json` file and later injected to the Dataset classes.
- `.mp3 files` - used as notification when training epoch completes (similar to Google Collab notifications). There are distinct sounds for loss going lower and higher.

## Known Issues
- Replication: after regenerating the DS and retraining the rendering model, there appears to be more noise when ball approaches undersampled positions. This was not observed on original dataset.
- Low sample efficiency - both rendering and physics model require in order of millions of samples to be successfully trained. Same applies to training times, which are around 20hrs on RTX 5090. For a problem of this complexity, sample efficiency should be much higher and training times much lower. Higher batch sizes speed up the training, but not significantly enough.
- Model size/parameter count - both rendering and physics models require order of magnitude more parameters that would be intuitively expected for a problem of this class.

# Future research
- Investigate how this approach scales to different arcade games.
- Joint model: use one model for both rendering and physics

# References
## Renderer model:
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
- No coding AI or agent was used in making this project.
- The only AI involved in development of this project were occasional "AI overview" or "AI search" search results in Google Search or Duck Duck Go.