## Development workflow
All research and development was done manually.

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