# NrPong - an arcade game as a neural network

# The Idea
Can a video game be implemented as a neural network? What would it take? Neural nets are turing complete and universal approximation theorem says that it should be possible, but what does it really take?

We already see large generative video models and some promptable world models doing this, but how would we do this on much smaller scale for just one game and largely from scratch, just by using PyTorch and the usual machine learning ecosystem libraries, without any pre-existing AI models?

The project explores this topic.

# Motivation - Why do this at all?
It took me less than an hour to code the PyGame version of the game Pong, which I have used to generate the training dataset. It took me tens of hours to research how to turn the dataset and the game into a neural network and additional tens of hours to train the neural network models. This sounds like a colossal waste of time. But it wasn't, as I have gained deeper understanding of what it takes for the neural network to emulate the behaviour of a deterministic application.

This project therefore exists as:

1. A technical curiosity tech demo
2. Research into turning deterministic video games to stochastic deep learning models
3. Research into neural rendering
4. Research into time series modelling to simulate game physics using Recurrent Neural Networks
5. Shows how to do this all end-to-end - code the game in deterministic programming language, prepare the dataset from it and train the AI models to emulate that game.

# The Method

The approach is twofold. We "divide and conquer" by separating the problem into rendering and  physics simulation.

Each would be handled by its own neural network and a separate dataset, both sampled from the same prior, handcrafted PyGame clone of the Pong game.

The approach goes like this:
1. Implement the Pong clone in PyGame
2. Create the dataset for renderer by capturing game state: mapping from `(paddle positions, ball positions) -> screenshots`.
3. Train the renderer neural network.
4. Create the dataset for "physics" simulation, mapping from `list of past states (ball positions, direction, paddle positions, ball vs paddle collisions, bounces) -> next state` by capturing sequences of state transitions.
5. Train the physics neural network.
6. Implement a viewer - a desktop app which runs both neural networks in inference mode, simulates the state transitions using the physics neural network and routes the current state + possible user inputs to the renderer network.
7. Iterate many times over to find the right neural network architectures, do a feature engineering: find the right features and targets/labels for neural networks, train them, test them in the viewer and repeat until we get satisfactory results.

# Code availability
[https://github.com/MyOwnClone/nr_pong](https://github.com/MyOwnClone/nr_pong)

# Play it in browser:
[https://myownclone.github.io/nr_pong_webviewer/](https://myownclone.github.io/nr_pong_webviewer/)

# Images
What the emulated Pong looks like in the inference desktop app using PyTorch and Tkinter:

![inference model screenshot](docs/readme/tkinter-pytorch.png) ![inference model gif](docs/readme/desktop-inference.gif)

The same neural network Pong exported as ONNX running in a browser:

![web viewer](docs/readme/web-onnx.png) ![web onnx inference gif](docs/readme/onnx-inference.gif)

# Prior work

## World Models paper: Recurrent World Models Facilitate Policy Evolution
This project served as the conceptual inspiration and a proof of concept that something similar can be achieved.
[https://worldmodels.github.io/](https://worldmodels.github.io/)


## DCGAN paper and PyTorch code sample
The idea of using noise vector as input and then upscaling it to larger 2D spatial dimensions originates from here.

That is what I used initially for the renderer, however, one aspect of said approach was unsatisfactory: ConvTransposed2D led to grid-like checkerboard artifacts, so after trial and error and web research, I resorted to use Conv and PixelShuffler layers. See later sections.

The GAN aspect of this paper is not used in the nr_pong project.


DCGAN achitecture was introduced in the paper: Unsupervised representation learning with Deep Convolutional Generative Adversarial Networks [https://arxiv.org/pdf/1511.06434](https://arxiv.org/pdf/1511.06434)

[https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)

## Pixynapse project
I also tried to implement DC GAN like architecture once in the past in another pet project of mine - `Pixynapse`. This project used Unity game engine and a 3D model of Lara Croft for generating the training dataset and then I trained a neural network similar to DCGAN architecture which took the scene description as an input (character position and rotation) and "upscaled" that input feature vector through many learned deconvolution layers to a 2D image. Resulting neural network was also able to render shadows, although it sometimes manifested similar checkerboard artefacts mentioned elsewhere in this article.

You can see a screenshot and a video from the Pixynapse project below:

![alt text](docs/paper/pixynapse.jpg)
![alt text](docs/paper/pixynapse.gif)

## RNNs, GRUs and LSTMs
Recurent neural networks keep a hidden state acting as a memory. On a step `t=1`, a hidden state from step `t=0` is passed to the network along with the regular inputs. This allows RNNs to model problems where a notion of memory is useful. In our case, the memory provides a latent representation of past states of the game - e.g. past positions of the ball and paddles. This representation is created by learnable transformation during training. When RNN is applied on the input sequence, each item in the sequence is passed through the network while the hidden state of the network from previous sequence item is passed as additional input.
RNNs can be used for regression and classification and also for time series prediction. Problem of physical behaviour in `nr_pong` is similar to time series prediction.

`RNNs` have downsides, though. For one, the last version hidden state - a memory - could overwrite earlier memories, causing the network to remember just one past state and forget the rest. Therefore some memory management, weighing and gating is required. Training is another problem. Since RNNs can process sequences, during a training a gradient needs to pass through the unrolled version of RNN before weight updates. Unrolled (temporally unfolded) version of RNN is basically each RNN layer repeated `sequence_length` times. This effectively makes the RNN a deeper network, which can introduce problems for passing of the gradient, leading to a problem called `vanishing gradient`. GRUs and LSTMs try to solve these problems.

RNN image taken from wikipedia [https://en.wikipedia.org/wiki/Recurrent_neural_network](https://en.wikipedia.org/wiki/Recurrent_neural_network), showing compressed RNN cell and temporally unfolded version (when processing sequence of N items):

![RNN image from wikipedia](docs/paper/rnn-image.png)

`GRU` - Gated recurrent units improve upon the plain RNNs by having a gating mechanism controlled by learnable parameters, where the gating mechanism controls which of the input sequence data is passed to output, to the memory and how they interact. This should help with the memory problem described above. GRUs were introduced in [paper](https://arxiv.org/abs/1406.1078).

`LSTM` - Long Short Term Memory - improves upon plain RNNs by introducing more separate gates for controlling how the state and inputs are transformed into the next state, output and internal cell state. They allow the network to capture more of the long term temporal relationships. LSTMs also partially solve the vanishing gradient problem. LSTMs were introduced in Sepp Hochreiter; Jürgen Schmidhuber (1997). "Long short-term memory". Neural Computation: [Link to paper](https://www.researchgate.net/publication/13853244_Long_Short-Term_Memory)

Structure of LSTM cell (wikipedia: [https://en.wikipedia.org/wiki/Long_short-term_memory](https://en.wikipedia.org/wiki/Long_short-term_memory))
![LSTM cell image from wikipedia](docs/paper/lstm-cell.png)

Various articles on [https://docs.pytorch.org/tutorials](https://docs.pytorch.org/tutorials) show proper usage of recurrent neural networks, I used code samples during the research phase to familiarize myself with the Recurrent Neural Network architectures, including plain `RNN`, `GRUs`, `LSTMs` and their implementations in PyTorch. When applying to the `nr_pong` project, LSTM proved to have the best performance (lowest loss).

`LSTM` is used for physics simulation in this project. It handles processing of ball movement, bounces off of the horizontal edges and collision detection of the ball colliding with paddles.
A configurable `seplen` option defines the number of past states (describing paddle y positions, ball x and y positions, directions values for x and y axes with possible values of -1 and 1, reset_flag).
Reset flag indicates whether the game over state happened in the given sequence item.

# What is done by neural networks and what is done by deterministic code
- Performed by neural networks
    - Game board rendering
    - Ball movement, collision detection with paddles and bounces off the horizontal edges
- Performed by deterministic code
    - Paddle “AI” in follow mode (Y axis movement to match ball Y coord). This is mostly to demonstrate the synergy between deterministic code and the neural network "simulation". The neural network could be also trained for this, but it would be very simplistic.
    - Input handling
    - Game over detection, score counting, random positioning
    - GUI around the game board
    - Neural network inference itself 

# On implementation of the game used to generate the dataset

In order to get the training data, I have written a Pong game clone by using PyGame. 

This game can be used for generating both renderer network and physics simulation training datasets.

The game implementation also needs to have a reliable collision detection algorithm, in order for our dataset and then the neural network to manifest correct collision detection behaviour.
After iterating on multiple approaches, I used the algorithm described in [https://www.geeksforgeeks.org/dsa/check-if-any-point-overlaps-the-given-circle-and-rectangle/](https://www.geeksforgeeks.org/dsa/check-if-any-point-overlaps-the-given-circle-and-rectangle/) which I have adapted in `rect_circle_collision_clamp()` in `math2d.py`.

# Dataset, data formats, normalization

| Type | Recommended number of samples | Data size in MB for recommended amount of samples  | Notes | How to generate |
| --- | --- | --- | --- | --- |
| Renderer (pix) - grad | 2M | ~1.8 GB compressed (xz, image data already pre-compressed with PNG compression) |  Grad - color with gradient as a background, colored paddles and ball, normal positions | `DS Gen->Sample Pix - Gradient` launch item or `python3 dsgen/dsgen.py --gradient --dataset_export_path=<ds-folder>` |
| Renderer (pix) - grad near edges | 500k |  ~ 470 MB compressed (xz archive, image data already pre-compressed with PNG compression) | Grad near edges - color with gradient as a background, colored paddles and ball, samples where paddles and ball are near screen edges, which are normally undersampled | `DS Gen->Sample Pix - Gradient near edges` launch item or `python3 dsgen/dsgen.py --gradient-edge --dataset_export_path=<ds-folder>`|
| Ball physics + collision detection + bounces | 8M | 31 MB compressed (xz) | | `DS Gen ->Sample ball physics` launch item or `python3 dsgen/dsgen.py --phys --dataset_export_path=<ds-folder>` |

Dataset columns are normalized before training. Position values are divided by `max_position`, which is stored in `metadata.json`.
In ground truth state, positions are in the range of 0-400, they get normalized by dividing by `max_position`, which equals to 400, resulting in values between 0-1.
Directions can be values of 1 or -1 on each axis. They are normalized by first moving into the 0-2 range and then dividing by 2.
"Boolean" flags are converted into floats. During inference, they are thresholded.

# Neural network architectures

| Model |  Parameter count   | Size (MBs) |  Layers   | Details | hyperparameters | WandB report link |
| --- | --- | --- | --- | --- | --- | --- |
| Renderer (pix), PixelShuffler_64 | 4 739 427 | 19MB (32b float precision) | 3x (Conv2D->PixelShuffler->BatchNorm2D->ReLU) Conv2D + TanH | Hidden channels: 96 | Batch size: 8, initial learning rate: 1e-3, Reduce LR on plateau LR schedule, AdamW optimizer, 40 epochs  | [https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-pix/reports/Nr-pong-pix-renderer-model-training-report--VmlldzoxODQ3MDU3Ng?accessToken=qs6n384zdcc591b8zls0sf6uw63w4n7t0bajti7onmxdd4kkvwp58n1rakdmvh9j](https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-pix/reports/Nr-pong-pix-renderer-model-training-report--VmlldzoxODQ3MDU3Ng?accessToken=qs6n384zdcc591b8zls0sf6uw63w4n7t0bajti7onmxdd4kkvwp58n1rakdmvh9j) |
| Physics (phys), LSTMLinBNBidir | 932 635 | 3MB (32b float precision)  | LSTM->BatchNorm1D->TanH->Linear | LSTM (bidirectional, 3 layers, 128 hidden dimensions) | Batch size: 8192, initial learning rate: 1e-3, Reduce LR on plateau LR schedule, AdamW optimizer, 130 epochs | [https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-physics/reports/Nr-Pong-phys-model--VmlldzoxODQ3MDU4MQ?accessToken=b1q56uzlm3fgg4tkcxuo00s7s9qlimxh6wgk4n78asfvofe3u55ycq852p1mnng2](https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-physics/reports/Nr-Pong-phys-model--VmlldzoxODQ3MDU4MQ?accessToken=b1q56uzlm3fgg4tkcxuo00s7s9qlimxh6wgk4n78asfvofe3u55ycq852p1mnng2) |

# Training charts

`Pix` renderer model final training run loss and learning rate plots (using WandB reporting feature):

![alt text](docs/paper/pix-loss-plots.png)
[https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-pix/reports/Nr-pong-pix-renderer-model-training-report--VmlldzoxODQ3MDU3Ng?accessToken=qs6n384zdcc591b8zls0sf6uw63w4n7t0bajti7onmxdd4kkvwp58n1rakdmvh9j](https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-pix/reports/Nr-pong-pix-renderer-model-training-report--VmlldzoxODQ3MDU3Ng?accessToken=qs6n384zdcc591b8zls0sf6uw63w4n7t0bajti7onmxdd4kkvwp58n1rakdmvh9j)

`Phys` model final training run loss and learning rate plots:

![alt text](docs/paper/phys-loss-plots.png)

[https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-physics/reports/Nr-Pong-phys-model--VmlldzoxODQ3MDU4MQ](https://forge.coreweave.com/wandb/tomas-vymazal-org/nr-pong-physics/reports/Nr-Pong-phys-model--VmlldzoxODQ3MDU4MQ)

# Rendering model - `pix`
- Takes the ball and paddle positions as input vector and produces 2D matrix of 3 channel pixel values (RGB). The output resolution is 64x64 pixels.
- Inspired by DCGAN, where the model received a noise vector and "upscaled" it through inverse convolutions to a full image.
    - This upscaling from 1D input to a 2D image through multiple consecutive layers is the central principle used in the rendering model
- One of my friends described this upscaling approach (from the scene description vector to pixel data) as a metaphor of basically compressing all the game states and pixel outputs into a gigantic LUT, the neural network being the elaborate LUT here. I think this notion helps with understanding the underlying mechanism.
- Originally used `ConvTransposed2D` layer (similar to `DCGAN`), but while it worked in rough terms, it generated a grid overlay pattern - a checkerboard artefacting - over the resulting image.
- I later investigated different modes to render the scene without the checkerboard artefacts through research and trial and error ended up with combination of `Convolutional` and `PixelShuffler` layers.
    - `Conv` layer upscales the number of internal channels, while keeping the spatial dimensions (width and height) the same.
    - `PixelShuffler` layer than basically trades the internal channels for higher spatial dimensions, resulting in the upscaling effect described above.
- There is an important problem of sampling all the various game states and making sure you actually reach all the possible game states during dataset generation/sampling. If we just sampled normal gameplay, the states where the ball or paddles were at the edges of the screen would be undersampled. This led to the appearance of noise every time the ball would go near the bounds or out of bounds of the game board. Therefore, separate dataset generation providing `_near_edges` samples is provided. This mostly solves the noise issues when approaching OOB positions.
    - The above also shows that the current approach could be a limitation for any more complex games where there is e.g. movement off the screen, objects disappearing and reappearing or when some game states occur only occasionally or are hardly reachable. These would not get enough samples and the renderer would show the wrong/noise image for those states. Similar limitations apply to the physics model.
- Usage of `TanH` activation is counter intuitive, as it produces values in the range of -1 to 1, which do not map directly to the usual pixel range of 0-1 (0-255 denormalized). `Sigmoid` would intuitively make more sense here, but when training the model using `Sigmoid` as final activation, loss did not improve over the `TanH` activations.
- In my earlier neural rendering project - `Pixynapse`, I experimented with various loss functions for the renderer. Loss is supposed to tell the model how much the generated image is different from the expected image. Originally I used pixel and channel wise MSE loss, but this wasn't effective, as it ignored spatial dimensions, neighbouring pixel values and also gave the same weight to every pixel, ignoring possible signal e.g. from contrast, etc. 
- During the research, I came across `Structural Similarity Index Measure` - [https://lightning.ai/docs/torchmetrics/stable/image/structural_similarity](https://lightning.ai/docs/torchmetrics/stable/image/structural_similarity), [https://en.wikipedia.org/wiki/Structural_similarity](https://en.wikipedia.org/wiki/Structural_similarity). This loss is tailor made for measuring perceived change in structure of digital images and videos, and therefore is much more fitting for image data.
- `SSIM` loss is employed through the use of `torchmetrics` package.

## Problems with `Deconvolution` / `ConvTranposed2D` artifacts

As described above, initial implementation based on the `ConvTranspose2D` upscaling approach generated "gridlike" or checkerboard artefacts where parts of the image seemed to be overlayed by the grid, occluding the expected content.
This can be seen on the screenshot below, where the ball is occluded by a line. This line is part of the regular grid which was occluding other dynamic parts of the image too.

![alt text](docs/paper/convtransposed-2d-artifact-1.png)

The other pattern which `ConvTransposed2D` introduced is shown below. Instead of dynamic parts of the image (paddles and balls) being at their expected positions, parts of them were rendered alongside the grid like pattern.

![alt text](docs/paper/convtransposed-2d-artifact-2.png)

A great article explains Why deconvolution is causing the checkerboard artefacts: [https://distill.pub/2016/deconv-checkerboard/](https://distill.pub/2016/deconv-checkerboard/)
Images from the same article show the checkerboarding effect:

![alt text](docs/paper/deconv-artifacts.png)

As mentioned above, a combination of `Conv` and `PixelShuffler` layers replaced the `ConvTraponse2D` layer and that solved the issue in `nr_pong`.

## Problems with undersampled edge cases and noisy artefacts

Another problem that occurred in training of the rendering model is the problem of sampling all the possible states of the game.

During normal gameplay, the ball mostly travels around the center of the screen and less often near the edges. This case of the ball being near the edges ends up undersampled in the training DS.
The result of this is shown in the screenshot below. Note the out of place pixels and note that the ball is near the edge of the screen.

To counteract this, during the dataset generation, there is a special mode used to generate samples where the ball is placed at those normally undersampled positions.

This counters the noise problem to a large degree, but not completely, as these artefacts often appear even in the "final" neural networks.

I also suspect that aspect of randomness comes into play here.

Earlier version of the generated dataset exhibits fewer of these noisy artefacts in trained models. A dataset generated a few days before publishing this repository manifested slightly more noise.
This could either be caused by a behavioural change in code that was introduced later and affected the generated dataset or this could be accounted to the randomness in the dataset generation process.

Further investigation can reveal the true culprit, because the randomness aspect can of course be mitigated by starting the generation with a constant random seed. 

I did not investigate this further because of the time it takes to retrain the models and due to a self imposed deadline to finish this project before Christmas :-)

![literal edge case](docs/paper/literal-edge-case.png)

# Physics model - `phys`
- Simulates the ball's movement, bounces and collision detection with the paddles.
- Is similar to multivariate time series prediction problem, where based on sequence of past states (or a vector of values in this case), we predict the next state vector/value.
- Each sequence vector is comprised of `(left_paddle_y, right_paddle_y, ball_x, ball_y, ball_dir_x, ball_dir_y, bounced_01)`. We use `N` past state vectors, where N is hyperparameter `seplen`. During Dataset instantiation, sequences are also separated to subsequences, using `got_reset_01=True` as separator value. The dataset also contains more columns but they end up being unused.  
- Physics model predicts the next state vector. The state vector is then used for rendering the scene in the current frame, where the state is passed to the renderer `pix` neural network. Once a new state is predicted, it is added to the sequence of past states reused in prediction for the next step state.
- Time series problem calls for Recurrent Neural Network Implementation. While I evaluated both vanilla `RNNs` and Gated Recurrent Units (`GRU`), the most promising results were provided by LSTM layers.
- Stability of the ball movement presented an issue. The ball would sometimes move in arcs or spirals even though linear movement was expected. After many trials and errors, `Bidirectional` mode for the `LSTM` provided much needed stabilisation.
- MSE loss was employed during the physics model training, comparing predicted values of ball dynamics with ground truth values.
- Because our neural network game implementation is supposed to be playable, in the viewer application, `left_paddle_y` and `right_paddle_y` are overridden with values from the GUI.

## Bidir usage, stability
During the research, I struggled with a behaviour where the movement of the ball was very unstable, even though it was supposed to be linear.
Initially, using `Bidirectional` `LSTM` layer helped to circumvent a lot of instability. That solved the issue in part, but instability of balls movement with respect to how it was expected to behave was still present.

## Things tried to improve stability
- I experimented with additional loss term - `stability loss term` - which favoured lower standart deviation of generated values w.r.t to their previous values. This was supposed to make them differ less, thus appear more stable. The stability loss term was weighted with normal MSE loss during training. Various weights were evaluated without much effect. In the end, this feature is disabled.
- Clamping of neural network output values was also employed, since we know the expected range of output values, we could clamp the outliers.
- I also experimented with various roundings and thresholding modes for certain features and also tried adding more feature columns when generating a dataset, providing more data and metadata to the model.
- Changing the length of the sequence (`seplen` hyperparameter) that the model processes. Too short of a sequence (e.g. just past 2 states) does not contain enough information e.g. when the ball just bounced off the edge - we would have just one position during the bounce and one after the bounce, but nothing before the bounce. Using longer sequence helped with stability and I ended up using `seplen` value of 10. Large values provided just diminishing returns, and they also prolonged the training.
- In the end, scaling up the dataset to have more samples proved to be most effective.

## Collision detection problems
Initially there were also problems with collision detection. One of the major improvements regarding that was brought by changing the dataset generation process to sample various game states in a more balanced manner, for example if the left player loses 10x more than the right player or if the left paddle collides with the ball much less often than the right paddle, this imbalance needs to be remediated.

## Physics behaviour artefacts
Most of the misbehaviours are largely solved, although some of them still appear from time to time. The failure modes and artefacts are listed below:
- After reset, the ball does not move straight but sometimes spirals or moves in non linear manner even though there is nothing to bounce off. You can see it in the following screenshot, where the ball trajectory is shown in red. The begining of the red line is curved, but it should be straight.

![after reset spiral](docs/paper/after-reset-spiral.png)

- Not entirely linear ball movement. This is still visible when the "render trajectory" option is enabled, however to much lesser degreee than before applying various mitigations to this problem.

- Collisions were sometimes misdetected and the ball passed through the paddle. This was largely solved and does not happen anymore.

- After bouncing off the paddle, the ball can end up spiralling before returning to the expected linear movement again. Mostly solved.

- Ball movement tied to the paddle movement speed changes. E.g. when the paddle would move faster (user moving it faster than it was moved during the DS generation). This would cause the ball movement to manifest weird arcs instead of linear movement. This is solved by changing the DS generation code to use various paddle movement speeds.

- Ball movement tied to paddle movement. E.g. when paddles were not moving at all, the ball would not move either. This was caused by undersampling of the case of static paddles, so the model did not see many examples of the paddles being static while the ball is moving. Solved by changing the DS generation mode to present this use case more often.

## RNN vs GRU vs LSTM
Since the ball movement problem is basically a time series prediction problem, I experimented with various Recurrent Neural Networks which can be used to solve this kind of a problem.

Baseline `RNN` worked only to a degree, I also experimented with `GRU` and ultimately ended up with using LSTM layers.

I also experimented with various modifications of LSTM, e.g. attaching small attention like layer (dynamically computed weights) on top of the `LSTM`.

As noted above, `LSTM` in `Bidirectional` mode proved to bring the best results in the end.

# Length of training & sample efficiency
One of the major issues of this project and the whole approach is very low sample efficiency, resulting in need of very large number of samples and requiring long training.

Using larger batch sizes did not solve the time issue either.

The amount of samples in the dataset, resulting neural network parameter count and also the time required for training is orders of magnitude larger than I would have estimated.

For the physics model to be trained, it took 1d 3h on the RTX5090, using 130 epochs, reaching `test_loss` 0.000568, by using `batch_size` 8192, using 8M samples. 

For the rendering model, it took 2d 18h to train on the RTX5090. Reaching `test_loss` 0.00542, by using `batch_size` of 8, DS size of 2m samples (feature vectors x screenshots) for normal case and 500k samples for edge case. Larger batch size lead to higher loss and did not improve training time substantially. 

All of these compute and memory requirements and dataset size seems much larger than expected to me. Leaving optimisation for future research, possible solutions are mentioned in a later section.

# WandB hyperparameter sweep

As part of the research into ideal hyperparameter setup, I used `Weights and Biases` hyperparameter sweep which is a form of Neural Architecture Search.

The hyperparameter sweep setup that I used involved a Bayesian search with optimisation guided by minimizing the test loss.

Hyperparam sweep mainly informed batch size and the optimal learning rate for both renderer and physics models.

# Eval code
Similar to hyperparam sweep described above, I also used custom eval code with handcoded grid search, combined with Weights and Biases plotting.

As opposed to WandB hyperparameter search, this was a brute force technique iterating over possible combinations of hyperparameters, logging loss metrics, basically a form of grid search.

I used this mainly for the physics model. For each distinct hyperparameter (e.g. a network architecture - a certain PyTorch Module - say LSTMBidir vs GRU, or initial learning rate range) there was one eval notebook. 

This has some downsides. While WandB hyperparameter sweeps can run in parallel, my custom eval code ran sequentially. 

Also, since my evals were more targetted, they most likely could find only local minima, where WandB hyperparameter sweep could search over more customized (and possibly larger) hyperparameter space, directed by Bayesian search and optimizing for test loss, instead of just enumerating possible quantized hyperparameters.

# Choice of Optimizer
I evaluated 3 optimizers, all provided by PyTorch: `SGD`, `Adam` and `AdamW`.

I evaluated them using both WandB hyperparameter sweep and custom eval notebooks.

Of those three, `AdamW` converged fastest to the lowest loss.

# Learning rate schedule
Decaying learning rate can be used as a form of regularization. I used `ReduceLROnPlateau` LR scheduler, which keeps the LR constant as long as the target metric (here, the test loss) goes down. If the target metric plateaus (no longer goes down or even starts to increase), the LR scheduler decreases the learning rate by a given factor.

# On implementation of common_train and utility code
`common_train` and utility functions add a thin layer on top of PyTorch, Pandas and WandB code adding a notion of custom training steps, hyperparameter storage, logging and some convenience features. 

After completing the first epoch, the system will print ETA on how long the whole training will take, calculated based on the timing for the first epoch.

Upon completing each epoch, an ETA for the next epoch completion is printed. The system also allows to enable audio cues on epoch completion, providing sound notifications on epoch completion. Distinct sounds for cases when the loss goes down or up can also be enabled, providing another modality to the user to oversee the training process without the need of regularly checking training logs.

Training checkpoints can also be send to Weights and Biases web service, together with loss metrics.

All the logging is passed to both `stdout` and a log file in append mode.

# Issues
- Noisy rendering artefacts when the ball approaches undersampled positions.

- As stated above, major issue I see in the current approach and implementation are compute requirements, training, model (weight parameter count) and dataset size. These requirements are orders of magnitude larger than I would have intuitively expected. Leaving improvements for possible future research.
    - If we compare the Python implementation of the game which has around 40kB of source code (no other assets since rendering was procedural) with the size of both neural networks combined which have 23MB we can see the glaring difference. 
    - Both datasets combined clock around 2.4 GB compressed.
    - Training times are also very long, 2.5 days for the rendering model and 1d 3 hours for the physics model on the RTX5090. For comparison, manually coding the Python game itself took under 1 hour.

- Limited scalability to different games of same type. Even for similarly complex games, significant time would have to be taken to do feature engineering, data export, processing and transformation and then retraining the models, including multiple trial and errors, and possible hyperparameter optimisations.

- Even more limited scalability to more complex games - more complex games (with multiple game screens, more moving objects, possible NPCs with "AI") would be even more difficult to sample data from, especially to sample less common events, etc. This would require either a human to manually play through the game (with sampling running in the background) or having some sort of ad hoc AI (or LLM controlled bot) to do the play through with the goal of reaching all possible game states, so they can be represented in the training dataset. More complex games would also presumably require even larger datasets or more pronounced graphics (possibly with higher image resolution), which would also increase the compute requirements and training times.

# Future research
- Usage of LLMs and agents to speed up various parts of development or to optimize the neural architecture, dataset sampling protocol or overall concept.

- Possible use of one joint model handling both rendering and next state prediction.

- Improvements in efficiency, reducing training times and network and dataset size. Current compute requirements, model size, dataset size and training times are much longer than what I expected starting the project. Possible optimisations include different model architecture, different ways of sampling the prior, using of different features, possible joint model (for both renderer and physics) or using off the shelf image generation model or something similar to `ControlNet`. Another possible optimisation in regards to training speed is using lower floating point precision for model weights or using mixed precision training.

- One major problem with this approach w.r.t scaling to other games is in order to represent the game, we need to sample all its possible states and pixel/image data, which is not always easy, especially if one does not have control over the game's source code. In this project, I reimplemented the game first, so I had full control over the sampling process, but even then, some edge cases ended up undersampled and under-represented, even in the case of a very simple game. More complex games with object persistence, multiple game screens, NPCs, rarely reachable game states, etc. can be much harder to sample and represent in the training dataset. Future research could investigate this avenue of inquiry. Possible approaches are using of ad hoc AI to play the game, using some sort of general AI (LLM controlled bot) for the play through or training reinforcement learning agent to do the play through.

- Higher resolution image outputs: in theory, this would just require a larger neural network (more layers, more parameters) + longer time to train

# Development workflow
Please note that major part of the development was done in my internal monorepo and I have only moved this project to its own dedicated repo when the project neared its completion.

# Visual parity with the original game
- I am aware that the rendering does not look like the original game of Pong, which was Black and White. This is intentional to use colours and gradients in the background to make it look more attractive. There is also an option to train a black and white renderer (if you generate black and white training dataset first).
- Original Pong also had different sized elements, divider line in the middle and score rendering. Divider line is omitted intentionally. Score rendering can be done by the viewer application and is in fact implemented in `viewer.py`.

# Reproducibility
- After doing the final training runs I was satisfied with, I used the latest version of the codebase to reproduce all the results again, ensuring that the results were not a fluke or a one off event.
- I have regenerated both renderer and phys training datasets again.
- I have retrained the neural networks again.
- Behaviours and results after retraining are largely the same as the original results, except for slightly noisier edge cases in renderer in repro dataset (described above).

# Libraries used
- For dataset generation: `PyGame`
- For training: `PyTorch, matplotlib, scipy, WandB, Pandas, Pillow, playsounds3` (for epoch completeness notifications) + my custom wrapper around all of this (`common_train`), `torchmetrics` (for SSIM loss used in renderer training)
- For inference: `PyTorch` + `Tkinter` 
- For browser inference: `ONNX Runtime - ORT`

# Contribution
Together with the accompanying Github repository, this article shows how to "convert" a deterministic arcade video game to a neural network computational substrate, including dataset generation using a custom made game clone, training neural networks and then running them in inference mode to "emulate" the ground truth game.
Various problems are described together with solutions to them, including rendering artefacts, simulation stability misbehaviours and more. Solutions are provided and alternative approaches described, together with some dead ends.

# Discussion and conclusion
The goal of this project was to convert an arcade video game from deterministic Python code to a neural network. Resulting architecture ended up using two neural networks, one for rendering and one for physics simulation. 

We saw some issues and respective solutions: e.g. that `ConvTranspose2D` for rendering wasn't the best choice and that a combination of `Conv` and `PixelShuffler` layers worked better and in case of this project, manifested fewer artefacts. We also discussed the physics simulation aspect, ball movement stability issues and various failure modes. We saw that bidirectional mode for `LSTMs` helped with physics simulation stability.

Even though rendering and physics is handled by the neural network processing, other parts of the functionality are still handled by deterministic Python code.

Primary goal of this paper: a working neural net clone of the original game was met. However, there are various problems with the current approach. Requirements for dataset size, neural network parameter count, and training time are very high, compared to how simple the original game is.

Even though the game is simple, sampling all the possible states in a balanced manner was still a problem that needed careful handling. However, today's frontier models (video generation models and playable world models) already show that this problem is solvable. 

`Nr_pong`'s approach is not a general one and is very ad hoc for just one game. Applying on similarly complex games should be feasible, but would still require some implementation and experimentation time. More complex games may require significant modifications or a different approach altogether.

This article also outlined some possible solutions to problems described above and some avenues of possible future research.

In the end, for me, the journey was more important than the destination. I learned quite a lot about the Python machine learning ecosystem, training dynamics, various problems and solutions and I hope that some of the experiences described here can also help other developers and researchers going along a similar path.

# References

## Renderer model:
- Original inspiration: [https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- `torch.nn.ConvTranspose2d` vs `torch.nn.Upsample` [https://discuss.pytorch.org/t/torch-nn-convtranspose2d-vs-torch-nn-upsample/30574](https://discuss.pytorch.org/t/torch-nn-convtranspose2d-vs-torch-nn-upsample/30574)
- Article on Deconvolution and checkerboard artifacts: [https://distill.pub/2016/deconv-checkerboard/](https://distill.pub/2016/deconv-checkerboard/)
- Great learning article on transposed convolutions [https://d2l.ai/chapter_computer-vision/transposed-conv.html#connection-to-matrix-transposition](https://d2l.ai/chapter_computer-vision/transposed-conv.html#connection-to-matrix-transposition)
- How to get rid of checkerboard artifacts [https://stackoverflow.com/questions/59101333/how-to-get-rid-of-checkerboard-artifacts](https://stackoverflow.com/questions/59101333/how-to-get-rid-of-checkerboard-artifacts)

## Physics - 2D ball movement and collision detection model
- Char RNN tutorial [https://docs.pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html)
- Char RNN classification tutorial: [https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html)
- Seq2seq translation tutorial [https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)

## Hyperparam sweeps
- Configuration [https://docs.coreweave.com/products/wandb/sweeps/define-sweep-configuration](https://docs.coreweave.com/products/wandb/sweeps/define-sweep-configuration)
- Parameter distributions [https://docs.coreweave.com/products/wandb/sweeps/sweep-config-keys#distribution-options-for-random-and-bayesian-search](https://docs.coreweave.com/products/wandb/sweeps/sweep-config-keys#distribution-options-for-random-and-bayesian-search)

## ONNX export, web inference using ORT
- [https://josh.earth/2023/04/15/canvas_scale_smooth](https://josh.earth/2023/04/15/canvas_scale_smooth)
- [https://fs-eire.github.io/onnxruntime/docs/tutorials/web/ep-webgpu.html](https://fs-eire.github.io/onnxruntime/docs/tutorials/web/ep-webgpu.html)
- [https://github.com/elliotwaite/pytorch-to-javascript-with-onnx-js](https://github.com/elliotwaite/pytorch-to-javascript-with-onnx-js)
- [https://github.com/onnx/onnx/discussions/6935](https://github.com/onnx/onnx/discussions/6935)

# Misc:
- Different weight init methods [https://stackoverflow.com/questions/49433936/how-do-i-initialize-weights-in-pytorch](https://stackoverflow.com/questions/49433936/how-do-i-initialize-weights-in-pytorch)
- RNN weight init methods: [https://discuss.pytorch.org/t/how-to-initialize-weights-bias-of-rnn-lstm-gru/2879](https://discuss.pytorch.org/t/how-to-initialize-weights-bias-of-rnn-lstm-gru/2879)
- World Models paper: Recurrent World Models Facilitate Policy Evolution: [https://worldmodels.github.io/](https://worldmodels.github.io/)
    - Served as conceptual inspiration and PoC that something similar can be achieved

# AI usage statement
- No coding AI/LLM or AI agent was used in the making of this project.
- The only AI involved in development of this project were occasional "AI overview" or "AI search" search results in Google Search or Duck Duck Go.