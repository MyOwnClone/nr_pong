# Idea
Can a videogame be implemented as neural network? What would it take? Neural nets are turing complete and universal approximation theorem says that it should be possible, but what does it really take?

We already see large generative video models and some promptable world models doing this, but how would we do this on much smaller scale for just one game and largely from scratch, just by using PyTorch and usual machine learning ecosystem libraries, without any pre-existing AI models?

This project explores this topic.

The approach is twofold. We divide and conquer by separating a problem to that of rendering and physics simulation.
Each would be handled by its own neural network and separate dataset, both sampled from the same prior, in this case handcrafted PyGame clone of the Pong game.

The approach goes like this:
1. Implement Pong game clone in PyGame
2. Create dataset for renderer by capturing game state: mapping from (paddle positions, ball positions) -> screenshots.
3. Train renderer neural network.
4. Create dataset for "physics" simulation (ball movement, collision detection with paddles and bounces) by capturing sequences of state transitions.
5. Train physics neural network.
6. Implement a viewer - desktop app which runs both neural networks in inference mode, simulates the state transitions using the physics neural network and routes the current state + possible user inputs to the renderer network.
7. Iterate many times over to find the right neural network architectures, do a feature engineering: find right features and targets/labels for neural networks, train them, test them in the viewer and repeat until we get satisfactory results.


# Prior work

## World Models paper: Recurrent World Models Facilitate Policy Evolution: https://worldmodels.github.io/
Served as conceptual inspiration and proof of concept that something similar can be achieved.

## DCGAN inspiration
https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
The idea of using noise vector as input and then upscaling it to larger 2d spatial dimensions originates from here.
This is what I used initially for the renderer, however, one aspect of the approach was unsatisfactory: ConvTransposed2D led to grid-like artifacts, so after trial and error and web research, I resorted to use Conv layers and PixelShuffler layer. See later sections TODO.

DC GAN achitecture was introduced in the paper: UNSUPERVISED REPRESENTATION LEARNING WITH DEEP CONVOLUTIONAL GENERATIVE ADVERSARIAL NETWORKS https://arxiv.org/pdf/1511.06434

## RNNs, GRUs and LSTMs
Recurrent Neural Networks work with internal state, where on subsequent inference steps, previous internal state is passed as one of the network inputs. This allows RNNs to model problems where a notion of chaning internal state - a memory - is useful. When RNN is applied on a input sequence, each item in the sequence is passed through the network while state of the network from previous sequence item is passed as additional input.
RNNs can be used for regression and classification and also for time series prediction.

GRU - Gated recurrent units improve upon the plain RNNs by having a gating mechanism controlled by learnable parameters, where the gating mechanism controls which of the input sequence data as passed to output, to the memory and how they interact. GRUs were introduced in [paper](https://arxiv.org/abs/1406.1078).

LSTM - Long Short Term Memory - improve upon plain RNNs by introducing more separate gates for controlling how the state and inputs are transformed into the next state, output and internal cell state. They allow the network to capture more of long term temporal relationships. LSTMs also partially solve vanishing gradient problem. LSTMs were introduces in Sepp Hochreiter; Jürgen Schmidhuber (1997). "Long short-term memory". Neural Computation: [Link to paper](https://www.researchgate.net/publication/13853244_Long_Short-Term_Memory)

Various tutorials on https://docs.pytorch.org/tutorials show proper usage of recurrent neural networks, I used them during the research phase to familiarize myself with the Recurrent Neural Network architectures, including plain RNN, GRUs and LSTMs. When applying to the NrPong project, LSTM proved to have best performance (lowest loss).

LSTM is used for physics simulation in this project. It handles processing of ball movement, bounces of the horizontal edges and collision detection of ball colliding with paddles.
A configurable `seplen` option defines the number of past states (describing paddle y positions, ball x and y positions, directions values for x and y axes with possible values of -1 and 1, reset_flag).
Reset flag indicates whether the game over state happened in given sequence item.

# On implementation of game used to generate the dataset

In order to get the training data, I have written a Pong game clone by using PyGame. This game can be used for generating both renderer network dataset and physics simulation dataset.
The game implementation also need to have reliable collision detection algorithm, in order for out dataset and then neural network later to manifest correct collision detection behavior too.
After iterating on multiple approaches, I used the approach from https://www.geeksforgeeks.org/dsa/check-if-any-point-overlaps-the-given-circle-and-rectangle/ which I have adapted in `rect_circle_collision_clamp()` in `math2d.py`

# Renderer

## Previous version of the renderer concept - Unity

## Problems with ConvTranposed2D

Initial implementation based on the ConvTranspose2D upscaling approach generated "gridlike" artefacts where parts of the image seemed to be overlaid by the grid, occluding the expected content.
This can be seen on the screenshow below where the ball is occluded by line. This line is part of regular grid which was occluding other dynamic parts of image too.

![alt text](docs/paper/convtransposed-2d-artifact-1.png)

The other pattern which ConvTransposed2D introduced is shown below. Instead of dynamic parts of the image (paddles and balls) being at expected pisitions, parts of them were rendered alongside the grid like pattern.

![alt text](docs/paper/convtransposed-2d-artifact-2.png)

## Problems with understampled edge cases and noisy artifacts

Another problem that occured in training the rendering model is a problem of sampling all the possible states of the game.
During normal gameplay, the ball mostly travels around the center of the screen and less often near the edges. This case of ball being near the edges ends up undersample in the training DS.
Product of this is shown on the screenshot below. Note the out of place pixels and note that ball is near the edge of the screen.
To counteract this, during the dataset generation, there is a special mode used to generate samples where the ball is placed on those normally undersampled positions.
This counters the noise problem to a large degree, but not completely, as these artifacts often appear even in the "finished" neural networks.
I also suspect that aspect of randomness comes into play here.
Earlier version of generated dataset exhibits less of these noisy artifacts in trained models. Dataset generated few days before publishing this repository manifested slightly more noise.
This could either be caused in behavioral change in code that was introduced later and affected the generated dataset or this could be accounted to the randomness in the dataset generation process.
Further investigation can reveal the true culprit, because randomness aspect can be of course mitigated by starting the generation with constant random seed. 
I did not investigate this further b/c of the time it takes to retrain the models and due to self imposed deadline to finish this project before christmas :-)

![literal edge case](docs/paper/literal-edge-case.png)

## Length of training & sample efficiency

# Physics

## Finding the right model

## LSTM usage

## Bidir usage, stability

## Things tried to improve stability

# WandB hyperparameter sweep

# Eval code

# On implementation of common_train and utility code

# On Python TkInter viewer

# On web ONNX viewer

# Issues

# Questions of scaling

## To different arcade games

## More compoplex games

# Future research

