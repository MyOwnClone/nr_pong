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

## LSTMs

# On implementation of game used to generate the dataset

# Renderer

## Previous version of the renderer concept - Unity

## Problems with ConvTranposed2D

## Problems with understampled edge cases

## Length of training

## Noisy artifacts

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

