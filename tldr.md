# NrPong - an arcade game as a neural network - TL;DR

I reimplemented a clasic arcade game Pong as neural network as an experiment to see what does it take to train such a thing and make it work, end to end.

First, I wrote a Pong game clone as deterministic Python code to gather training data. Then I trained two neural networks to simulate parts of the game behavior: a renderer and physics simulation.

After many trials and errors, research, hyperparam sweeps and architecture search, tens of hours of experimental training runs, I put it together in an app which runs the two neural networks and wires them up with user inputs.

It works. On the downside, neural networks are orders of magnitude larger than plain Python implementation and require long training and large datasets.

All research and development was done manually, without any coding LLMs/agents.

Github: [https://github.com/MyOwnClone/nr_pong](https://github.com/MyOwnClone/nr_pong)

Playable game as neural network: [https://myownclone.github.io/nr_pong_webviewer/](https://myownclone.github.io/nr_pong_webviewer/)

Paper: [https://myownclone.github.io/nr_pong/paper.html](https://myownclone.github.io/nr_pong/paper.html)