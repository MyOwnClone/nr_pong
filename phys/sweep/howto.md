## How to use Hyperparam sweep

- experiment's code is defined in `hsweep_phys_experiment.py`
    - multiples of these experiments are run after each other and possibly in parallel
    - put training code there and parameters over which the sweep is done should be loaded from config, such as config.batch_size
- `start_sweep_agents.sh` is shell script helper, which acts as a launcher
    - all this setup is because if I ran all from the notebook, I would get concurency errors from wandb
- `hsweep_start.ipynb` defines which parameters we sweep over and what are their probability distribution

1. define experiment code in `hsweep_phys_experiment.py`
2. define which hyperparams to search over in `hsweep_start.ipynb`
3. run `hsweep_start.ipynb` which invokes the `start_sweep_agents.sh`to spawn multiple sweep agents (processes)