# Model sizes:
- BW
    - V1 32 
        - 468_739 - 8 hc
        - 1_053_315 - 12 hc
- Color:
    - V1 
        - 1_871_363 - 16 hidden channels
        - 1_056_393 - 12 hidden channels
        - 734k - 10 hc
        - 470_793 - 8 hc
    - V6 - 375k -  6 hc
    - V7 - 574k - 10 hc
    - V10 - 2_638_473 - 64 hc
    - NrPongPixModelDCGAN_64_Modular - 32 hc - 1_100_224 params
    - NrPongPixModelDCGAN_64_Modular - 128 hc - 12_658_432 params
    - PixelShuffler_64 - 96hc - 4_739_427 params

# Hyperparameter history
## Warmup
- `lr_scheduler_cls`
    - `lr_scheduler_cls=torch.optim.lr_scheduler.StepLR`, `lr_scheduler_params={"step_size":200, "gamma":0.95}`
    - `lr_scheduler_cls=torch.optim.lr_scheduler.LambdaLR`, `lr_scheduler_params={"lr_lambda": lr_lambda}`, `lr_lambda = lambda epoch: 0.95 ** epoch`    - 
- `num_workers = 0` for warmup, when there are only 100+ samples in dataset fraction, it saves A LOT OF time as opposed to have multiple workers just trying to sync, in warm days, use 4 to not make GPU to be maxed out and not to fry the desktop 8, 16 saturates all the CPU cores to the point that OS is very laggy, 16 also causes OOM sometimes (for 64x64 image mode)
- `batch_size` 
    - BW: 
        - 14336 for V1 with hc 12

    - color: 128, 5120, 4096, 1024, 256, 512, 768, can be left small cause warmup has only 78 items
- `hidden_channels`:
    - BW:
        - 8 - loss seems to plateau around 0.2 no matter what
        - 12 - same as with 8
        - 16
    - color:
        - 10 for v7
        - 12 for NrPongPixModelV1, 
        - 6 for NrPongPixModelV6_32, 
        - 32 for NrPongPixModelV5_32, 
        - 32, 12 for NrPongPixModelV1_64 
        - misc: 
            - with 2, it just learns to output black screen
            - 8 for color

## Full training
- `initial_learning_rate`
    - BW:
        - 0.3 for SGD
        - 0.1, 0.01 for Adam
    - COLOR:
        - 0.1 -> 0.0001 for color
- `num_workers`
    - 8 ok
    - 10 ok
    - 16 saturates all the CPU cores to the point when OS is very laggy
- `dataset_fraction = 1`
- `batch_size`
    - bw:
        - 12288
        - 10240
        - 8192
        - 2048
        - 64
    - color:
        - 8192 for V7 
        - 9216 for V6 
        - 12288 causes system RAM OOM even for NrPongPixModelV6_32 
        - 4096 for NrPongPixModelV5_32  
        - 512 for NrPongPixModelV5_64 
        - 1024 for NrPongPixModelV4_64 
        - 5120 was causing OOM for 64x64 image
## Sweeps:
    - dataset_fraction: 0.01 for v2 dataset, 0.1 for V3, 0.02 for V4

# Dataset fractions
- merged samples: 78    for dataset_fraction=0.00001
- merged samples: 391   for dataset_fraction=0.00005
- merged samples: 782   for dataset_fraction=0.0001

# dataset size
- v1 - old, deleted
- v2:
    - color - 7.5M samples, 5 normal, 2.5 edge
- v3: larger object size
    - color - 365k - 179k normal, 186k edge
- v4:
    - color:
        - 2M normal samples, generation took 1h 24m

# Timing
## Warmup
### 1000 epochs:
- fraction == 0.00001, timing: took 5m 23s for 32x32 model
- fraction == 0.00001, timing: took 6m 36s for 64x64 model
- fraction == 0.00001, timing: takes 2m 51 when num_workers=0
### 2000 epochs:
- fraction == 0.00001, timing: took 13, got to the loss 0.22860

## Full training

### BW

#### Training time:
- 32x32 
    - V1,
        - hc 8:  iteration took 16m 21s
        - hc 12: iteration took 15m
        - hc 16: iteration took 15m 15s
- 64x64
    - V4 dataset:
        - NrPongPixModelDCGAN_64_Modular: 
            - 1st epoch took 3m55s
            - 40 epochs took 161m 17s


#### Startup time
- 32x32 - 30s

### Color
#### Training time:
- 32x32 model: took 6h 2m for whole training
- 64x64 model: with full dataset: 
    - num_workers=4 : 1 iteration took 1h 27m
    - num_workers=16 : 1 iteration took 55m 21s
- NrPongPixModelV4_64:
    - num_workers=10: 1 iteration took 45m 44s
- NrPongPixModelV5_64:
    - num_workers=10: 1 iteration took 50m 42s    
- NrPongPixModelV5_32:
    - num_workers=10: 1 iteration took 36m 20s
- NrPongPixModelV6_32: 375_021 parameters, 1 iteration took 37m
- NrPongPixModelV7_32: 574k parameters, 1 iteration took 36m 38s
- NrPongPixModelV9_32_Modular: 
    - v3 pix grad dataset, fraction 1.0, 0.9 train fraction, NrPongPixModelV9_32_Modular, 1_338_489 params,  1 epoch took 10m 54s
    - v3 pix grad dataset, fraction 1.0, 0.9 train fraction, NrPongPixModelV9_64_Modular, 5_843_789 params,  1 epoch took 4m 42s (weird that it is shorther than model above, but that one was probly parallel with hsweep)
- NrPongPixModelV9_64_Modular - num_workers=6: 1 epoch - 20.3m, 10 epochs - 203m, 30 epochs - 669m
- NrPongPixModelV10_64_Modular - num_workers=6: hidden_channels = 64: 1 epoch took 24m 05s, 31 epochs took 12h 10m
- NrPongPixModelDCGAN_64_Modular - num_workers=8: hidden_channels = 64:
    - fracs 0.1, 0.5: 1 epoch took 5m25s
    - full DS: 30 epochs took 10h 35m
- NrPongPixModelDCGAN_64_Modular - num_workers=8: hidden_channels = 128:
    - fracs 0.01, 0.005: 1 epoch took 28s
    - fracs 1, 0.5: 1 epoch took 18m26s, 24 epochs took 439m
- PixelShuffler_64 - 96hc - 4_739_427 num_workers = 4:
    - fracs 1, 0.5: 1 epoch - 3014s - 50m, 20 epochs - 12h 40m (timing on Windows), 40 epochs took 28h13m (on Windows)


#### Startup time:
- 64x64 model: 5m 40s from start until the actual training starts (can be visible as GPU util and memory go from 10% to 90%)
- NrPongPixModelV5_64: 3m 47s until possible CUDA OOM, 4m to start training (high GPU util)
- NrPongPixModelV6_32: 3m 10s
- NrPongPixModelV7_32: 3m 18s
- NrPongPixModelV1 with 10hc: 3m 20s
- NrPongPixModelV10_64_Modular, num_workers=6: hidden_channels = 64: 
- NrPongPixModelDCGAN_64_Modular - num_workers=8: hidden_channels = 32:

## hyperparam sweep
- sequential
    - 10 experiments take around 30m
    - 20 experiments took 60m
- parallel
    - NrPongPixModelV9_32_Modular 
        - with 6 processes and 20 experiments per process - took 753m == 12.5h
        - 6 processes, 5 experiments per process, num_workers=6
            - maxes out all CPU cores for most of the time and PC is occasionally very slow

        - 6 processes, 10 experiments per process, num_workers=6
            - first epoch after 2m 9s
            - 20 epochs took around 41m 51s

        - 6 processes, 10 experiments per process, num_workers=6, NrPongPixModelV9_32_Modular
            - first epoch 9m 17s (one other training run in parallel to sweep)

        - 6, 50, 6, NrPongPixModelV9_32_Modular
            - 263 experiments took 599m

        - 6, 50, 6, NrPongPixModelV9_64_Modular
            - 188 experiments took 659m

        - 6, 50, 2, NrPongPixModelV9_64_Modular, v4 dataset