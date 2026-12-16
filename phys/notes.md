# training time
- NrPongBallModelV3ReLUs, Model parameter count: 11_707, Windows, batch_size = 10240, Balanced_dataset_len=801_412, num workers = 8,  max features = 100
    - 1 epoch = 1 minute
    - 100 epochs = 1h 26m

- NrPongBallModelV4_5L_ReLU_Tanh, batch_size = 10240, Balanced_dataset_len=801_412, num workers = 8
    - max features = 100, 31_907 params:
       - 1st epoch - 2m 38s

- NrPongBallModelV4_5L_ReLU_Tanh, batch_size = 10240, Balanced_dataset_len=801_412, num workers = 8, 
    - max features = 1024, 3_165_191 params:
        - 1 epoch took - 57s

- LSTM and phys v4 dataset
    - frac=1.0, bs=128, hd=32, nl=1, M5 Mac
        - 1 epoch - train 286s, test 67s  - 4.7m and 67s
        - 68 epochs - 6h 45m
        - 190 epochs - 18h 39m
    - frac=1.0, bs=1024, hd=32, nl=1, M5 Mac
        - 1 epoch = 5m 21s - train 258s, test 62s - 4.3m - faster, buch larger losses: 0.0072946, 0.0042952
    - frac=1.0, bs=128, hd=64, nl=1, M5 Mac
        - 1 epoch = 6m 5s - train: 294.41s, test 68.97s

- LSTM and phys v6 dataset
    - frac=0.5, bs=128, hd=32, nl=1, M5 Mac
        - train: 152.24s - 2m, test 35.06s, 175s per epoch

- LSTM and phys v4 dataset again
    - fixed-lin-lr005-hd32-dsfrac1-bs128 frac=1, bs=128, hd=32, nl=1, M5 Mac
        - 217 epochs took 21h 23m
        - 1 epoch took 283s train, 64s test


- LSTM and phys v7 dataset
    - fixed-lin-lr005-hd32-dsfrac1-bs128 frac=1, bs=128, hd=32, nl=1, M5 Mac
        - train: 303.44s, test: (on 1 eps.) 70.34s
        - 243 epochs took 8h 10m

    - seplen9, fixed-lin-lr005-hd32-dsfrac1-bs128 frac=1, bs=128, hd=32, nl=1, M5 Mac
        - times: train: 404.70s, test: (on 1 eps.) 90.37s - each sequence is longer and BS is the same
        - 187 epochs took 1d:1h:0m57s

    - seplen9, lin-lr005-hd32-dsfrac1-bs1024-seplen9 frac=1, bs=1024, hd=32, nl=1, M5 Mac
        - times: train: 359.28s, test: (on 1 eps.) 87.06s

    - seplen9, lin-lr005-hd32-dsfrac1-bs1024-seplen9 frac=1, bs=4096, hd=32, nl=1, M5 Mac
        - times: train: 361.20s, test: (on 1 eps.) 89.08s - this is while parallel training (item above) runs too

- LSTM + ln, phys v8 dataset
    - seplen9, lin-lr005-hd32-dsfrac1-bs1024-seplen9 frac=1, bs=1024, hd=32, nl=1, M5 Mac
        - 1 epoch took train: 374.55s, test: (on 1 eps.) 90.17s
        - 10 epochs took 1h 17m
        - 150 epochs took 18h 12m

- LSTM + ln, phys v9 dataset
    - seplen9, lin-lr005-hd64-dsfrac1-bs1024-seplen9 frac=1, bs=1024, hd=32, nl=1, M5 Mac
        - 1 epoch took train: 353.87s, test: (on 1 eps.) 106.17s
        - 53 epochs took 6h 24m
        - 168 epochs took 20h 31m

    - hd 64
        - 1 epoch times: train: 357.64s, test: (on 1 eps.) 86.43s
        - 112 epochs took 14h 4m

    - hd 64, bs = 128
        - 1 epoch : times: train: 395.48s, test: (on 1 eps.) 91.36s
        - 84 epochs - 11h 23m

    - hd 32, bs = 4096
        - 1 epoch: times: train: 361.14s, test: (on 1 eps.) 99.23s
        - 9 ep take 1h 8m

    - hd 32, bs = 2048
        - 1 epoch: times: train: 388.89s, test: (on 1 eps.) 97.16s

    - hd 128, bs = 1024
        - 1 epoch - train: 381.64s, test: (on 1 eps.) 91.19s

    - hd 128, nl=2, bs = 1024:
        - 1 epoch - times: train: 412.70s, test: (on 1 eps.) 95.99s

- LSTM + ln, phys v11 dataset,
    M5 Mac
    - dataset_first_rows_frac     = 0.47
        - train: 192.70s, test: (on 1 eps.) 45.82s - 3.2m train, 45s tests, 214 epochs took 13h 48m
    - dataset_first_rows_frac     = 1, running in parallel (so times are higher)
        - seplen=3 : train: 196.91s, test: (on 1 eps.) 46.59s - 3.2m, 46s
            - 297 ep took 22h 50m
        - seplen=6 : 
            - numworkers = 0
                - train: 328.01s, test: (on 1 eps.) 82.54s - 5.46m, 82s
                - 199ep took 1d 0h 57m
            - numworkers = 6
                - train: 146.37s, test: (on 1 eps.) 54.90s - 2.4m, 54s
        - seplen=9 : train: 479.92s, test: (on 1 eps.) 110.96s - 7.9m, 1.8m
            - 147 epochs took 1d1h38m
        - seplen=12 : train: 607.90s, test: (on 1 eps.) 140.71s = train 10.1m, test 2.3m
            - 1235 epoch took 1d5h12m
        - seplen=20 : train: 981.30s, test: (on 1 eps.) 264.00s = train 16m, test 4.4
            - 100 epochs took 1d7h47m

    Hyperion 5:
        - seplen=6 :
        - numworkers = 6:
            - no norm layer -  lr005-hd128-nl2-dsfrac1-bs1024-seplen6-wd001 - train 95s, test 82s

            - NrPongPhysLSTMProjLinLN - 1 epoch - 125s - train 96s, test 29s
- LSTM + BN, phys v14 dataset, 5M samples
    Hyperion 5:
        - 1 epoch took: times: - 8m 35s - train: 408.51s, test: (on 1 eps.) 103.97s - train 6.8m, test 1m 40s, possibly running in parallel with other training
- LSTM + BN, phys v15 dataset, 7M samples
    Hyperion 5:
        - 1 epoch took: 11m, times: train: 521.14s, test: (on 1 eps.) 135.31s
- LSTM + BN, phys v15 dataset, 7M samples
    Hyperion 5: CPU only
        - 1 epoch took: 55m35s, times: train: 2703.34s, test: (on 1 eps.) 631.28s

- LSTM + BN, attn, phys v15 dataset, 7M samples
        - 1 epoch took 22m 36s, but other parallel trainings were running too

- LSTM + BN, Bidir, phys v15 dataset, 7M samples
        - 1 epoch took 16m 59s, but other parallel trainings were running too

- v16 dataset:
    - LSTM Lin + BN
    - LSTM Lin + BN Bidir
    - LSTM Lin + BN Attn

- v17:
    - 5 parallel runs
        - 1 epoch: 29m, when 5 parallel trainings are running
        - 91 epochs took: 1d 21h 12m
        - stability loss term enabled: 1 epoch 1h3m
    - 4 parallel runs
        - 1 epoch - 22m 51s
        - stability loss term enabled on ball pos only: 1 epoch 51m
    - 2 parallel runs - 
        - stability loss term loss
            - 1 epoch - 17m-18m


# startup time
- NrPongBallModelV4_5L_ReLU_Tanh, batch_size = 10240, Balanced_dataset_len=801_412, num workers = 8, 
    - max features = 1024, 3_165_191 params:
        - 1m 40s         

# loss stats

loss stats w.r.t. model hyperparams:
- lstm_hidden_dimensions = 32,              train + test: 2e-4, 1e-4: not enough for bouncing
- lstm_hidden_dimensions = 64,              train + test: 1e-4, 1e-4: not enough for bouncing
- lstm_hidden_dimensions = 128, 68k params, train + test: 3e-5, 2e-5: enough for bouncing!
- lstm_hidden_dimensions = 100, 43k params, train + test: 0.00000929, 0.00000875: both x and y bouncing


# training history:

## x and bounced_01:
    SGD:
            - 7/7 (elapsed: 15.6s):	train_loss = 0.00885671,	test_loss = 0.00882904
        LR=0.75:
            - 7/7 (elapsed: 15.6s):	train_loss = 0.00885998,	test_loss = 0.00882574
        LR=0.1:
            - 7/7 (elapsed: 16.0s):	train_loss = 0.02484080,	test_loss = 0.02384886

    AdamW:LR=0.5            
        LR=1e-3:
           7/7 (elapsed: 15.3s):	train_loss = 0.00892357,	test_loss = 0.00888772

## x and y:
    SGD:
        LR=0.5:
            7/7 (elapsed: 13.1s):	train_loss = 0.02945926,	test_loss = 0.02826163
        LR=0.25:
            6/7 (elapsed: 13.0s):	train_loss = 0.03242779,	test_loss = 0.03027601


## x and y after fix:
        LR=0.5            
            7/7 (elapsed: 12.9s):	train_loss = 0.00002698,	test_loss = 0.00002255

## 20 epochs:
        LR=0.5
            20/30 (elapsed: 13.1s):	train_loss = 0.00001190,	test_loss = 0.00001125

## 30 epochs:
        LR=0.5
            30/30 (elapsed: 13.3s):	train_loss = 0.00000929,	test_loss = 0.00000875

