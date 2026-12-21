# model history:    
## best models so far:
### phys:   
- "models/phys/nr-pong-physics_ep130_LSTMLinBNBidir_lr001_hd128_nl3_bs8192_sl10_dsfr1_gcn1.0_drp0.1_20.12_2026_10_16_loss_tr_6.425435e-04_tst_5.680417e-04.pth_20.12_2026_10_17_.pth"
  
### pix:
- "models/pix/nr-pong-pix_PixelShuffler_64_lr001_hd96_bs8_dsfrac1.0,0.5_ogds_nb3_20.12_2026_13_56_epoch_40_loss_tr_5.649908e-03_tst_5.426513e-03.pth_20.12_2026_16_10_.pth"

## older good models:
### pix:
- "pix/models/nr-pong-pix_PixelShuffler_64_lr001_hd96_bs8_dsfrac1.0,0.5_ogds_nb3_20.12_2026_13_56_epoch_40_loss_tr_5.649908e-03_tst_5.426513e-03.pth_20.12_2026_16_10_.pth" 
- "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_15_28_.pth"
- "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_16_37_.pth" 
- "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_16_22_.pth"
- "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_18.12_2026_15_28_.pth" 
- "pix/models/grad-dsv4-shuffler-hc64-relu-tanh-fracs-1-0.5_model__31.07_2026_04_03_.pth"

### phys:
- "phys/models/nr-pong-physics-v13_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen14__model__02.11_2026_08_08_epoch_66_loss_tr_3.401572e-04_tst_3.491572e-04.pth"
- "phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs8192__model__30.10_2026_08_13_epoch_71_loss_tr_3.418375e-04_tst_3.526615e-04.pth"

## models used/tested so far:
### phys:

v14 dataset model:
    seplen10:
        - bs8192 
            - BN hd128, nl3 LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1 
                - models/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___04.11_2026_08_35_epoch_66_loss_tr_3.102163e-04_tst_3.064492e-04.pth
                - checkpoints/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___04.11_2026_08_35_epoch_66_loss_tr_3.102163e-04_tst_3.064492e-04.pth
                - best so far overall, score 97%
            - BN, hd64, nl3, seplen 10 - LSTMLinBN_lr005_hd64_nl3_bs8192_seplen10_dsfrac1
                - models/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd64_nl3_dsfrac1_bs8192_seplen10___04.11_2026_08_28_epoch_56_loss_tr_4.847093e-04_tst_4.884286e-04.pth
			    - checkpoints/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd64_nl3_dsfrac1_bs8192_seplen10___04.11_2026_08_28_epoch_56_loss_tr_4.847093e-04_tst_4.884286e-04.pth
                - 90% score
            - BN, HD64, NL2 - LSTMLinBN_lr005_hd64_nl2_bs8192_seplen10_dsfrac1  train_physics3.ipynb
                -checkpoints/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd64_nl2_dsfrac1_bs8192_seplen10___04.11_2026_07_51_epoch_51_loss_tr_6.101643e-04_tst_5.649296e-04.pth
			    - models/nr-pong-physics-v14_NrPongPhysLSTMLinBN_lr0.005_hd64_nl2_dsfrac1_bs8192_seplen10___04.11_2026_07_51_epoch_51_loss_tr_6.101643e-04_tst_5.649296e-04.pth
                - 87% SCORE

v 15 dataset model:
    seplen10:
        - BS8192:
            - BN hd128, nl3, seplen 10, nogcn - `LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_nogcn`
                - epoch 111
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___07.11_2026_10_22_epoch_111_loss_tr_2.177745e-04_tst_2.364038e-04.pth`
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___07.11_2026_10_22_epoch_111_loss_tr_2.177745e-04_tst_2.364038e-04.pth`
                    - SCORE: 95% overall pretty good, but linear movement is sometimes broken and ball sometimes jumps
                - epoch 143
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___07.11_2026_20_06_epoch_141_loss_tr_2.102776e-04_tst_2.316246e-04.pth`
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___07.11_2026_20_06_epoch_141_loss_tr_2.102776e-04_tst_2.316246e-04.pth`
                    - OVERFITTING?  SCORE: 80 % seems like when paddle start to move, linear movement is broken
            - with grad clipping - BN hd128, nl3, seplen 10 - `LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`
                - epoch 141
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_09_46_epoch_161_loss_tr_2.130597e-04_tst_2.327503e-04.pth`
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_09_46_epoch_161_loss_tr_2.130597e-04_tst_2.327503e-04.pth`
                    - one of the best behaviors
                    - SCORE: 97%
            - with grad clipping, bidir - `LSTMLinBNBidir_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`
                - epoch 126
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_19_40_epoch_126_loss_tr_1.940434e-04_tst_2.094638e-04.pth`
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_19_40_epoch_126_loss_tr_1.940434e-04_tst_2.094638e-04.pth`
                    - SCORE: 99% - best so far, almost without problems!
                - epoch 191
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___09.11_2026_07_56_epoch_191_loss_tr_1.881986e-04_tst_2.043770e-04.pth`                    
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___09.11_2026_07_56_epoch_191_loss_tr_1.881986e-04_tst_2.043770e-04.pth`
                    - SCORE: 99.5% - linear movement almost perfect, CD good, but right paddle movement still throws the ball off 
            - with attn and grad clipping - `LSTMLinBNAttn_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`
                - epoch 111
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_19_25_epoch_111_loss_tr_2.226565e-04_tst_2.447037e-04.pth`
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___08.11_2026_19_25_epoch_111_loss_tr_2.226565e-04_tst_2.447037e-04.pth`
                    - SCORE: seems somehow worse, 85% now
                - epoch 176
                    - `checkpoints/nr-pong-physics-v15_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___09.11_2026_07_42_epoch_176_loss_tr_2.152516e-04_tst_2.394056e-04.pth`
                    - `models/nr-pong-physics-v15_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___09.11_2026_07_42_epoch_176_loss_tr_2.152516e-04_tst_2.394056e-04.pth`
                    - SCORE: 87% - bit better, but moving the right paddle still throws ball movement off      




- v16 dataset:
    - seplen 10:
        - BS8192:
            - with grad clipping - BN hd128, nl3, seplen 10 - `LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0` - train_physics.ipynb
                - 121 ep, Loss: train, test: 0.0001882, 0.0001896
                    - `checkpoints/nr-pong-physics-v16_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_07_30_epoch_121_loss_tr_1.881530e-04_tst_1.895949e-04.pth`
                    - `models/nr-pong-physics-v16_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_07_30_epoch_121_loss_tr_1.881530e-04_tst_1.895949e-04.pth`
                    - CONCLUSION: if I move with the right paddle quickly, the ball is tied to it and goes crazy, CD correct, small movement of paddle does not trigger ball going crazy that much
                    - SCORE: 60%
            - with grad clipping, bidir - `LSTMLinBNBidir_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0` - train_physics_2.ipynb
                - 121 ep, Loss: train, test: 0.0001607, 0.0001639
                    - `checkpoints/nr-pong-physics-v16_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_07_15_epoch_121_loss_tr_1.607196e-04_tst_1.639058e-04.pth`
                    - `models/nr-pong-physics-v16_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_07_15_epoch_121_loss_tr_1.607196e-04_tst_1.639058e-04.pth`
                    - screenshots:
                        - paddle moving too fast (outside of what the DS has) ![[Pasted image 20261111190106.png|215]]
                    - CONCLUSION: 
                        - when paddles static, linear movement is pretty good except for some hurdles
                        - when left paddle moves, performance is ok, linear movement still pretty static
                        - CD good
                        - when both paddles follow, linear movement pretty good
                        - left paddle follow, right paddle player: pretty good
                    - SCORE: 95%
            - with grad clipping, attn - `LSTMLinBNAttn_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`- train_physics_3.ipynb
                - Loss: train, test: 0.0001719, 0.0001769
                    - `checkpoints/nr-pong-physics-v16_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_08_33_epoch_126_loss_tr_1.719080e-04_tst_1.769477e-04.pth`
                    - `models/nr-pong-physics-v16_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___11.11_2026_08_33_epoch_126_loss_tr_1.719080e-04_tst_1.769477e-04.pth`
                    - screenshots:
                    - CONCLUSION:
                        - left paddle follow, right paddle player: some problems, not as good as bidir
                        - both paddles follow: worse then bidir
                        - CD good
                        - left paddle only moves: still artifacts
                        - both paddles static: good, but not great
                    - SCORE: 70%

    
v17 dataset:
    - seplen
    - order from best to worst
        - BEST - with grad clipping, bidir + attn - `LSTMLinBNAttn_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`- train_physics_4.ipynb
            - Loss: train, test: 0.0001901, 0.0002151
            - `checkpoints/nr-pong-physics-v17_NrPongPhysLSTMLinBNBidirAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_48_epoch_126_loss_tr_1.901020e-04_tst_2.151092e-04.pth`
            - `models/nr-pong-physics-v17_NrPongPhysLSTMLinBNBidirAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_48_epoch_126_loss_tr_1.901020e-04_tst_2.151092e-04.pth`
            - CONCLUSIONS:
                - left paddle follow, right paddle player 
                - CD looks correct,  linear movement correct
                - fast moving player paddle: still some artefacts
                - both paddles follow: excellent
                - both paddles static: some weirdness now and then, but overall ok-ish
                - left paddle static, right follow: ok
            - SCORE: 92%
        - with grad clipping, bidir - `LSTMLinBNBidir_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0` - train_physics_2.ipynb
            - Loss: train, test: 0.0001974, 0.0002162
                - `checkpoints/nr-pong-physics-v17_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_52_epoch_126_loss_tr_1.973968e-04_tst_2.162441e-04.pth`
                - `models/nr-pong-physics-v17_NrPongPhysLSTMLinBNBidir_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_52_epoch_126_loss_tr_1.973968e-04_tst_2.162441e-04.pth`
            - conclusions:
                - left paddle follow, right paddle player - serviceable, but not as good as BidirAttn
                - CD - correct
                - both paddle follow: pretty good, but linear movement still bit worse than BidirAttn
                - fast moving player paddle - ball goes crazy
                - both paddles static - ok
                - left paddle static - right follow - ok
            - SCORE: 90%
        - with grad clipping, attn - `LSTMLinBNAttn_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0`- train_physics_3.ipynb
            - Loss: train, test: 0.0002102, 0.0002425
                - `checkpoints/nr-pong-physics-v17_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_09_02_epoch_126_loss_tr_2.102302e-04_tst_2.424737e-04.pth`
                - `models/nr-pong-physics-v17_NrPongPhysLSTMLinBNAttn_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_09_02_epoch_126_loss_tr_2.102302e-04_tst_2.424737e-04.pth`
            - CONCLUSION
                - left follow, right player - linear movement much worse (cause of missing bidir), ball sometimes spirals
                - CD - sometimes broken, where the ball is supposed to bump, sometimes spirals
                - both paddles follow - ok ish, but not as good
                - fast moving player - borked 
                - both static - pretty bad
                - left static, right follow - okish
            - SCORE: 60%
        - with grad clipping - BN hd128, nl3, seplen 10 - `LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0` - train_physics.ipynb
            - Loss: train, test: 0.0002180, 0.0002467
                - `checkpoints/nr-pong-physics-v17_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_59_epoch_126_loss_tr_2.179828e-04_tst_2.467065e-04.pth`
                - `models/nr-pong-physics-v17_NrPongPhysLSTMLinBN_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_59_epoch_126_loss_tr_2.179828e-04_tst_2.467065e-04.pth`
            - SCREENSHOTS
                - double follow ![[Pasted image 20261114124816.png|147]]
            - CONCLUSION - gonna test just double follow - okish, but not great
        - with grad clipping, no act - BN hd128, nl3, seplen 10 - `LSTMLinBN_lr005_hd128_nl3_bs8192_seplen10_dsfrac1_gcn5.0` - train_physics_5.ipynb
            - Loss: train, test: 0.0002295, 0.0002569
                - `checkpoints/nr-pong-physics-v17_NrPongPhysLSTMLinBNNoAct_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_37_epoch_126_loss_tr_2.294825e-04_tst_2.569177e-04.pth`
                - `models/nr-pong-physics-v17_NrPongPhysLSTMLinBNNoAct_lr0.005_hd128_nl3_dsfrac1_bs8192_seplen10___14.11_2026_08_37_epoch_126_loss_tr_2.294825e-04_tst_2.569177e-04.pth`
            - gonna test just double follow
                - CONCLUSION - gonna test just double follow - okish, but not great, bit worse than LSTMLinBN
                
		
            

v13 dataset model:
    seplen6:
        - bs1024
            - good performer: phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs1024__model__30.10_2026_07_54_epoch_71_loss_tr_3.569766e-04_tst_3.629749e-04.
            pth
        - bs 8192:
            - best performer: phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs8192__model__30.10_2026_08_13_epoch_71_loss_tr_3.418375e-04_tst_3.526615e-04.pth
        - bs128:
            - bad performer: phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs128__model__30.10_2026_08_05_epoch_51_loss_tr_1.497002e-03_tst_1.688980e-03.pth"
        - bs 64:
            - bad performer: phys/models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs64__model__30.10_2026_07_17_epoch_36_loss_tr_3.150801e-03_tst_2.886658e-03.pth
    - seplen 10:
        - bs 4096
            - bad performer: models/nr-pong-physics-v13_NrPongPhysLSTMProjLinLN_lr0.005_hd64_nl3_dsfrac1_bs4096__model__30.10_2026_07_16_epoch_41_loss_tr_7.313095e-04_tst_1.137803e-03.pth


v11 dataset models:
    seplen 3
    - "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__18.10_2026_18_33_epoch_66_loss_tr_4.699239e-04_tst_4.115341e-04.pth"
        - not great performance

    seplen 6
    - "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__19.10_2026_10_44_epoch_196_loss_tr_3.242921e-04_tst_3.450629e-04.pth"
        - CD great, bounces great, linear movement ok in 70%, less teleporting around then in seplen 9
        - BEST
    - model with RMS:
        "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinRMS_lr0.005_hd128_nl2_dsfrac1_bs1024__model__27.10_2026_11_19_epoch_161_loss_tr_3.257460e-04_tst_3.375817e-04.pth"
        TEST: bounces mostly correct, but linear movement not great
    - older models:
        - phys/models/nr-pong-physics-v11_NrPongPhysLSTMProjLinLN_lr0.005_hd128_nl3_dsfrac1_bs1024__model__27.10_2026_19_43_epoch_186_loss_tr_2.270225e-04_tst_2.615333e-04.pth
        - phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__19.10_2026_10_44_epoch_196_loss_tr_3.242921e-04_tst_3.450629e-04.pth

    seplen 9:
    - "models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__19.10_2026_11_36_epoch_146_loss_tr_3.272808e-04_tst_3.517016e-04.pth"
        - weird jumps sometimes during CD, bounces ok, linear movement ok in 70%, ball sometimes teleports around

    seplen 12
    - "models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__19.10_2026_14_38_epoch_131_loss_tr_3.086000e-04_tst_3.328876e-04.pth"
        - CD ok, but linear movement sometimes goes sideways

    seplen 20
    - "models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__20.10_2026_09_07_epoch_141_loss_tr_3.124961e-04_tst_3.510349e-04.pth"
        - CD ok, but sometimes goes in spirals during bounces

- "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl3_dsfrac1_bs1024__model__20.10_2026_13_09_epoch_126_loss_tr_2.645767e-04_tst_2.881293e-04.pth" 
- "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd64_nl3_dsfrac1_bs1024__model__20.10_2026_13_13_epoch_136_loss_tr_2.986226e-04_tst_3.197011e-04.pth"
- "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__19.10_2026_14_38_epoch_131_loss_tr_3.086000e-04_tst_3.328876e-04.pth"
- "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac1_bs1024__model__18.10_2026_18_33_epoch_66_loss_tr_4.699239e-04_tst_4.115341e-04.pth"
- "phys/models/nr-pong-physics-v11_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac0.47_bs1024__model__18.10_2026_09_37_epoch_211_loss_tr_3.121015e-04_tst_3.894946e-04.pth"

dataset v10:

- "phys/models/nr-pong-physics-v10_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac0.47_bs1024__model__16.10_2026_08_36_epoch_151_loss_tr_2.716807e-04_tst_3.283204e-04.pth" 
- "phys/models/nr-pong-physics-v10_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac0.47_bs1024__model__16.10_2026_07_56_epoch_146_loss_tr_2.721233e-04_tst_3.283104e-04.pth" 
- "phys/models/nr-pong-physics-v10_NrPongPhysLSTMLinLN_lr0.005_hd128_nl2_dsfrac0.47_bs1024__model__15.10_2026_12_46_epoch_31_loss_tr_1.189053e-03_tst_9.793187e-04.pth" 

dataset v7:

- "phys/models/nr-pong-physics-v7_NrPongPhysLSTMLin_lr0.005_hd32_nl1_dsfrac1_bs1024__model__27.09_2026_07_23_epoch_176_loss_tr_7.781394e-04_tst_8.003321e-04.pth"
- "phys/models/nr-pong-physics-v7_NrPongPhysLSTMLin_lr0.005_hd32_nl1_dsfrac1_bs128__model__26.09_2026_09_05_epoch_186_loss_tr_8.419177e-04_tst_8.644052e-04.pth
- "phys/models/nr-pong-physics-v7_NrPongPhysLSTMLin_lr0.005_hd32_nl1_dsfrac1_bs128__model__25.09_2026_16_31_epoch_61_loss_tr_1.286630e-03_tst_1.197696e-03.pth 
- "phys/models/phys_model__23.09_2026_19_25_epoch_91.pth" 
- "phys/models/nr-pong-physics-v7_NrPongPhysLSTMLin_lr0.005_hd32_nl1_dsfrac1_bs128__model__25.09_2026_07_52_epoch_241_loss_tr_8.911431e-04_tst_9.267912e-04.pth" 
- "phys/models/nr-pong-physics-v7_NrPongPhysLSTMLin_lr0.005_hd32_nl1_dsfrac1_bs128__model__24.09_2026_19_45_epoch_116_loss_tr_9.500552e-04_tst_9.726303e-04.pth" 
- "phys/models/phys_model__24.09_2026_07_39_epoch_216.pth" 
- "phys/models/phys_model__23.09_2026_18_54_epoch_86.pth" 
- "phys/models/phys_model__23.09_2026_08_22_epoch_236.pth"
- "phys/models/phys_model__22.09_2026_08_17_epoch_251.pth"
- "phys/models/phys_model__18.09_2026_08_10_epoch_186.pth" 
- "phys/models/phys_model__17.09_2026_08_09_epoch_231.pth" 
- "phys/models/phys_model__16.09_2026_20_33_epoch_76.pth" 
- "phys/models/phys_model__16.09_2026_19_57_epoch_21.pth" 
- "phys/models/phys_model__16.09_2026_19_47_epoch_6.pth" 
- "phys/models/phys_model__16.09_2026_19_22_epoch_111.pth" 
- "phys/models/phys_model__16.09_2026_08_42_epoch_1161.pth" 
- "phys/models/phys_model__10.08_2026_21_17_epoch_86.pth" 
- "phys/models/nr-pong-physics_model__10.08_2026_18_14_epoch_102.pth" 
- "../../models/nr_pong/nr-pong-physics_model__24.06_2026_18_42_epoch_1.pth"

### pix:
- "pix/models/bw-dsv4-shuffler-hc96-relu-tanh-fracs-1-0.5_model__30.07_2026_09_13_epoch_16_model__30.07_2026_09_28_.pth" 
- "pix/models/bw-dsv4-dcgan64-hc64-relu-tanh-fracs-1-0.9_model__28.07_2026_15_34_epoch_11_model__28.07_2026_15_38_.pth" 
- "pix/models/nr-pong-pix-grad-ds-v4_model__27.07_2026_09_16_.pth" 
- "pix/models/nr-pong-pix-grad-ds-v4_model__26.07_2026_17_04_epoch_8.pth"
- "pix/models/nr-pong-pix-grad-ds-v4_model__26.07_2026_13_14_epoch_20.pth" 
- "pix/models/nr-pong-pix-grad-ds-v4_model__26.07_2026_10_06_epoch_32.pth" 
- "pix/models/nr-pong-pix-color-grad-ds-v4-frac-1_model__24.07_2026_08_21_epoch_42.pth"
- "pix/models/nr-pong-pix-color-grad-ds-v3-frac-0.1_model__21.07_2026_18_27_epoch_100.pth"
- "pix/models/nr-pong-pix-gradient-later-ds-fraction-1_model__28.06_2026_09_49_epoch_10.pth" 
- "../../models/nr_pong/_model_hc8_05.06_2026_13_16__2_epochs.pth"
- "pix/checkpoints/pix_checkpoint_model__27.06_2026_15_02_.pth"