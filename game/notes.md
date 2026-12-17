# pix samples export stats:
## Windows (?)
- Saved 100_000 pix samples, 2112s since start, so around 35m; it was visibly slowed down because of parsing all previous files and finding highest number
## Linux:
- 1M samples took 44M, GameMode.RANDOMIZE and RenderingMode.GRADIENT
- 2M samples took 97M, GameMode.RANDOMIZE and RenderingMode.BLACK_AND_WHITE, running in parallel with 4 other sampling processes(3 pix, one phys)
- 2M samples took 97M, GameMode.RANDOMIZE_NEAR_EDGES and RenderingMode.BLACK_AND_WHITE, running in parallel with 4 other sampling processes(3 pix, one phys)
- 17.12. 2026 - 2M samples - grad - Saved 2_001_000 samples, 0d, 1h, 29m, 12s since start, filenames: dataset/pix/randomized_grad/samples.csv dataset/pix/randomized_grad/screenshots/2001000.png , scores: left 0, right: 0, paddle collided: 0, paddle lost: 0, reset count: 2001001, paddle mode stats: {}, mean frames between restarts: 0, mean paddle speed: 0.00
- 17.12. 2026 - 500k samples - grad near edges - Saved 502_000 samples, 0d, 0h, 21m, 49s since start, filenames: dataset/pix/randomized_near_edges_grad/samples.csv dataset/pix/randomized_near_edges_grad/screenshots/502000.png , scores: left 0, right: 0, paddle collided: 0, paddle lost: 0, reset count: 502001, paddle mode stats: {}, mean frames between restarts: 0, mean paddle speed: 0.00

# phys samples export stats:
- 20.9.2026: Saved 2_000_000 samples, 0d, 9h, 29m, 40s since start, filenames:   dataset/phys/samples.csv
- 21.9.2026: with 600fps and VSCode minimized & running on built in Mac display (which speeds up a lot): Saved 2_629_000 samples, 0d, 2h, 8m, 11s since start, filenames:   dataset/phys/samples.csv, scores: left 13103, right: 13127, paddle collided: 29704, paddle lost: 26230
- 24.9.2026: 60FPS - Saved 2_606_000 samples, 0d, 12h, 39m, 26s since start, scores: left 13131, right: 13431, paddle collided: 29283, paddle lost: 26562, reset count: 26747
- 15.10.2026: 600 FPS: Saved 5_428_000 samples, 0d, 11h, 28m, 2s since start, filenames:   dataset/phys/samples.csv, scores: left 30391, right: 30341, paddle collided: 124539, paddle lost: 60732, reset count: 60733
- 29.10.2026 600 FPS: v13 dataset, Linux: Saved 4_122_000 samples, 0d, 1h, 12m, 33s since start, filenames:   dataset/phys/samples.csv, scores: left 23207, right: 23284, paddle collided: 93366, paddle lost: 46491, reset count: 46492
- 3.11.2026: 600 FPS, v14 datasetm Linux, without debugger attached: Saved 5_005_000 samples, 0d, 1h, 27m, 32s since start, filenames:   dataset/phys/samples.csv, scores: left 28662, right: 28425, paddle collided: 113331, paddle lost: 57087, reset count: 57088, paddle mode stats: {'none': 5083421, 'ai': 2397617, 'random': 2528962}
- 6.11.2026: 5000FPS, v15  Saved 7_002_000 samples, 0d, 0h, 30m, 9s since start, filenames:   dataset/phys/samples.csv, scores: left 39667, right: 40578, paddle collided: 158765, paddle lost: 80245, reset count: 80246, paddle mode stats: {'none': 6928096, 'ai': 3326802, 'random': 3749102}, mean frames between restarts: 87
- 7.11.2026: 5000 FPS, v16, Saved 7_148_000 samples, 0d, 1h, 39m, 30s since start, filenames:   dataset/phys/samples.csv, scores: left 42315, right: 42151, paddle collided: 156160, paddle lost: 84466, reset count: 84467, paddle mode stats: {'updown': 4851256, 'ai': 2461643, 'none': 4584255, 'random': 2398846}, mean frames between restarts: 84
- 8.11. 2026, 5000 FPS, v17, Saved 7_009_000 samples, 0d, 0h, 40m, 29s since start, filenames:   dataset/phys/samples.csv, scores: left 40195, right: 40639, paddle collided: 154443, paddle lost: 80834, reset count: 80835, paddle mode stats: {'PaddleMode.NONE': 3331305, 'PaddleMode.RANDOM': 3568969, 'PaddleMode.AI': 3606211, 'PaddleMode.UPDOWN': 3511515}, mean frames between restarts: 86, generated in parallel running trainings
- 17.11. 2026, 5000 FPS, v18, Saved 7_002_000 samples, 0d, 0h, 44m, 19s since start, filenames:   dataset/phys/samples.csv, scores: left 29870, right: 31385, paddle collided: 148996, paddle lost: 61255, reset count: 61256, paddle mode stats: {'PaddleMode.RANDOM': 3497377, 'PaddleMode.NONE': 3258860, 'PaddleMode.UPDOWN': 3607328, 'PaddleMode.AI': 3640435}, mean frames between restarts: 114, mean paddle speed: 9.38
- 1.12. 20266, 5000 FPS, v19, Saved 20_054_000 samples, 0d, 2h, 16m, 50s since start, filenames:   dataset/phys/samples.csv, scores: left 89323, right: 88565, paddle collided: 427662, paddle lost: 177888, reset count: 177889, paddle mode stats: {'PaddleMode.RANDOM': 10426175, 'PaddleMode.AI': 9897139, 'PaddleMode.UPDOWN': 9973881, 'PaddleMode.NONE': 9810805}, mean frames between restarts: 112, mean paddle speed: 9.38

## Linux vs Windows
### Linux: 
- 10M samples took 33m, only phys/ball samples were generated, with BLACK_AND_WHITE rendering
- 12M samples took 48m, in parallel with 4 pix sampling processes
### Windows: 
- 10M samples took 50m