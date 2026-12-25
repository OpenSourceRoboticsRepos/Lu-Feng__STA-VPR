# CLAUDE.md

STA-VPR (Lu, Chen, Zhou, Song, RA-L 2021): visual place recognition. Mid-layer CNN features of an
image are split into 7 vertical strips, an adaptive DTW aligns the strips of two images (spatial
alignment, image distance), and LM-DTW aligns a 20-frame query sequence with the reference sequence
(temporal alignment). Python scripts, pretrained backbones only, no training.

## Files

- `STAVPRdemo.py`: main script: features -> distance matrix (`test.txt`) -> LM-DTW -> max F1 and PR curve.
- `STAVPRconfig.yaml`: image folders, ID ranges, tolerance, backbone, GRP+RA flag, single-image flag. Read
  from the working directory.
- `densenet.py`: DenseNet161 Places365, denseblock4 layer 10 relu1 (needs `densenet161_places365.pth.tar` in
  the working directory and a GPU). `vgg.py`: Keras VGG16 ImageNet, `block4_pool`.
- `STAVPR.py`: Numba CUDA kernels (`alignDistance`, `LMDTW`, `cosineDistance`, `RandomProject`).
  `STAVPR_nonumba.py`: the same in plain Python on the CPU, very slow.
- `temporal_align.py`, `spatial_align.py`: print the alignment of one sequence or of two images.

## Docker (added for the replication)

- `Dockerfile`: README versions on `tensorflow/tensorflow:1.10.0-gpu-py3` (Ubuntu 16.04, Python 3.5, CUDA 9.0).
- `docker/fetch_data.sh <data>`: the four datasets and the two backbones (1.34 GB), with checksums.
- `docker/run_demo.sh [small|all|baseline]`: runs the cells of Table IV; `docker/compare.py` has the paper's
  numbers and the allowed differences and prints `[demo] RESULT`.
- `docker/run_stavpr.py --dataset D --model M [--grp] [--variant noalign|vanilla] [--nonumba] [--gt identity]`:
  one run. `--device auto|gpu|cpu`: `auto` uses the CPU (Numba-compiled `STAVPR_nonumba.py`, CPU build of TensorFlow in
  `/opt/tensorflow-cpu`) when there is no GPU that CUDA 9.0 supports. It copies the scripts to a temporary directory and changes only the copy; see `patches()`.

```
docker/fetch_data.sh <data>
docker build -t osrr/lu-feng__sta-vpr:demo .
docker run --rm --gpus all -v <data>:/data osrr/lu-feng__sta-vpr:demo
```

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/lu-feng__sta-vpr:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/lu-feng__sta-vpr:demo osrr/lu-feng__sta-vpr:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).

## Things to know

- `STAVPRdemo.py` sets `CUDA_VISIBLE_DEVICES=1`: with one GPU it finds none.
- The ground truth in the code is "query i = reference i". Berlin A100 comes with a `GroundTruth.csv` that
  differs by up to 6 frames.
- The first and last `l/2` = 10 query frames are counted as correct without a check (the paper describes this, after checking the alignment) when the distance of the
  first and last sequence is below the threshold (`PRcurve_sequence`).
- `l`, `beta` (40 = 2 l) and the 7 strips are hard-coded in the kernels.
- `LMDTW_Process` has a race condition: every thread resets the shared `tempList` and searches its minimum. With
  3584 references (448 blocks) on a small GPU, late blocks erase the results of the finished ones and only the
  last references can match. `run_stavpr.py` repairs this in its copy (`--lmdtw fixed`, the default);
  `--lmdtw released` runs the kernel as published. With a few hundred references both give the same matches.
