# Semantic Segmentation for Autonomous Driving: DeepLabV3 + MobileNetV2

[![tests](https://github.com/zaaynn123/Deeplabv3_mobilenetv2/actions/workflows/tests.yml/badge.svg)](https://github.com/zaaynn123/Deeplabv3_mobilenetv2/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zaaynn123/Deeplabv3_mobilenetv2/blob/master/DeeplabV3_MobileNetV2_Colab.ipynb)

Pixel-level scene understanding for an autonomous vehicle. A **DeepLabV3** network with a lightweight **MobileNetV2** backbone labels every pixel of a street image as one of 11 classes (road, sidewalk, car, person and more), trained with **Dice loss** on Cityscapes, reaching **75.8 % mean IoU** on the validation set.

MobileNetV2 keeps the model small and fast enough for embedded hardware, while DeepLabV3's atrous spatial pyramid pooling (ASPP) captures context at several scales.

## Dataset

[Cityscapes, 11 classes](https://huggingface.co/datasets/Arham-Imran/cityscape_11_classes) on the Hugging Face Hub: 2,975 training and 500 validation images at 2048 × 1024, downloaded automatically on first use.

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | road | 6 | sky |
| 1 | sidewalk | 7 | person |
| 2 | building | 8 | car |
| 3 | signboard | 9 | htv (truck, bus, train) |
| 4 | vegetation | 10 | cycle (bicycle, motorcycle) |
| 5 | terrain | | |

The dataset stores these as pixel values 1–11, with 0 for unlabelled pixels. The loader shifts them to 0–10, and unlabelled pixels are ignored by the loss and the metrics.

## Method

| | |
|---|---|
| Model | DeepLabV3, MobileNetV2 encoder pretrained on ImageNet ([segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)) |
| Loss | Dice loss (multiclass); optional Dice + cross-entropy with `--loss dice_ce` |
| Optimiser | AdamW, learning rate 1e-4 with cosine decay |
| Training input | Half resolution (1024 × 512), random scale 0.5–2×, 512 × 512 random crop, horizontal flip, colour jitter, blur |
| Evaluation input | Whole image at 1024 × 512, aspect ratio kept |
| Metrics | Mean IoU over classes and pixel accuracy, from a confusion matrix over the whole validation set |
| Mixed precision | Automatic on GPU |

## Results

Trained for 20 epochs on all 2,975 training images; evaluated on the 500 validation images at 1024 × 512.

| Metric | Validation |
|---|---|
| **Mean IoU** | **75.8 %** |
| Pixel accuracy | 93.5 % |

| Class | IoU | Class | IoU |
|---|---|---|---|
| road | 96.0 % | sky | 90.7 % |
| sidewalk | 72.9 % | person | 69.1 % |
| building | 87.4 % | car | 88.7 % |
| signboard | 48.2 % | htv | 70.1 % |
| vegetation | 87.6 % | cycle | 66.8 % |
| terrain | 55.7 % | | |

![Validation images, ground truth and predictions](docs/predictions.jpg)

Large, frequent classes such as road, car, building and sky are segmented accurately. Thin or rare objects are harder: signboards and poles cover few pixels and are often only partly found, and terrain is easily confused with vegetation and sidewalk.

![Training curves](docs/training_curves.png)

Training and validation loss fall together, so the model is not overfitting. Validation mIoU was still rising at epoch 20, so longer training would likely improve it further.

## Usage

### On Google Colab

Open the notebook with the badge above, select a GPU runtime and run all cells. It trains, evaluates, plots the training curves and shows predictions next to the ground truth. Checkpoints go to Google Drive, so training continues where it stopped if the session disconnects.

### Locally

Requires Python 3.10+ and, for training, a CUDA GPU.

```sh
pip install -r requirements.txt

python train.py --epochs 40                       # train; writes checkpoints/best.pth and last.pth
python train.py --epochs 40 --resume checkpoints/last.pth   # continue an interrupted run
python evaluate.py checkpoints/best.pth           # mIoU, pixel accuracy, per-class IoU
python predict.py checkpoints/best.pth street.jpg # writes colour mask and overlay to predictions/
```

`python train.py --help` lists all options, including `--train-limit` and `--val-limit` for a quick run on a subset.

Each epoch's losses and metrics are appended to `checkpoints/history.jsonl`.

## Project layout

```
deeplab/
  classes.py    class names, colours, label convention
  data.py       dataset wrapper, label conversion, augmentation
  model.py      model construction, checkpoint save and load
  engine.py     loss, training loop, evaluation loop
  metrics.py    confusion matrix, mIoU, pixel accuracy
train.py        training script
evaluate.py     evaluation script
predict.py      inference on your own images
tests/          CPU tests on synthetic images (pytest)
DeeplabV3_MobileNetV2_Colab.ipynb   Colab notebook
```

## Tests

The tests run on CPU with synthetic images, so they need no GPU and no dataset download:

```sh
pip install pytest
pytest
```

They check the label conversion, augmentation, metrics, checkpoint resume and a full train → resume → evaluate → predict run.

## Licence

[MIT](LICENSE). The dataset and the pretrained weights have their own terms; Cityscapes is licensed for non-commercial use.
