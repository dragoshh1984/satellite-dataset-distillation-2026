# Image Classification Baseline

This repository is associated with the [MVEO 2026 Challenge](https://mveo.github.io/challenge.html).
More details about the challenge can be found on [Kaggle](https://www.kaggle.com/).

The repository implements the default **ViT-B/16** architecture using **ImageNet-pretrained weights**.

This code should be used to train the model on the distilled training dataset. It can also be used to generate the `submission.csv` file required for submission to Kaggle.

**Important:** For the challenge, the pretrained model and hyperparameters **must not be changed**.

## Dataset

The dataset can be downloaded from [Kaggle](https://www.kaggle.com/). It contains **10 classes**.

The directory structure is as follows:

* `train.csv` and `validation.csv` contain the columns `filename,label`.
* Images corresponding to these files are stored in the `train/` and `validation/` directories, respectively.
* `test.csv` contains the filenames of the test images, which are stored in the `test/` directory.
* `classes.json` defines the class-label mapping and label order.

## Installation and Usage

Install a compatible PyTorch/torchvision version for your CPU or CUDA environment, together with the required dependencies.

From the extracted repository directory, run:

```bash
python -m pip install -r requirements.txt

python baseline.py train --data . --output runs/vit
```

Set `--data` to the directory containing the input CSV files and image folders. Set `--output` to a writable directory, such as `/kaggle/working/vit`.

A GPU is recommended. The training script fine-tunes all model layers, selects the best checkpoint based on validation accuracy, and automatically generates:

### Generating Predictions from a Saved Checkpoint

To generate predictions using an existing checkpoint, run:

```bash
python baseline.py predict \
    --data . \
    --checkpoint runs/vit/best.pt \
    --output submission.csv
```

The resulting submission file must contain exactly two columns:

```text
filename,label
```

and one row for each test image.

Use the provided opaque class labels exactly as they appear in `classes.json`; **do not convert them to integers**. The prediction script preserves the order of `test.csv` and uses the label mapping stored with the checkpoint.

In addition to the predictions for the test images, the submission **must include one special row** indicating the number of images in the distilled training dataset.

The row must use the exact filename:

```text
__num_train_images__
```

The `label` field should contain an integer representing the number of training images used to train the model.

For example, if the distilled dataset contains 100 training images:

```csv
filename,label
__num_train_images__,100
test_image_0001.tif,class_00
test_image_0002.tif,class_09
test_image_0003.tif,class_01
...
```

The `__num_train_images__` row is used by the challenge evaluation system to determine the size of the distilled training dataset. It should therefore **not be omitted or renamed**.

**Top-performing teams will be required to submit their distilled training images for verification after the competition concludes.**
