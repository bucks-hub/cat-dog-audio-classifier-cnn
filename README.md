# Cat & Dog Audio Classifier (CNN)

## Description
A deep learning pipeline that classifies audio recordings as cat or dog sounds using a 1D Convolutional Neural Network. Includes a full data utility module for loading, normalising, augmenting, and batching `.wav` audio files, plus a Jupyter notebook with the complete Conv2D model training workflow.

## How It Works
1. Loads `.wav` files from the dataset directory and concatenates them per class
2. Normalises each class audio signal (zero-mean, unit variance)
3. Slices audio into fixed-length trunks (default 1 second = 16000 samples)
4. Optionally augments each sample by mixing in random same-class audio
5. Yields batches via a generator for efficient training
6. Conv2D model trained on spectral features of the audio segments

## Installation
```bash
git clone https://github.com/bucks-hub/cat-dog-audio-classifier-cnn
cd cat-dog-audio-classifier-cnn
pip install -r requirements.txt
```

## Dataset
This project uses the **Kaggle Cats and Dogs Audio** dataset. See `Link to the Dataset.txt` for the source URL. Download and extract it, then update the path constants in `utils.py`:

```python
ROOT_DIR = 'path/to/cats_dogs/'
CSV_PATH = 'path/to/train_test_split.csv'
```

A sample `train_test_split.csv` is included in this repo showing the expected format.

## Usage
```python
# Use the utility functions directly:
from utils import load_dataset, dataset_gen
import pandas as pd

df = pd.read_csv('train_test_split.csv')
dataset = load_dataset(df)

# Create a training batch generator
gen = dataset_gen(is_train=True, batch_shape=(20, 16000), sample_augmentation=1)
X_batch, y_batch = next(gen)
```

Or open the full training notebook:
```bash
jupyter notebook cat-dog-audio-classify-conv2d.ipynb
```

## Files
- `utils.py` — Data utility module: loading, normalisation, augmentation, batch generation
- `cat-dog-audio-classify-conv2d.ipynb` — Full model training notebook (Conv2D architecture)
- `train_test_split.csv` — Train/test split file mapping wav filenames to splits
- `Link to the Dataset.txt` — Dataset download reference

## Key Functions in `utils.py`
| Function | Description |
|---|---|
| `read_wav_files(wav_files)` | Load a list of `.wav` paths into numpy arrays |
| `get_trunk(_X, idx, sample_len)` | Extract a fixed-length slice from a signal |
| `get_augmented_trunk(...)` | Trunk + optional same-class audio mixing |
| `dataset_gen(...)` | Generator yielding `(X_batch, y_batch)` tuples |
| `load_dataset(dataframe)` | Load and normalise all 4 splits into a dict |

## Requirements
- Python 3.7+
- numpy
- pandas
- scipy
- matplotlib
- tensorflow / keras
- jupyter (for notebook)

## Notes
- `utils.py` is independently reusable for any audio classification pipeline
- Minor note: line 74 uses `len(X_cat)` twice in `max()` — intended as `max(len(X_cat), len(X_dog))` for correctness on imbalanced datasets
- Audio is normalised per class using training statistics only (no data leakage)

## License
MIT License
