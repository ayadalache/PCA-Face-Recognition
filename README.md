# Face Recognition with Manual PCA (Eigenfaces)

A from-scratch implementation of the classic **Eigenfaces** algorithm for face
recognition on the ORL (AT&T) face dataset — PCA is implemented manually with NumPy
(no `sklearn.decomposition.PCA`), then compared against k-NN and SVM classifiers, and
served through a small Gradio demo.

## Highlights

- Manual PCA using the covariance-trick for the `pixels >> samples` regime
- Person-stratified, shuffled train/test/validation split (60/20/20)
- Eigenface and 2D embedding visualizations
- Image reconstruction at different numbers of components
- k-NN vs. SVM classification comparison
- Nearest-neighbor recognition with an auto-calibrated rejection threshold for unknown faces
- Interactive Gradio web demo

## Demo

<!-- Add a screenshot or GIF of the Gradio app here, e.g.: -->
<!-- ![demo](assets/demo.png) -->

## Project structure

```
.
├── notebooks/
│   └── PCA_Face_Recognition.ipynb   # main notebook: EDA, PCA, training, demo
├── data/                            # dataset goes here (not tracked by git, see below)
├── models/                          # saved model artifacts (face_model.pkl)
├── assets/                          # images/screenshots used in this README
├── requirements.txt
└── README.md
```

## Dataset

This project uses the [ORL / AT&T Database of Faces](https://cam-orl.co.uk/facedatabase.html):
40 people, 10 grayscale images each (92×112 px), with variation in lighting, facial
expression, and pose.

The `data/` folder is expected to look like:

```
data/
├── s1/
│   ├── 1.pgm
│   └── ...
├── s2/
│   └── ...
└── ...
```

The raw dataset is **not committed to this repository** (see `.gitignore`) to keep the
repo lightweight. To reproduce the results:

1. Download the dataset from the link above (or your own face dataset in the same
   folder layout).
2. Extract it into `data/` at the project root.

## Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook notebooks/PCA_Face_Recognition.ipynb
```

Run all cells top to bottom. The last section launches a local Gradio demo where you
can upload a face image and see the predicted identity (or "Unknown Person" if it's too
far from every known face in PCA space).

## Results

| Model | Test accuracy |
|-------|---------------|
| k-NN (k=3) | *fill in after running* |
| SVM (linear) | *fill in after running* |

*(Fill this table in with your actual numbers after running the notebook — it's the
first thing recruiters look at.)*

## License

This project is released under the [MIT License](LICENSE). The ORL face dataset has
its own usage terms — see the link above.
