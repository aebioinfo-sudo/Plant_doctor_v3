# The Plant Doctor

A web app that looks at a photo of a mango leaf and suggests one of 8 conditions: Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Powdery Mildew, Sooty Mould or Healthy.

Student project for an Applied Machine Learning course.

## How it works

1. You upload or take a photo.
2. The app cuts out the leaf and places it on a white background.
3. A convolutional neural network (CNN), trained from scratch, scores the 8 classes.
4. The app shows the most likely answer, or "Not sure" when the model cannot decide.

The background remover is a ready-made pretrained tool ([rembg](https://github.com/danielgatis/rembg), `u2netp` model).

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `leafprep.py` | Leaf cutout, used by both the app and the training notebook |
| `leaf_model.keras` | The trained CNN |
| `requirements.txt` | Python libraries |
| `Retrain_Clean_Leaf.ipynb` | Training notebook |

## Run it on your computer

Needs Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

## Data

- [MangoLeafBD Dataset](https://data.mendeley.com/datasets/hxsnvwty3r/1), Mendeley Data
- [Mango Leaf Disease Dataset](https://data.mendeley.com/datasets/7ghdbftp54/1), Daffodil International University, Mendeley Data, CC BY 4.0

The images are not stored in this repository.

## Limits

- Most training photos show one leaf on a plain background, so the model is less accurate on everyday photos.
- It only knows mango leaves and these 8 classes. A high score can still be wrong.
- This is general information, not expert advice. For a real problem, ask a local agricultural extension officer.
