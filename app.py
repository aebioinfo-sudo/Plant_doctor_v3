"""
The Plant Doctor: mango leaf disease classifier.
Run locally:  streamlit run app.py
Keep in the same folder: leafprep.py and the model file.
Best model: leaf_model.keras (from the retraining notebook). cnn3.keras or cnn2.keras also work, but less well.
"""
import os

import numpy as np
import streamlit as st

from leafprep import cut_leaf, on_white, open_photo

MODEL_FILES = ["leaf_model.keras", "cnn3.keras", "cnn2.keras"]   # the first one found is used
CLASSES = ["Anthracnose", "Bacterial Canker", "Cutting Weevil", "Die Back",
           "Gall Midge", "Healthy", "Powdery Mildew", "Sooty Mould"]   # alphabetical, same order as training

# "Not sure" rules. Choose MIN_CONFIDENCE from the table in step 8 of the notebook.
MIN_CONFIDENCE = 0.70
MIN_GAP = 0.20                 # needed lead of the 1st answer over the 2nd

INFO = {
    "Anthracnose": "A fungal disease. It typically shows as dark, sunken spots or patches on leaves.",
    "Bacterial Canker": "A bacterial disease. It typically shows as angular, dark spots or lesions on leaves.",
    "Cutting Weevil": "An insect pest. The adult beetle cuts or notches the leaf and shoot tips.",
    "Die Back": "A condition where shoots and twigs dry out and die, starting from the tips.",
    "Gall Midge": "An insect pest. Larvae feeding makes small raised bumps (galls) on the leaves.",
    "Healthy": "No sign of the diseases this model knows about.",
    "Powdery Mildew": "A fungal disease. It shows as a white, powdery coating on the leaf surface.",
    "Sooty Mould": "A black, sooty fungal coating that grows on the sugary honeydew left by sap-sucking insects.",
}

st.set_page_config(page_title="The Plant Doctor", page_icon="🌿", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from tensorflow import keras
    here = os.path.dirname(os.path.abspath(__file__))
    for name in MODEL_FILES:
        path = os.path.join(here, name)
        if os.path.exists(path):
            return name, keras.models.load_model(path)
    raise FileNotFoundError("Put one of these next to app.py: " + ", ".join(MODEL_FILES))


def predict(model, rgb):
    """Average the prediction over the photo and its flips. Also say whether all views agree."""
    import tensorflow as tf
    size = model.input_shape[1]
    a = tf.image.resize(np.asarray(rgb, dtype="float32"), (size, size)).numpy()
    views = np.stack([a, a[:, ::-1], a[::-1], a[::-1, ::-1]])
    p = model.predict(views, verbose=0)
    return p.mean(axis=0), len(set(p.argmax(axis=1))) == 1


st.title("🌿 The Plant Doctor")
st.caption("What's wrong with my plant? Take or upload a photo of a mango leaf to get a likely diagnosis.")

try:
    model_name, model = load_model()
except Exception as e:
    st.error(f"Could not load the model. {e}")
    st.stop()

source = st.radio("Photo from", ["Upload", "Camera"], horizontal=True)
if source == "Upload":
    file = st.file_uploader("Upload a leaf photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of one leaf")

if file is None:
    st.info("Tip: good light, one leaf, filling most of the frame. A plain surface behind it helps.")
    st.stop()

img = open_photo(file)

with st.expander("Crop the photo (use this if there is more than one leaf)"):
    lr = st.slider("Left and right (%)", 0, 100, (0, 100))
    tb = st.slider("Top and bottom (%)", 0, 100, (0, 100))
    if lr[1] - lr[0] < 10 or tb[1] - tb[0] < 10:
        st.warning("The crop is too small, so the whole photo is used.")
    else:
        w, h = img.size
        img = img.crop((w * lr[0] // 100, h * tb[0] // 100, w * lr[1] // 100, h * tb[1] // 100))

use_clean = st.checkbox("Remove the background", value=True)
found = True
shown = img
if use_clean:
    with st.spinner("Finding the leaf..."):
        rgba, found = cut_leaf(img, 320, min_area=0.05)
        shown = on_white(rgba)

col1, col2 = st.columns(2)
col1.image(img, caption="Your photo")
col2.image(shown, caption="What the model sees")

if use_clean and not found:
    st.warning("No clear leaf was found, so the whole photo was used. Crop closer or take a new photo.")
elif use_clean:
    st.caption("Check the right-hand picture. If it is not one complete leaf, crop the photo and try again.")

probs, agree = predict(model, shown)
order = np.argsort(probs)[::-1]
first, second = order[0], order[1]
sure = found and agree and probs[first] >= MIN_CONFIDENCE and probs[first] - probs[second] >= MIN_GAP

if sure:
    st.subheader(f"Most likely: {CLASSES[first]}")
    st.metric("Model score", f"{probs[first]:.0%}")
    st.write(INFO[CLASSES[first]])
else:
    st.subheader("Not sure")
    st.warning(f"The model cannot decide. Its closest guesses are {CLASSES[first]} ({probs[first]:.0%}) "
               f"and {CLASSES[second]} ({probs[second]:.0%}). Try a closer, clearer photo of one leaf.")

st.markdown("**All possibilities**")
st.bar_chart({CLASSES[i]: float(probs[i]) for i in order}, horizontal=True)

st.divider()
st.caption(
    f"Model file: {model_name}. A small CNN trained on public mango leaf datasets (8 classes). "
    "It is less accurate on everyday photos than on dataset images, and a high score can still be wrong. "
    "It only knows mango leaves. This is a student project and general information, not expert advice: "
    "for a real problem, ask a local agricultural extension officer."
)
