# TensorFlow must be imported FIRST (on Windows it can clash with pyarrow's DLLs otherwise)
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Digit Recognizer")
st.title("Handwritten Digit Recognizer")
st.write("Draw a digit (0-9) in the box and the CNN will guess what it is.")


@st.cache_resource
def load_model():
    # Same architecture as train.py, then load the saved NumPy weights into it
    m = keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    data = np.load("mnist_weights.npz")
    m.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return m


def preprocess(img):
    """Turn the 280x280 canvas drawing into a 28x28 MNIST-style input.

    MNIST digits are cropped, scaled to fit a 20x20 box, and centered in 28x28.
    Doing the same here is what makes the predictions actually accurate.
    """
    img = img.astype("uint8")
    ys, xs = np.where(img > 20)
    if len(xs) == 0:
        return None, None  # nothing drawn yet

    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]  # crop to the digit
    h, w = img.shape
    scale = 20 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS)

    canvas28 = Image.new("L", (28, 28), 0)
    canvas28.paste(digit, ((28 - new_w) // 2, (28 - new_h) // 2))

    arr = np.array(canvas28).astype("float32") / 255.0
    return arr.reshape(1, 28, 28, 1), canvas28


model = load_model()

left, right = st.columns(2)

with left:
    canvas = st_canvas(
        fill_color="black",
        stroke_width=20,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )
    st.caption("Use the trash icon under the canvas to clear it.")

with right:
    if canvas.image_data is not None:
        gray = canvas.image_data[:, :, 0]  # white strokes on black background
        x, small = preprocess(gray)
        if x is not None:
            probs = model.predict(x, verbose=0)[0]
            pred = int(np.argmax(probs))
            st.metric("Prediction", pred, f"{probs[pred] * 100:.1f}% confident")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=range(10)))
            st.image(small.resize((112, 112)), caption="What the model sees (28x28)")
        else:
            st.info("Draw something")