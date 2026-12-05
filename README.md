# Handwritten Digit Recognizer

Draw a digit (0-9) on the canvas and a CNN predicts what you wrote, with confidence scores for every digit.

  **Live demo:** digit-recognizer-main.streamlit.app

## How it works
- A small CNN (2 conv layers, ~35k parameters) trained on the MNIST dataset
- Data augmentation (rotation, zoom, shifts) so it handles messy mouse-drawn digits
- Your drawing is cropped, scaled to 20x20 and centered in 28x28, the same way MNIST digits are formatted. This preprocessing matters a lot for accuracy on hand-drawn input.
- Streamlit app with a drawing canvas and a live probability chart

## Results
- **Test accuracy:** ~98% on the MNIST test set

## Run locally
```bash
pip install -r requirements.txt
python train.py             # trains the model, saves mnist_weights.npz
streamlit run app.py
```

## Tech stack
Python, TensorFlow/Keras, Streamlit, NumPy, Pillow

## Limitations
MNIST digits are clean, centered and single-digit, so very unusual handwriting or multiple digits can fool the model.
