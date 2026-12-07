import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import load_model


print("Hello Deep Learning Simple RNN Prediction")

word_index = imdb.get_word_index()

reverse_word_index = {value: key for key, value in word_index.items()}
# print(f"Reverse Word Index : {reverse_word_index}")

## Load the pre-trained model with relu
model = load_model('simple_rnn_imdb.h5')

# decoding or text reconstruction.
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])


## Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words ]
    padded_review = pad_sequences([encoded_review], maxlen=500)
    return padded_review

## Prediction Sentiment
def prediction_sentiment(review):
    preprocessed_input = preprocess_text(review)

    prediction = model.predict(preprocessed_input)

    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    return sentiment, prediction[0][0]


import streamlit as st

st.title("IMDB Movie Review Sentiment Analysis")
# st.write()

user_input = st.text_area('write a moview review')

if st.button("Classify"):
    sentiment, score = prediction_sentiment(user_input)

    # Dispaly the result
    st.write(f"Sentiment : {sentiment}")
    st.write(f"Prediction Review : {score}")

    # prediction_sentiment
else:
    st.write("Please write a movie review")

