"""Model architectures (TensorFlow / Keras).

Six binary classifiers (healthy vs. pathological voice) are defined:
RNN, LSTM, GRU, ResNet-style CNN, BiLSTM and the proposed BiLSTM-SA
(BiLSTM + additive self-attention).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, Sequential, layers


@tf.keras.utils.register_keras_serializable(package="voice_pathology")
class SelfAttention(layers.Layer):
    """Additive self-attention pooling over the time axis.

    For hidden states ``h_1 ... h_T`` (shape ``(batch, T, F)``):

        e_t   = tanh(W h_t + b)           # (F,) per time step
        s_t   = e_t . w                   # scalar score per time step
        a_t   = softmax_t(s_t)            # attention weights, sum to 1
        c     = sum_t a_t h_t             # context vector, shape (batch, F)

    Implementation note: as in the original thesis experiments, the scoring
    vector ``w`` is the first column of ``W`` (no separate scoring vector).
    """

    def build(self, input_shape):
        features = int(input_shape[-1])
        self.W = self.add_weight(
            name="att_weight",
            shape=(features, features),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(features,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)  # (batch, T, F)
        scores = tf.tensordot(e, self.W[:, 0], axes=1)  # (batch, T)
        weights = tf.nn.softmax(scores, axis=1)  # (batch, T)
        return tf.reduce_sum(x * tf.expand_dims(weights, -1), axis=1)  # (batch, F)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[-1])


def _compile(model):
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_rnn(input_shape):
    return _compile(
        Sequential(
            [
                layers.Input(shape=input_shape),
                layers.SimpleRNN(64),
                layers.Dropout(0.3),
                layers.Dense(64, activation="relu"),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
    )


def build_lstm(input_shape):
    return _compile(
        Sequential(
            [
                layers.Input(shape=input_shape),
                layers.LSTM(128),
                layers.Dropout(0.3),
                layers.Dense(64, activation="relu"),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
    )


def build_gru(input_shape):
    return _compile(
        Sequential(
            [
                layers.Input(shape=input_shape),
                layers.GRU(128),
                layers.Dropout(0.3),
                layers.Dense(64, activation="relu"),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
    )


def build_bilstm(input_shape):
    """Baseline: two stacked BiLSTM layers (128 -> 64 units)."""
    return _compile(
        Sequential(
            [
                layers.Input(shape=input_shape),
                layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
                layers.Bidirectional(layers.LSTM(64)),
                layers.Dropout(0.3),
                layers.Dense(64, activation="relu"),
                layers.Dense(1, activation="sigmoid"),
            ]
        )
    )


def build_bilstm_sa(input_shape):
    """Proposed model: BiLSTM (128 units, full sequence) + additive self-attention."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inputs)
    x = SelfAttention()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return _compile(Model(inputs, outputs))


def build_resnet(input_shape):
    """ResNet-style baseline with a *single* residual block.

    Expects 4-D input ``(time, n_mfcc, 1)`` (MFCC sequence treated as an image).
    """
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    y = layers.Conv2D(64, 3, padding="same")(x)
    y = layers.BatchNormalization()(y)
    y = layers.Add()([x, y])
    y = layers.Activation("relu")(y)
    y = layers.GlobalAveragePooling2D()(y)
    outputs = layers.Dense(1, activation="sigmoid")(y)
    return _compile(Model(inputs, outputs))


MODEL_BUILDERS = {
    "BiLSTM-SA": build_bilstm_sa,
    "BiLSTM": build_bilstm,
    "LSTM": build_lstm,
    "ResNet": build_resnet,
    "RNN": build_rnn,
    "GRU": build_gru,
}

# Models that need a trailing channel axis: (batch, time, n_mfcc, 1)
IMAGE_INPUT_MODELS = {"ResNet"}
