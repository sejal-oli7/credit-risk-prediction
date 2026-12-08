
"""
Baseline Neural Network Model
Home Credit Default Risk Prediction

Binary classification using TensorFlow Keras.
Architecture: 254 -> 128 -> 64 -> 1
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_neural_network(input_features):
    """
    Build and compile a feedforward neural network.

    Parameters
    ----------
    input_features : int
        Number of preprocessed input features.

    Returns
    -------
    keras.Model
        Compiled binary classification model.
    """

    # Reproducibility
    tf.keras.utils.set_random_seed(42)

    model = keras.Sequential(
        [
            keras.Input(shape=(input_features,)),

            layers.Dense(
                128,
                activation="relu",
                name="hidden_layer_1"
            ),

            layers.Dense(
                64,
                activation="relu",
                name="hidden_layer_2"
            ),

            layers.Dense(
                1,
                activation="sigmoid",
                name="output_layer"
            )
        ],
        name="credit_risk_neural_network"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")
        ]
    )

    return model


if __name__ == "__main__":

    print("Building baseline neural network...")

    # Our preprocessing currently produces 254 features.
    model = build_neural_network(input_features=254)

    print("\n========== MODEL SUMMARY ==========")

    model.summary()

    print("\n========== MODEL CONFIGURATION ==========")

    print("Input features: 254")
    print("Hidden layer 1: 128 neurons (ReLU)")
    print("Hidden layer 2: 64 neurons (ReLU)")
    print("Output layer: 1 neuron (Sigmoid)")
    print("Optimizer: Adam")
    print("Learning rate: 0.001")
    print("Loss: Binary Crossentropy")

    print("\nBaseline neural network created successfully!")
