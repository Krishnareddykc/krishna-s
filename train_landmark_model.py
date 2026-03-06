# train_landmark_model.py
import pandas as pd
import numpy as np
import os
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import pickle

DATA_DIR = "landmark_data"
MODEL_PATH = "models/landmark_model.h5"
ENCODER_PATH = "artifacts/label_encoder.pkl"

if __name__ == "__main__":

    # Load all CSV files
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if len(files) == 0:
        print("❌ No CSV files found in landmark_data/. Collect samples first.")
        exit()

    data = []
    labels = []

    for f in files:
        df = pd.read_csv(f, header=None)
        labels.extend(df.iloc[:, 0].values)     # first column = label
        data.extend(df.iloc[:, 1:].values)      # remaining 63 columns = normalized landmarks

    X = np.array(data)
    y = np.array(labels)

    print("Loaded data:", X.shape, y.shape)

    # Encode labels (A, B, C → 0, 1, 2…)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # Build model
    model = Sequential([
        Dense(128, activation='relu', input_shape=(63,)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(len(np.unique(y_encoded)), activation='softmax')
    ])

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    print("Training model...")
    model.fit(X_train, y_train,
              validation_data=(X_test, y_test),
              epochs=20,
              batch_size=32)

    # Save model and encoder
    model.save(MODEL_PATH)
    print("✅ Saved model to", MODEL_PATH)

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    print("✅ Saved label encoder to", ENCODER_PATH)
