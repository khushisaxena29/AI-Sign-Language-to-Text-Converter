import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import pickle
import os


# Load CSV file

csv_path = os.path.join("dataset", "isl_keypoints.csv")
df = pd.read_csv(csv_path)

print(f"Loaded dataset with shape: {df.shape}")
print(df.head())


# Separate features and labels

X = df.drop('label', axis=1).values
y = df['label'].values

# Count feature columns
num_features = X.shape[1]
print("Total features:", num_features)

# Verify feature count is even (x,y pairs)
if num_features % 2 != 0:
    raise ValueError("CSV must contain even number of features: x,y values per keypoint.")

# Calculate number of keypoints
num_keypoints = num_features // 2
print("Detected keypoints:", num_keypoints)

# -------------------------------
# Encode labels
# -------------------------------
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# -------------------------------
# Scale features
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape automatically (samples, keypoints, 2)
X_scaled = X_scaled.reshape(X_scaled.shape[0], num_keypoints, 2)
print("Reshaped input:", X_scaled.shape)

# -------------------------------
# Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Number of classes:", len(encoder.classes_))

# -------------------------------
# Build the LSTM model
# -------------------------------
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(num_keypoints, 2)),
    Dropout(0.3),

    LSTM(64),
    Dense(64, activation='relu'),

    Dense(len(encoder.classes_), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -------------------------------
# Train the model
# -------------------------------
history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=64,
    validation_data=(X_test, y_test)
)

# -------------------------------
# Evaluate the model
# -------------------------------
loss, acc = model.evaluate(X_test, y_test)
print(f"\n✅ Test Accuracy: {acc * 100:.2f}%")

# -------------------------------
# Save model and encoder
# -------------------------------
model.save('sign_language_model.h5')

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(encoder, f)

print("\n💾 Model and label encoder saved successfully!")
