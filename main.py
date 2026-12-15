import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Load dataset
df = pd.read_csv(
    "data/BAN6440 M6 otomoto_marketing_segmentation.csv"
)

# Separate features and target
X = df.drop(columns=["customer_id", "segment"])
y = df["segment"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_features),
    ("cat", OneHotEncoder(handle_unknown="ignore",
                          sparse_output=False),
     categorical_features)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit preprocessing on training data only
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Build baseline ANN
model = Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),

    Dense(64, activation="relu"),
    Dropout(0.2),

    Dense(32, activation="relu"),
    Dropout(0.2),

    Dense(3, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Baseline Accuracy:", accuracy)
print("Baseline Loss:", loss)
import mlflow
import mlflow.tensorflow
import optuna
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Configure MLflow
mlflow.set_experiment("Otomoto_Marketing_ANN_Optimization")

# Create validation data from training data
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# Objective function for Optuna
def objective(trial):

    # Hyperparameters to optimize
    neurons_1 = trial.suggest_categorical(
        "neurons_1", [32, 64, 128, 256]
    )

    neurons_2 = trial.suggest_categorical(
        "neurons_2", [16, 32, 64, 128]
    )

    dropout_rate = trial.suggest_float(
        "dropout_rate", 0.1, 0.5
    )

    learning_rate = trial.suggest_float(
        "learning_rate", 0.0001, 0.01, log=True
    )

    batch_size = trial.suggest_categorical(
        "batch_size", [16, 32, 64]
    )

    optimizer_name = trial.suggest_categorical(
        "optimizer", ["adam", "rmsprop", "sgd"]
    )

    # Build ANN
    model = Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),

        Dense(neurons_1, activation="relu"),
        Dropout(dropout_rate),

        Dense(neurons_2, activation="relu"),
        Dropout(dropout_rate),

        Dense(3, activation="softmax")
    ])

    # Select optimizer
    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        )

    elif optimizer_name == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=learning_rate
        )

    else:
        optimizer = tf.keras.optimizers.SGD(
            learning_rate=learning_rate
        )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Early stopping
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    # Start MLflow experiment
    with mlflow.start_run(nested=True):

        # Log hyperparameters
        mlflow.log_params({
            "neurons_1": neurons_1,
            "neurons_2": neurons_2,
            "dropout_rate": dropout_rate,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "optimizer": optimizer_name
        })

        # Train ANN
        model.fit(
            X_subtrain,
            y_subtrain,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0
        )

        # Evaluate validation performance
        predictions = model.predict(
            X_val, verbose=0
        ).argmax(axis=1)

        accuracy = accuracy_score(
            y_val, predictions
        )

        f1 = f1_score(
            y_val, predictions,
            average="macro"
        )

        # Log metrics
        mlflow.log_metric("val_accuracy", accuracy)
        mlflow.log_metric("val_macro_f1", f1)

        return f1


# Run Optuna optimization inside MLflow
with mlflow.start_run(run_name="Optuna_Optimization"):

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    study.optimize(objective, n_trials=30)

    print("Best Parameters:")
    print(study.best_params)

    print("Best Validation Macro F1:")
    print(study.best_value)

    mlflow.log_params(study.best_params)

    mlflow.log_metric(
        "best_validation_macro_f1",
        study.best_value
    )
import joblib
import mlflow
import mlflow.tensorflow

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

best_params = study.best_params

# Select best optimizer
if best_params["optimizer"] == "adam":
    final_optimizer = tf.keras.optimizers.Adam(
        learning_rate=best_params["learning_rate"]
    )

elif best_params["optimizer"] == "rmsprop":
    final_optimizer = tf.keras.optimizers.RMSprop(
        learning_rate=best_params["learning_rate"]
    )

else:
    final_optimizer = tf.keras.optimizers.SGD(
        learning_rate=best_params["learning_rate"]
    )

# Build optimized ANN
optimized_model = Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),

    Dense(best_params["neurons_1"], activation="relu"),
    Dropout(best_params["dropout_rate"]),

    Dense(best_params["neurons_2"], activation="relu"),
    Dropout(best_params["dropout_rate"]),

    Dense(3, activation="softmax")
])

optimized_model.compile(
    optimizer=final_optimizer,
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train optimized ANN
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

with mlflow.start_run(run_name="Final_Optimized_ANN"):

    optimized_model.fit(
        X_train,
        y_train,
        epochs=100,
        batch_size=best_params["batch_size"],
        validation_split=0.15,
        callbacks=[early_stop],
        verbose=1
    )

    # Predictions
    y_pred = optimized_model.predict(
        X_test, verbose=0
    ).argmax(axis=1)

    # Performance metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="weighted"
    )

    recall = recall_score(
        y_test, y_pred, average="weighted"
    )

    f1 = f1_score(
        y_test, y_pred, average="macro"
    )

    # Log performance
    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_macro_f1": f1
    })

    # Log best parameters
    mlflow.log_params(best_params)

    # Save optimized ANN
    mlflow.tensorflow.log_model(
        optimized_model,
        artifact_path="optimized_model"
    )

    # Save preprocessing object
    joblib.dump(
        preprocessor,
        "preprocessor.pkl"
    )

    mlflow.log_artifact("preprocessor.pkl")

    print("Optimized ANN Results")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("Macro F1:", f1)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
# Predict customer segments
segment_predictions = optimized_model.predict(
    X_test, verbose=0
).argmax(axis=1)

# Create results table
results = pd.DataFrame({
    "Actual_Segment": y_test.values,
    "Predicted_Segment": segment_predictions
})

print(results.head(20))

# Save predictions
results.to_csv(
    "output/customer_segment_predictions.csv",
    index=False
)
X = df.drop(columns=[
    "customer_id",
    "segment",
    "responded_to_last_campaign"
])

y = df["responded_to_last_campaign"]
Dense(1, activation="sigmoid")
loss="binary_crossentropy"