
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    LayerNormalization,
    Bidirectional,
    GRU,
    Concatenate,
)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger,
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(
    r"C:\Users\LENOVO\Desktop\SmashVision"
)

# NEW 5-CLASS DATASET - DROP REMOVED
DATA_DIR = (
    ROOT
    / "dataset"
    / "bfmd_pose_trajectory_21_5class_no_drop"
)

# NEW MODEL DIRECTORY
# Does NOT overwrite the old 6-class model
OUT_DIR = (
    ROOT
    / "models"
    / "bfmd_pose_trajectory_21_5class_no_drop_dual_bigru_v2"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SEED = 42

BATCH_SIZE = 32
EPOCHS = 100

LEARNING_RATE = 3e-4

PATIENCE = 15

# This dataset must contain exactly 5 classes
NUM_CLASSES = 5

POSE_FRAMES = 21
POSE_FEATURES = 51

TRAJECTORY_FRAMES = 21
TRAJECTORY_FEATURES = 3

EXPECTED_CLASS_NAMES = [
    "smash",
    "drive",
    "net_shot",
    "lift",
    "block",
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# GPU / DEVICE INFO
# ============================================================

print("=" * 70)
print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
print("=" * 70)


# ============================================================
# CHECK DATASET DIRECTORY
# ============================================================

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found:\n{DATA_DIR}"
    )

print("\nDataset directory:")
print(DATA_DIR)


# ============================================================
# LOAD DATASET SUMMARY
# ============================================================

summary_path = (
    DATA_DIR / "dataset_summary.json"
)

if summary_path.exists():
    with open(
        summary_path,
        "r",
        encoding="utf-8",
    ) as f:
        dataset_summary = json.load(f)

    print("\nDataset summary:")
    print(
        json.dumps(
            dataset_summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    if dataset_summary.get(
        "drop_removed"
    ) is not True:
        raise ValueError(
            "Dataset summary does not confirm "
            "that drop was removed."
        )

    if int(
        dataset_summary.get(
            "num_classes",
            -1,
        )
    ) != NUM_CLASSES:
        raise ValueError(
            "Dataset summary num_classes is not 5."
        )

else:
    raise FileNotFoundError(
        "dataset_summary.json not found.\n"
        "Please run the no-drop preparation script first."
    )


# ============================================================
# LOAD CLASS MAPPING
# ============================================================

def load_class_names():
    mapping_path = (
        DATA_DIR / "class_to_id.json"
    )

    if not mapping_path.exists():
        raise FileNotFoundError(
            f"Missing class mapping:\n{mapping_path}"
        )

    with open(
        mapping_path,
        "r",
        encoding="utf-8",
    ) as f:
        class_to_id = json.load(f)

    if len(class_to_id) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"found {len(class_to_id)}."
        )

    class_names = [
        None
    ] * NUM_CLASSES

    for class_name, class_id in class_to_id.items():
        class_id = int(class_id)

        if not (
            0 <= class_id < NUM_CLASSES
        ):
            raise ValueError(
                f"Invalid class ID: {class_id}"
            )

        if class_names[class_id] is not None:
            raise ValueError(
                f"Duplicate class ID: {class_id}"
            )

        class_names[class_id] = class_name

    if any(
        name is None
        for name in class_names
    ):
        raise ValueError(
            "Invalid class_to_id.json mapping."
        )

    if class_names != EXPECTED_CLASS_NAMES:
        raise ValueError(
            "Unexpected class order.\n"
            f"Expected: {EXPECTED_CLASS_NAMES}\n"
            f"Found:    {class_names}\n"
            "Check class_to_id.json before training."
        )

    print("\nClass mapping:")
    print(class_to_id)

    print("\nClass names in model output order:")
    for class_id, class_name in enumerate(
        class_names
    ):
        print(
            f"  {class_id}: {class_name}"
        )

    return class_names, class_to_id


CLASS_NAMES, CLASS_TO_ID = load_class_names()


# Save class mapping alongside model
with open(
    OUT_DIR / "class_to_id.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        CLASS_TO_ID,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# LOAD SPLIT
# ============================================================

def load_split(split_name):
    split_dir = (
        DATA_DIR / split_name
    )

    pose_path = (
        split_dir / "X_pose.npy"
    )

    trajectory_path = (
        split_dir / "X_trajectory.npy"
    )

    label_path = (
        split_dir / "y.npy"
    )

    for path in [
        pose_path,
        trajectory_path,
        label_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

    X_pose = np.load(
        pose_path,
        allow_pickle=False,
    ).astype(np.float32)

    X_trajectory = np.load(
        trajectory_path,
        allow_pickle=False,
    ).astype(np.float32)

    y = np.load(
        label_path,
        allow_pickle=False,
    ).astype(np.int64)

    print(f"\n[{split_name}]")
    print("Pose:", X_pose.shape)
    print("Trajectory:", X_trajectory.shape)
    print("Labels:", y.shape)

    if X_pose.ndim != 3:
        raise ValueError(
            f"{split_name}: pose must be 3D."
        )

    if X_trajectory.ndim != 3:
        raise ValueError(
            f"{split_name}: trajectory must be 3D."
        )

    if X_pose.shape[1:] != (
        POSE_FRAMES,
        POSE_FEATURES,
    ):
        raise ValueError(
            f"{split_name}: expected pose shape "
            f"(N, {POSE_FRAMES}, {POSE_FEATURES}), "
            f"got {X_pose.shape}"
        )

    if X_trajectory.shape[1:] != (
        TRAJECTORY_FRAMES,
        TRAJECTORY_FEATURES,
    ):
        raise ValueError(
            f"{split_name}: expected trajectory shape "
            f"(N, {TRAJECTORY_FRAMES}, "
            f"{TRAJECTORY_FEATURES}), "
            f"got {X_trajectory.shape}"
        )

    if len(X_pose) != len(X_trajectory):
        raise ValueError(
            f"{split_name}: pose and trajectory "
            "sample counts do not match."
        )

    if len(X_pose) != len(y):
        raise ValueError(
            f"{split_name}: pose and labels "
            "sample counts do not match."
        )

    if len(y) == 0:
        raise ValueError(
            f"{split_name}: dataset is empty."
        )

    # Labels must be contiguous 0..4
    unique_labels = np.unique(y)

    if not np.all(
        np.isin(
            unique_labels,
            np.arange(NUM_CLASSES),
        )
    ):
        raise ValueError(
            f"{split_name}: invalid labels "
            f"{unique_labels.tolist()}"
        )

    print(
        "Label distribution:",
        dict(
            zip(
                *np.unique(
                    y,
                    return_counts=True,
                )
            )
        ),
    )

    return X_pose, X_trajectory, y


# ============================================================
# LOAD TRAIN / VALID / TEST
# ============================================================

X_pose_train, X_traj_train, y_train = load_split(
    "train"
)

X_pose_valid, X_traj_valid, y_valid = load_split(
    "valid"
)

X_pose_test, X_traj_test, y_test = load_split(
    "test"
)


# ============================================================
# CHECK LABELS
# ============================================================

for split_name, labels in [
    ("train", y_train),
    ("valid", y_valid),
    ("test", y_test),
]:
    if (
        labels.min() < 0
        or labels.max() >= NUM_CLASSES
    ):
        raise ValueError(
            f"{split_name}: labels must be in "
            f"range 0 to {NUM_CLASSES - 1}"
        )

    # No-drop dataset must not contain class drop
    # In the new mapping, drop should not exist at all.
    if len(np.unique(labels)) == 0:
        raise ValueError(
            f"{split_name}: no valid labels."
        )


# ============================================================
# NORMALIZE POSE
#
# Input:
# (N, 21, 51)
#
# Each frame:
# 17 keypoints x (x, y, confidence)
#
# Mean/std calculated ONLY from training data.
# ============================================================

def calculate_pose_statistics(X_train):
    pose = X_train.reshape(
        -1,
        POSE_FRAMES,
        17,
        3,
    )

    x = pose[..., 0]
    y = pose[..., 1]
    conf = pose[..., 2]

    visible = conf > 0

    valid_x = x[visible]
    valid_y = y[visible]

    if (
        len(valid_x) == 0
        or len(valid_y) == 0
    ):
        raise ValueError(
            "No visible pose keypoints "
            "in training data."
        )

    mean_x = float(
        np.mean(valid_x)
    )

    std_x = float(
        np.std(valid_x)
    )

    mean_y = float(
        np.mean(valid_y)
    )

    std_y = float(
        np.std(valid_y)
    )

    std_x = max(
        std_x,
        1e-6,
    )

    std_y = max(
        std_y,
        1e-6,
    )

    stats = {
        "mean_x": mean_x,
        "std_x": std_x,
        "mean_y": mean_y,
        "std_y": std_y,
    }

    return stats


def normalize_pose(X, stats):
    X = X.copy().astype(
        np.float32
    )

    pose = X.reshape(
        -1,
        POSE_FRAMES,
        17,
        3,
    )

    x = pose[..., 0]
    y = pose[..., 1]
    conf = pose[..., 2]

    visible = conf > 0

    x_norm = (
        x - stats["mean_x"]
    ) / stats["std_x"]

    y_norm = (
        y - stats["mean_y"]
    ) / stats["std_y"]

    # Missing keypoints remain zero
    x_norm[~visible] = 0.0
    y_norm[~visible] = 0.0

    pose[..., 0] = x_norm
    pose[..., 1] = y_norm

    # Keep confidence unchanged
    pose[..., 2] = conf

    return pose.reshape(
        -1,
        POSE_FRAMES,
        POSE_FEATURES,
    ).astype(np.float32)


pose_stats = calculate_pose_statistics(
    X_pose_train
)

print("\nPose normalization statistics:")
print(
    json.dumps(
        pose_stats,
        indent=2,
    )
)

X_pose_train_norm = normalize_pose(
    X_pose_train,
    pose_stats,
)

X_pose_valid_norm = normalize_pose(
    X_pose_valid,
    pose_stats,
)

X_pose_test_norm = normalize_pose(
    X_pose_test,
    pose_stats,
)


# ============================================================
# NORMALIZE SHUTTLE TRAJECTORY
#
# Input:
# (N, 21, 3)
#
# Each point:
# x, y, visibility
#
# x and y are normalized to [0, 1].
#
# visibility:
# 1.0 = directly annotated
# 0.5 = interpolated
# 0.0 = missing
# ============================================================

def normalize_trajectory(X):
    X = X.copy().astype(
        np.float32
    )

    x = X[..., 0]
    y = X[..., 1]
    visibility = X[..., 2]

    valid = (
        (visibility > 0)
        & np.isfinite(x)
        & np.isfinite(y)
    )

    # Convert [0, 1] to [-1, 1]
    x_norm = (
        x * 2.0 - 1.0
    )

    y_norm = (
        y * 2.0 - 1.0
    )

    # Missing points are zero
    x_norm[~valid] = 0.0
    y_norm[~valid] = 0.0

    X[..., 0] = x_norm
    X[..., 1] = y_norm

    # Keep visibility unchanged
    X[..., 2] = visibility

    return X.astype(
        np.float32
    )


X_traj_train_norm = normalize_trajectory(
    X_traj_train
)

X_traj_valid_norm = normalize_trajectory(
    X_traj_valid
)

X_traj_test_norm = normalize_trajectory(
    X_traj_test
)


# ============================================================
# BUILD MODEL V2 - NO DROP
#
# Pose BiGRU: 96
# Shuttle BiGRU: 48
# Fusion layers: 160, 80
# L2: 1e-5
# ============================================================

def build_model():
    reg = l2(1e-5)

    # --------------------------------------------------------
    # POSE BRANCH
    # --------------------------------------------------------

    pose_input = Input(
        shape=(
            POSE_FRAMES,
            POSE_FEATURES,
        ),
        name="pose_input",
    )

    p = Dense(
        128,
        activation="relu",
        kernel_regularizer=reg,
        name="pose_dense_128",
    )(pose_input)

    p = LayerNormalization(
        name="pose_layer_norm_1",
    )(p)

    p = Dropout(
        0.15,
        name="pose_dropout_1",
    )(p)

    p = Dense(
        64,
        activation="relu",
        kernel_regularizer=reg,
        name="pose_dense_64",
    )(p)

    p = Bidirectional(
        GRU(
            96,
            return_sequences=False,
            dropout=0.15,
            recurrent_dropout=0.0,
            kernel_regularizer=reg,
        ),
        name="pose_bigru_96",
    )(p)

    p = LayerNormalization(
        name="pose_layer_norm_2",
    )(p)

    p = Dropout(
        0.15,
        name="pose_dropout_2",
    )(p)

    # --------------------------------------------------------
    # SHUTTLE TRAJECTORY BRANCH
    # --------------------------------------------------------

    trajectory_input = Input(
        shape=(
            TRAJECTORY_FRAMES,
            TRAJECTORY_FEATURES,
        ),
        name="trajectory_input",
    )

    s = Dense(
        32,
        activation="relu",
        kernel_regularizer=reg,
        name="trajectory_dense_32",
    )(trajectory_input)

    s = LayerNormalization(
        name="trajectory_layer_norm_1",
    )(s)

    s = Dropout(
        0.10,
        name="trajectory_dropout_1",
    )(s)

    s = Bidirectional(
        GRU(
            48,
            return_sequences=False,
            dropout=0.10,
            recurrent_dropout=0.0,
            kernel_regularizer=reg,
        ),
        name="trajectory_bigru_48",
    )(s)

    s = LayerNormalization(
        name="trajectory_layer_norm_2",
    )(s)

    s = Dropout(
        0.10,
        name="trajectory_dropout_2",
    )(s)

    # --------------------------------------------------------
    # FUSION
    # --------------------------------------------------------

    fusion = Concatenate(
        name="pose_trajectory_fusion",
    )([p, s])

    fusion = Dense(
        160,
        activation="relu",
        kernel_regularizer=reg,
        name="fusion_dense_160",
    )(fusion)

    fusion = LayerNormalization(
        name="fusion_layer_norm_1",
    )(fusion)

    fusion = Dropout(
        0.25,
        name="fusion_dropout_1",
    )(fusion)

    fusion = Dense(
        80,
        activation="relu",
        kernel_regularizer=reg,
        name="fusion_dense_80",
    )(fusion)

    fusion = LayerNormalization(
        name="fusion_layer_norm_2",
    )(fusion)

    fusion = Dropout(
        0.20,
        name="fusion_dropout_2",
    )(fusion)

    # --------------------------------------------------------
    # CLASSIFIER - 5 CLASSES
    # --------------------------------------------------------

    output = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="shot_classification",
    )(fusion)

    model = Model(
        inputs=[
            pose_input,
            trajectory_input,
        ],
        outputs=output,
        name=(
            "BFMD_Pose_Trajectory_BiGRU_V2_NoDrop"
        ),
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=1.0,
    )

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy",
        ],
    )

    return model


model = build_model()

model.summary()


# ============================================================
# SAVE MODEL CONFIG
# ============================================================

config = {
    "model_name": (
        "bfmd_pose_trajectory_21_5class_no_drop_dual_bigru_v2"
    ),

    "dataset_name": (
        "bfmd_pose_trajectory_21_5class_no_drop"
    ),

    "drop_removed": True,

    "seed": SEED,

    "batch_size": BATCH_SIZE,

    "epochs": EPOCHS,

    "learning_rate": LEARNING_RATE,

    "pose_frames": POSE_FRAMES,

    "pose_features": POSE_FEATURES,

    "trajectory_frames": TRAJECTORY_FRAMES,

    "trajectory_features": TRAJECTORY_FEATURES,

    "num_classes": NUM_CLASSES,

    "class_names": CLASS_NAMES,

    "class_to_id": CLASS_TO_ID,

    "pose_normalization": pose_stats,

    "architecture": {
        "pose_bigru_units": 96,

        "trajectory_bigru_units": 48,

        "fusion_dense_units": [
            160,
            80,
        ],

        "l2": 1e-5,

        "clipnorm": 1.0,
    },
}

with open(
    OUT_DIR / "config_no_drop_v2.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        config,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# CALLBACKS
# ============================================================

best_model_path = (
    OUT_DIR
    / "best_model_no_drop_v2.keras"
)

final_model_path = (
    OUT_DIR
    / "final_model_no_drop_v2.keras"
)

checkpoint = ModelCheckpoint(
    filepath=str(
        best_model_path
    ),
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False,
    mode="min",
    verbose=1,
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=PATIENCE,
    restore_best_weights=True,
    mode="min",
    verbose=1,
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    mode="min",
    verbose=1,
)

csv_logger = CSVLogger(
    str(
        OUT_DIR
        / "training_log_no_drop_v2.csv"
    ),
    append=False,
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING MODEL V2 - 5 CLASS - NO DROP")
print("=" * 70)

history = model.fit(
    x=[
        X_pose_train_norm,
        X_traj_train_norm,
    ],

    y=y_train,

    validation_data=(
        [
            X_pose_valid_norm,
            X_traj_valid_norm,
        ],
        y_valid,
    ),

    batch_size=BATCH_SIZE,

    epochs=EPOCHS,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger,
    ],

    shuffle=True,

    verbose=1,
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    final_model_path
)

print(
    "\nFinal model saved:",
    final_model_path,
)

print(
    "Best model saved:",
    best_model_path,
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)

history_df.to_csv(
    OUT_DIR
    / "history_no_drop_v2.csv",
    index=False,
)


# ============================================================
# PLOT TRAINING CURVES
# ============================================================

# Accuracy
plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy",
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy",
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(
    "Model V2 No Drop - Accuracy"
)

plt.legend()
plt.grid(True)

plt.savefig(
    OUT_DIR
    / "accuracy_no_drop_v2.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close()


# Loss
plt.figure(
    figsize=(10, 6)
)

plt.plot(
    history.history["loss"],
    label="Train Loss",
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(
    "Model V2 No Drop - Loss"
)

plt.legend()
plt.grid(True)

plt.savefig(
    OUT_DIR
    / "loss_no_drop_v2.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# LOAD BEST MODEL FOR EVALUATION
# ============================================================

print(
    "\nLoading best no-drop model for evaluation..."
)

best_model = tf.keras.models.load_model(
    best_model_path
)


# ============================================================
# TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("TEST EVALUATION - MODEL V2 NO DROP")
print("=" * 70)

test_loss, test_accuracy = best_model.evaluate(
    [
        X_pose_test_norm,
        X_traj_test_norm,
    ],

    y_test,

    batch_size=BATCH_SIZE,

    verbose=1,
)


# ============================================================
# PREDICTIONS
# ============================================================

y_prob = best_model.predict(
    [
        X_pose_test_norm,
        X_traj_test_norm,
    ],

    batch_size=BATCH_SIZE,

    verbose=1,
)

y_pred = np.argmax(
    y_prob,
    axis=1,
)


# ============================================================
# METRICS
# ============================================================

test_acc = accuracy_score(
    y_test,
    y_pred,
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_acc)
print("Macro F1:", macro_f1)
print("Weighted F1:", weighted_f1)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,

    labels=list(
        range(NUM_CLASSES)
    ),

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0,
)

print("\nClassification Report:")
print(report)

with open(
    OUT_DIR
    / "classification_report_no_drop_v2.txt",
    "w",
    encoding="utf-8",
) as f:
    f.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(
        range(NUM_CLASSES)
    ),
)

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
)

cm_df.to_csv(
    OUT_DIR
    / "confusion_matrix_no_drop_v2.csv"
)


plt.figure(
    figsize=(10, 8)
)

plt.imshow(
    cm,
    interpolation="nearest",
)

plt.title(
    "Confusion Matrix - No Drop V2"
)

plt.colorbar()

tick_marks = np.arange(
    NUM_CLASSES
)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45,
    ha="right",
)

plt.yticks(
    tick_marks,
    CLASS_NAMES,
)

plt.xlabel("Predicted")
plt.ylabel("True")

threshold = (
    cm.max() / 2.0
    if cm.size > 0
    else 0
)

for i in range(
    cm.shape[0]
):
    for j in range(
        cm.shape[1]
    ):
        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color=(
                "white"
                if cm[i, j] > threshold
                else "black"
            ),
        )

plt.tight_layout()

plt.savefig(
    OUT_DIR
    / "confusion_matrix_no_drop_v2.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "true_label": y_test,

    "predicted_label": y_pred,

    "true_class": [
        CLASS_NAMES[int(v)]
        for v in y_test
    ],

    "predicted_class": [
        CLASS_NAMES[int(v)]
        for v in y_pred
    ],

    "confidence": np.max(
        y_prob,
        axis=1,
    ),
})

for class_id, class_name in enumerate(
    CLASS_NAMES
):
    prediction_df[
        f"prob_{class_name}"
    ] = y_prob[:, class_id]


prediction_df.to_csv(
    OUT_DIR
    / "test_predictions_no_drop_v2.csv",
    index=False,
)


# ============================================================
# SAVE SUMMARY
# ============================================================

best_epoch = int(
    np.argmin(
        history.history["val_loss"]
    ) + 1
)

summary = {
    "model_name": (
        "bfmd_pose_trajectory_21_5class_no_drop_dual_bigru_v2"
    ),

    "dataset_name": (
        "bfmd_pose_trajectory_21_5class_no_drop"
    ),

    "drop_removed": True,

    "num_classes": NUM_CLASSES,

    "class_names": CLASS_NAMES,

    "class_to_id": CLASS_TO_ID,

    "test_loss": float(
        test_loss
    ),

    "test_accuracy": float(
        test_acc
    ),

    "macro_f1": float(
        macro_f1
    ),

    "weighted_f1": float(
        weighted_f1
    ),

    "best_epoch": best_epoch,

    "epochs_trained": len(
        history.history["loss"]
    ),

    "best_val_loss": float(
        np.min(
            history.history["val_loss"]
        )
    ),

    "best_val_accuracy": float(
        np.max(
            history.history["val_accuracy"]
        )
    ),
}

with open(
    OUT_DIR
    / "summary_no_drop_v2.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("TRAINING AND EVALUATION FINISHED")
print("=" * 70)

print("\nOutput folder:")
print(OUT_DIR)

print("\nTest Accuracy:", round(test_acc, 4))
print("Macro F1:", round(macro_f1, 4))
print("Weighted F1:", round(weighted_f1, 4))

print("\nNew no-drop model files:")
print(" - best_model_no_drop_v2.keras")
print(" - final_model_no_drop_v2.keras")
print(" - config_no_drop_v2.json")
print(" - class_to_id.json")
print(" - training_log_no_drop_v2.csv")
print(" - history_no_drop_v2.csv")
print(" - accuracy_no_drop_v2.png")
print(" - loss_no_drop_v2.png")
print(" - confusion_matrix_no_drop_v2.png")
print(" - confusion_matrix_no_drop_v2.csv")
print(" - classification_report_no_drop_v2.txt")
print(" - test_predictions_no_drop_v2.csv")
print(" - summary_no_drop_v2.json")

print("\nClass order:")
for class_id, class_name in enumerate(
    CLASS_NAMES
):
    print(
        f"  {class_id}: {class_name}"
    )

print("\nDrop class is excluded from this model.")
