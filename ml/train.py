import os
import sys
import mlflow
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (GlobalAveragePooling2D, Dense,
                                     Dropout, BatchNormalization)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)

# ── Paths ────────────────────────────────────────────────────────────────────
IS_COLAB = 'google.colab' in sys.modules
if IS_COLAB:
    BASE_DIR = '/content/drive/Othercomputers/My Laptop/Adaptive Learning System'
else:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR   = os.path.join(BASE_DIR, 'data', 'raw')
MODELS_DIR = os.path.join(BASE_DIR, 'ml', 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Config ───────────────────────────────────────────────────────────────────
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
TARGET_SIZE    = (224, 224)
BATCH_SIZE     = 32        # reduced from 64 — safer for Colab RAM
EPOCHS_P1      = 10
EPOCHS_P2      = 20
NUM_CLASSES    = 7


def build_model():
    base = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base.trainable = False

    x   = GlobalAveragePooling2D()(base.output)
    x   = BatchNormalization()(x)
    x   = Dropout(0.3)(x)
    x   = Dense(256, activation='relu')(x)
    x   = Dropout(0.2)(x)
    out = Dense(NUM_CLASSES, activation='softmax')(x)

    model = Model(base.input, out)
    return model, base


def get_callbacks(phase):
    return [
        EarlyStopping(
            patience=5,
            restore_best_weights=True,
            monitor='val_loss',
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(MODELS_DIR, f'mobilenetv2_phase{phase}.h5'),
            save_best_only=True,
            monitor='val_accuracy',
            verbose=1
        ),
        ReduceLROnPlateau(
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]


def train():
    sys.path.insert(0, BASE_DIR)
    from ml.dataset_loader import get_generators

    print("\n" + "="*50)
    print("EMOTION RECOGNITION TRAINING")
    print("="*50)
    print(f"Data dir   : {DATA_DIR}")
    print(f"Models dir : {MODELS_DIR}")
    print(f"GPU        : {tf.config.list_physical_devices('GPU')}")

    # ── Load data ─────────────────────────────────────────────────
    print("\n=== Loading datasets ===")
    train_ds, val_ds, test_ds, cw = get_generators(
        DATA_DIR, TARGET_SIZE, BATCH_SIZE
    )

    # ── Build model ───────────────────────────────────────────────
    print("\n=== Building model ===")
    model, base = build_model()
    model.summary()

    mlflow.set_experiment("emotion-recognition")

    # ── Phase 1: Train top layers only ────────────────────────────
    print("\n=== Phase 1 — Training top layers ===")
    with mlflow.start_run(run_name="mobilenetv2-phase1"):
        mlflow.log_params({
            "model"      : "MobileNetV2",
            "phase"      : 1,
            "epochs"     : EPOCHS_P1,
            "batch_size" : BATCH_SIZE,
            "base_frozen": True
        })

        model.compile(
            optimizer=Adam(1e-4),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        h1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS_P1,
            class_weight=cw,
            callbacks=get_callbacks(1)
        )

        best_p1 = max(h1.history['val_accuracy'])
        mlflow.log_metric("val_accuracy", best_p1)
        print(f"Phase 1 best val accuracy: {best_p1:.4f}")

    # ── Phase 2: Fine-tune last 30 layers ─────────────────────────
    print("\n=== Phase 2 — Fine-tuning ===")
    with mlflow.start_run(run_name="mobilenetv2-phase2"):
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False

        mlflow.log_params({
            "model"         : "MobileNetV2",
            "phase"         : 2,
            "epochs"        : EPOCHS_P2,
            "batch_size"    : BATCH_SIZE,
            "layers_unfrozen": 30
        })

        model.compile(
            optimizer=Adam(1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS_P2,
            class_weight=cw,
            callbacks=get_callbacks(2)
        )

        best_p2 = max(h2.history['val_accuracy'])
        mlflow.log_metric("val_accuracy", best_p2)
        print(f"Phase 2 best val accuracy: {best_p2:.4f}")

    # ── Save final model ──────────────────────────────────────────
    final_path = os.path.join(MODELS_DIR, 'mobilenetv2_final.h5')
    model.save(final_path)
    print(f"\nModel saved to: {final_path}")

    # ── Evaluate on test set ──────────────────────────────────────
    print("\n=== Evaluating on test set ===")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy : {test_acc:.4f}")
    print(f"Test loss     : {test_loss:.4f}")


if __name__ == "__main__":
    train()