import os
import sys
import mlflow
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (GlobalAveragePooling2D, Dense,
                                     Dropout, BatchNormalization)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau)

# ── Paths ─────────────────────────────────────────────────────────────────────
IS_COLAB = 'google.colab' in sys.modules
if IS_COLAB:
    BASE_DIR   = '/content/drive/Othercomputers/My Laptop/Adaptive Learning System'
    MODELS_DIR = '/tmp/models'
    MLFLOW_DIR = 'sqlite:////tmp/mlflow.db'
else:
    BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODELS_DIR = os.path.join(BASE_DIR, 'ml', 'models')
    MLFLOW_DIR = 'sqlite:///' + os.path.join(BASE_DIR, 'mlruns', 'mlflow.db')

DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
TARGET_SIZE = (224, 224)
BATCH_SIZE  = 32
EPOCHS_P1   = 10
EPOCHS_P2   = 20
NUM_CLASSES = 7
MODEL_NAME  = 'EfficientNetB0'


def build_model():
    base = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base.trainable = False

    x   = GlobalAveragePooling2D()(base.output)
    x   = BatchNormalization()(x)
    x   = Dropout(0.4)(x)
    x   = Dense(512, activation='relu')(x)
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
            os.path.join(MODELS_DIR, f'efficientnetb0_phase{phase}.h5'),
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

    print("\n" + "="*60)
    print("EFFICIENTNETB0 — EMOTION RECOGNITION TRAINING")
    print("="*60)
    print(f"Data dir   : {DATA_DIR}")
    print(f"Models dir : {MODELS_DIR}")
    print(f"GPU        : {tf.config.list_physical_devices('GPU')}")

    # ── Load data ─────────────────────────────────────────────────
    print("\n=== Loading datasets ===")
    train_ds, val_ds, test_ds, cw = get_generators(
        DATA_DIR, TARGET_SIZE, BATCH_SIZE
    )

    # ── Build model ───────────────────────────────────────────────
    print("\n=== Building EfficientNetB0 model ===")
    model, base = build_model()
    model.summary()

    mlflow.set_tracking_uri(MLFLOW_DIR)
    mlflow.set_experiment("emotion-recognition")

    # ── Phase 1: Frozen base ──────────────────────────────────────
    print("\n=== Phase 1 — Training top layers only ===")
    with mlflow.start_run(run_name=f"{MODEL_NAME}-phase1"):
        mlflow.log_params({
            "model"      : MODEL_NAME,
            "phase"      : 1,
            "epochs"     : EPOCHS_P1,
            "batch_size" : BATCH_SIZE,
            "base_frozen": True,
            "top_layers" : "GAP→BN→Drop(0.4)→Dense(512)→BN→Drop(0.3)→Dense(256)→Drop(0.2)→Dense(7)"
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
        print(f"\nPhase 1 best val accuracy: {best_p1:.4f}")

    # ── Phase 2: Fine-tune last 40 layers ─────────────────────────
    print("\n=== Phase 2 — Fine-tuning last 40 layers ===")
    with mlflow.start_run(run_name=f"{MODEL_NAME}-phase2"):
        base.trainable = True
        for layer in base.layers[:-40]:
            layer.trainable = False

        trainable_count = sum(1 for l in base.layers if l.trainable)
        print(f"Trainable base layers: {trainable_count}")

        mlflow.log_params({
            "model"          : MODEL_NAME,
            "phase"          : 2,
            "epochs"         : EPOCHS_P2,
            "batch_size"     : BATCH_SIZE,
            "layers_unfrozen": 40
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
        print(f"\nPhase 2 best val accuracy: {best_p2:.4f}")

    # ── Save final model ──────────────────────────────────────────
    final_path = os.path.join(MODELS_DIR, 'efficientnetb0_final.h5')
    model.save(final_path)
    print(f"\nModel saved to: {final_path}")

    # ── Test evaluation ───────────────────────────────────────────
    print("\n=== Evaluating on test set ===")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy : {test_acc:.4f}")
    print(f"Test loss     : {test_loss:.4f}")

    # ── Comparison with MobileNetV2 ───────────────────────────────
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print(f"{'Model':<20} {'Phase1':>8} {'Phase2':>8} {'Test':>8}")
    print(f"{'-'*50}")
    print(f"{'MobileNetV2':<20} {'0.6909':>8} {'0.8526':>8} {'0.6017':>8}")
    print(f"{'EfficientNetB0':<20} {best_p1:>8.4f} {best_p2:>8.4f} {test_acc:>8.4f}")
    print(f"\n🏆 Pick whichever has higher test accuracy")


if __name__ == "__main__":
    train()