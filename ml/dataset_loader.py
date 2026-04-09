import os
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import image_dataset_from_directory
import tensorflow as tf

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def make_tf_dataset(directory, target_size, batch_size, augment=False):
    dataset = image_dataset_from_directory(
        directory,
        labels='inferred',
        label_mode='categorical',
        class_names=EMOTION_LABELS,
        image_size=target_size,
        batch_size=batch_size,
        shuffle=augment
    )
    dataset = dataset.map(
        lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    if augment:
        augmentation_layer = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomBrightness(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])
        dataset = dataset.map(
            lambda x, y: (augmentation_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    return dataset.prefetch(tf.data.AUTOTUNE)


def compute_weights(directory):
    labels = []
    for idx, emotion in enumerate(EMOTION_LABELS):
        folder = os.path.join(directory, emotion)
        if os.path.exists(folder):
            count = len([
                f for f in os.listdir(folder)
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))
            ])
            labels.extend([idx] * count)
    labels = np.array(labels)
    weights = compute_class_weight('balanced',
                                   classes=np.unique(labels),
                                   y=labels)
    return dict(enumerate(weights))


def get_generators(data_dir, target_size=(224, 224), batch_size=64):
    datasets_train = []
    datasets_val   = []
    datasets_test  = []

    # ── FER2013 ──────────────────────────────────────────────
    fer = os.path.join(data_dir, 'fer-2013')
    if os.path.exists(fer):
        print("\nLoading FER2013...")
        fer_train = os.path.join(fer, 'train')
        fer_test  = os.path.join(fer, 'test')

        normalize = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)

        train_ds = image_dataset_from_directory(
            fer_train, labels='inferred', label_mode='categorical',
            class_names=EMOTION_LABELS, image_size=target_size,
            batch_size=batch_size, shuffle=True,
            validation_split=0.15, subset='training', seed=42
        )
        val_ds = image_dataset_from_directory(
            fer_train, labels='inferred', label_mode='categorical',
            class_names=EMOTION_LABELS, image_size=target_size,
            batch_size=batch_size, shuffle=False,
            validation_split=0.15, subset='validation', seed=42
        )
        datasets_train.append(train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE))
        datasets_val.append(val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE))
        datasets_test.append(make_tf_dataset(fer_test, target_size, batch_size))
        print("FER2013 loaded.")

    # ── RAF-DB ───────────────────────────────────────────────
    raf_train = os.path.join(data_dir, 'raf-db', 'DATASET', 'train')
    raf_test  = os.path.join(data_dir, 'raf-db', 'DATASET', 'test')

    if os.path.exists(raf_train):
        print("\nLoading RAF-DB...")
        normalize = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)

        train_ds = image_dataset_from_directory(
            raf_train, labels='inferred', label_mode='categorical',
            class_names=EMOTION_LABELS, image_size=target_size,
            batch_size=batch_size, shuffle=True,
            validation_split=0.15, subset='training', seed=42
        )
        val_ds = image_dataset_from_directory(
            raf_train, labels='inferred', label_mode='categorical',
            class_names=EMOTION_LABELS, image_size=target_size,
            batch_size=batch_size, shuffle=False,
            validation_split=0.15, subset='validation', seed=42
        )
        datasets_train.append(train_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE))
        datasets_val.append(val_ds.map(normalize, num_parallel_calls=tf.data.AUTOTUNE))
        datasets_test.append(make_tf_dataset(raf_test, target_size, batch_size))
        print("RAF-DB loaded.")

    # ── Combine ──────────────────────────────────────────────
    if not datasets_train:
        raise ValueError("No datasets found! Check data_dir path.")

    train_ds = datasets_train[0]
    val_ds   = datasets_val[0]
    test_ds  = datasets_test[0]

    for ds in datasets_train[1:]:
        train_ds = train_ds.concatenate(ds)
    for ds in datasets_val[1:]:
        val_ds = val_ds.concatenate(ds)
    for ds in datasets_test[1:]:
        test_ds = test_ds.concatenate(ds)

    cw = compute_weights(os.path.join(data_dir, 'fer-2013', 'train'))
    print(f"\nClass weights: {cw}")

    return train_ds, val_ds, test_ds, cw