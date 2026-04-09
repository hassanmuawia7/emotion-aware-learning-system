import cv2
import numpy as np
import mediapipe as mp
import albumentations as A
from pathlib import Path


class EmotionPreprocessor:

    EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )
        self.augment_transform = A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.4),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.CoarseDropout(max_holes=4, max_height=20, max_width=20, p=0.3)
        ])

    def detect_and_crop(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb)
        if not results.detections:
            return image
        bbox = results.detections[0].location_data.relative_bounding_box
        h, w = image.shape[:2]
        x  = max(0, int(bbox.xmin * w) - 10)
        y  = max(0, int(bbox.ymin * h) - 10)
        bw = min(w - x, int(bbox.width  * w) + 20)
        bh = min(h - y, int(bbox.height * h) + 20)
        cropped = image[y:y+bh, x:x+bw]
        return cropped if cropped.size > 0 else image

    def preprocess(self, image, augment=False):
        face    = self.detect_and_crop(image)
        resized = cv2.resize(face, self.target_size)
        if augment:
            resized = self.augment_transform(image=resized)['image']
        return resized.astype('float32') / 255.0

    def preprocess_from_path(self, image_path, augment=False):
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        return self.preprocess(image, augment)


if __name__ == "__main__":
    preprocessor = EmotionPreprocessor(target_size=(224, 224))

    test_path = Path("data/raw/fer-2013/train/happy")
    images = list(test_path.glob("*.jpg"))

    if not images:
        print("No images found — check path")
    else:
        result = preprocessor.preprocess_from_path(images[0], augment=True)
        if result is not None:
            print(f"Success! Shape: {result.shape}")
            print(f"Min: {result.min():.3f}, Max: {result.max():.3f}")
        else:
            print("Preprocessing failed")