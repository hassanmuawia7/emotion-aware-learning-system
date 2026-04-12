import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2

EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

class EmotionInference:

    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model  = self._build_and_load(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]
            )
        ])
        print(f"Model loaded on: {self.device}")

    def _build_and_load(self, path):
        # Rebuild exact same architecture used in training
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, 7
        )
        model.load_state_dict(
            torch.load(path, map_location=self.device)
        )
        model.to(self.device)
        model.eval()
        return model

    def predict(self, frame_bgr):
        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil    = Image.fromarray(rgb)
        tensor = self.transform(pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probs   = torch.softmax(outputs, dim=1).cpu().numpy()[0]

        idx = int(np.argmax(probs))
        return {
            'emotion':       EMOTION_LABELS[idx],
            'confidence':    round(float(probs[idx]), 4),
            'probabilities': [round(float(p), 4) for p in probs]
        }


if __name__ == "__main__":
    import sys

    model_path = 'ml/models/best_stage3.pth'
    infer = EmotionInference(model_path)

    if len(sys.argv) > 1:
        # Test with image file: python -m ml.inference path/to/image.jpg
        frame = cv2.imread(sys.argv[1])
        if frame is None:
            print("Image not found")
        else:
            result = infer.predict(frame)
            print(f"Emotion:    {result['emotion']}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"All probs:  {dict(zip(EMOTION_LABELS, result['probabilities']))}")
    else:
        # Test with webcam
        print("Opening webcam — press Q to quit")
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = infer.predict(frame)
            label  = f"{result['emotion']} ({result['confidence']:.2%})"
            cv2.putText(frame, label, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('Emotion Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()