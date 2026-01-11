import argparse
import torch
from PIL import Image
import torchvision.transforms as T

from md_cnn import MicroDopplerCNN


def load_image(path):
    img = Image.open(path).convert("L")

    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])

    return transform(img).unsqueeze(0)  # (1,1,256,256)


def load_state(model_path, device):
    # warning azaltma (desteklemeyen sürümde fallback)
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(model_path, map_location=device)


def predict(image_path, model_path="micro_doppler_cnn_best.pt", threshold=0.45):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MicroDopplerCNN(num_classes=2, pretrained=False, freeze_backbone=False).to(device)
    state = load_state(model_path, device)
    model.load_state_dict(state)
    model.eval()

    x = load_image(image_path).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        p_scoliosis = probs[1].item()

    label = "Scoliosis" if p_scoliosis >= threshold else "Healthy"

    print("\n===== Prediction Result =====")
    print(f"File : {image_path}")
    print(f"Scoliosis Probability : {p_scoliosis:.3f}")
    print(f"Threshold            : {threshold:.2f}")
    print(f"Predicted Class      : {label}\n")

    return label, p_scoliosis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Micro-Doppler Prediction")
    parser.add_argument("--img", type=str, required=True, help="PNG dosya yolu")
    parser.add_argument("--model", type=str, default="micro_doppler_cnn_best.pt", help="Model dosyası")
    parser.add_argument("--threshold", type=float, default=0.45, help="p(scoliosis)>=T => scoliosis")

    args = parser.parse_args()
    predict(args.img, args.model, args.threshold)
