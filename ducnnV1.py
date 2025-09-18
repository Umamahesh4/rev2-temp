import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import cv2

# -----------------------
# DnCNN
# -----------------------
class DnCNN(nn.Module):
    def __init__(self, channels=3, num_of_layers=20, features=64):
        super(DnCNN, self).__init__()
        layers = []
        # First layer
        layers.append(nn.Conv2d(channels, features, kernel_size=3, padding=1, bias=False))
        layers.append(nn.ReLU(inplace=True))
        # Middle layers
        for _ in range(num_of_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        # Last layer
        layers.append(nn.Conv2d(features, channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        out = self.dncnn(x)
        return x - out  # Residual learning

# -----------------------
# Load model
# -----------------------
model = DnCNN(channels=3, num_of_layers=20)
model.load_state_dict(torch.load(
    "best_dncnn.pth",
    map_location="cpu"
))
model.eval()

transform = transforms.Compose([transforms.ToTensor()])

# -----------------------
# Evaluate function
# -----------------------
def evaluate_no_gt(noisy_path, show_images=True):
    # Load and preprocess noisy image
    noisy_img = Image.open(noisy_path).convert("RGB")
    plt.imshow(noisy_img)
    noisy_img = noisy_img.resize((128, 128))
    noisy_tensor = transform(noisy_img).unsqueeze(0)

    # Pass through model
    with torch.no_grad():
        denoised_tensor = model(noisy_tensor)
    denoised_tensor = torch.clamp(denoised_tensor, 0, 1)

    if show_images:
        # Convert to numpy for visualization
        denoised_img = denoised_tensor.squeeze().permute(1, 2, 0).cpu().numpy()
        plt.figure(figsize=(4, 4))
        plt.imshow(denoised_img)
        plt.axis("off")
        plt.show()

# -----------------------
# Run
# -----------------------
evaluate_no_gt("testImages/1.png")
