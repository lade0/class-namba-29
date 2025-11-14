from torchvision import models, transforms
from PIL import Image
import torch

# Load a small image recognition model (very fast)
model = models.resnet50(pretrained=True)
model.eval()

# List of labels for ImageNet classes
import urllib.request
labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
labels = urllib.request.urlopen(labels_url).read().decode("utf-8").split("\n")

# Transform image into model format
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

def caption_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_t = transform(image)
    batch_t = torch.unsqueeze(img_t, 0)

    with torch.no_grad():
        out = model(batch_t)

    _, index = torch.max(out, 1)
    caption = labels[index]
    return f"This image likely contains: {caption}"

image_path = input("Enter image filename (e.g., test.jpg): ")
caption = caption_image(image_path)

print("\nCaption:", caption)
