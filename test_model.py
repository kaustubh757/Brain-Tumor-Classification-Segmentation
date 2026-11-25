import torch
from models.resunet import ResUNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ResUNet().to(device)
x = torch.randn(2, 1, 256, 256).to(device)

with torch.no_grad():
    output = model(x)

print("Input :", x.shape)
print("Output:", output.shape)
print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)
