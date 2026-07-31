"""
Лабораторная работа №1, Часть 2: GAN для генерации одежды (Fashion-MNIST)
Улучшения: LeakyReLU, BatchNorm, Label Smoothing, нормальная инициализация весов

Классы Fashion-MNIST:
  0 T-shirt/top | 1 Trouser | 2 Pullover | 3 Dress | 4 Coat
  5 Sandal      | 6 Shirt   | 7 Sneaker  | 8 Bag   | 9 Ankle boot
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

LATENT_DIM  = 128   
BATCH_SIZE  = 128
EPOCHS      = 80     
LR          = 0.0002
BETAS       = (0.5, 0.999)
IMAGE_SIZE  = 28 * 28
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOOTH_REAL = 0.9     
CLASS_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal",  "Shirt",   "Sneaker",  "Bag",   "Ankle boot"
]

print(f"Устройство: {DEVICE}")

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5), 
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = torchvision.datasets.FashionMNIST(
    root="./data", train=True, transform=transform, download=True
)
dataloader = torch.utils.data.DataLoader(
    dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

class Generator(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, img_size=IMAGE_SIZE):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(1024, img_size),
            nn.Tanh()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self, img_size=IMAGE_SIZE):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(img_size, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, img):
        return self.model(img)


G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=BETAS)

criterion = nn.BCELoss()

fixed_noise = torch.randn(20, LATENT_DIM, device=DEVICE)

history_G, history_D = [], []


print("обучение Fashion-MNIST GAN")
for epoch in range(1, EPOCHS + 1):
    epoch_loss_G, epoch_loss_D = 0.0, 0.0

    for real_imgs, _ in dataloader:
        bs = real_imgs.size(0)
        real_imgs = real_imgs.view(bs, -1).to(DEVICE)
        real_labels = torch.full((bs, 1), SMOOTH_REAL, device=DEVICE)
        fake_labels = torch.zeros(bs, 1, device=DEVICE)

       
        D.zero_grad()
        out_real = D(real_imgs)
        loss_real = criterion(out_real, real_labels)
        z = torch.randn(bs, LATENT_DIM, device=DEVICE)
        fake_imgs = G(z).detach()
        out_fake = D(fake_imgs)
        loss_fake = criterion(out_fake, fake_labels)
        loss_D = loss_real + loss_fake
        loss_D.backward()
        opt_D.step()

        
        G.zero_grad()
        z = torch.randn(bs, LATENT_DIM, device=DEVICE)
        fake_imgs = G(z)
        out_D = D(fake_imgs)
        loss_G = criterion(out_D, torch.ones(bs, 1, device=DEVICE))
        loss_G.backward()
        opt_G.step()

        epoch_loss_G += loss_G.item()
        epoch_loss_D += loss_D.item()

    avg_G = epoch_loss_G / len(dataloader)
    avg_D = epoch_loss_D / len(dataloader)
    history_G.append(avg_G)
    history_D.append(avg_D)

    if epoch % 10 == 0 or epoch == 1:
        print(f"Эпоха [{epoch:3d}/{EPOCHS}] | Loss_G: {avg_G:.4f} | Loss_D: {avg_D:.4f}")


fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(history_G, label="Generator Loss", color="#9C27B0", linewidth=2)
ax.plot(history_D, label="Discriminator Loss", color="#FF5722", linewidth=2)
ax.set_xlabel("Эпоха", fontsize=13)
ax.set_ylabel("Потери (BCELoss)", fontsize=13)
ax.set_title("График обучения GAN — Fashion-MNIST (одежда)", fontsize=15)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("fashion_loss_curve.png", dpi=150)
plt.show()
print("График сохранён: fashion_loss_curve.png")

G.eval()
with torch.no_grad():
    gen_imgs = G(fixed_noise).cpu().view(-1, 28, 28)
    gen_imgs = (gen_imgs + 1) / 2

fig, axes = plt.subplots(2, 10, figsize=(18, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(gen_imgs[i].numpy(), cmap="gray")
    ax.set_title(f"#{i+1}", fontsize=8)
    ax.axis("off")

plt.suptitle("GAN — 20 сгенерированных изображений одежды (Fashion-MNIST)", fontsize=13)
plt.tight_layout()
plt.savefig("fashion_generated.png", dpi=150, bbox_inches="tight")
plt.show()
print("Примеры сохранены: fashion_generated.png")

#Сравнение с MNIST 

real_imgs_show, real_labels_show = next(iter(dataloader))
real_imgs_show = real_imgs_show[:20].view(-1, 28, 28)
real_imgs_show = (real_imgs_show + 1) / 2   
fig, axes = plt.subplots(2, 10, figsize=(18, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(real_imgs_show[i].numpy(), cmap="gray")
    ax.set_title(CLASS_NAMES[real_labels_show[i].item()], fontsize=7)
    ax.axis("off")

plt.suptitle("Fashion-MNIST — реальные изображения (для сравнения)", fontsize=13)
plt.tight_layout()
plt.savefig("fashion_real_examples.png", dpi=150, bbox_inches="tight")
plt.show()
print("Реальные примеры: fashion_real_examples.png")


