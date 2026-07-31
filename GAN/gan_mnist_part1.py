"""
Лабораторная работа №1, Часть 1: GAN для генерации цифр MNIST
Улучшения: LeakyReLU, BatchNorm, Label Smoothing, нормальная инициализация весов
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os

LATENT_DIM   = 100    
BATCH_SIZE   = 128
EPOCHS       = 50
LR           = 0.0002
BETAS        = (0.5, 0.999)  
IMAGE_SIZE   = 28 * 28        # MNIST: 28×28 → 784
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOOTH_REAL  = 0.9          
SMOOTH_FAKE  = 0.0          


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))   # в [-1, 1]
])

dataset = torchvision.datasets.MNIST(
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
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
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
            nn.Linear(256, 1),
            nn.Sigmoid()                  
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, img):
        return self.model(img)


G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=BETAS)

criterion = nn.BCELoss()


fixed_noise = torch.randn(16, LATENT_DIM, device=DEVICE)

history_G, history_D = [], []

print("обучение MNIST GAN")
for epoch in range(1, EPOCHS + 1):
    epoch_loss_G, epoch_loss_D = 0.0, 0.0
    for batch_idx, (real_imgs, _) in enumerate(dataloader):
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
        out_fake_G = D(fake_imgs)
        loss_G = criterion(out_fake_G, torch.ones(bs, 1, device=DEVICE))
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

print("Обучение завершено!")

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(history_G, label="Generator Loss", color="#2196F3", linewidth=2)
ax.plot(history_D, label="Discriminator Loss", color="#F44336", linewidth=2)
ax.set_xlabel("Эпоха", fontsize=13)
ax.set_ylabel("Потери (BCELoss)", fontsize=13)
ax.set_title("График обучения GAN — MNIST (цифры)", fontsize=15)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("mnist_loss_curve.png", dpi=150)
plt.show()
print("График сохранён: mnist_loss_curve.png")

G.eval()
with torch.no_grad():
    noise = torch.randn(20, LATENT_DIM, device=DEVICE)
    generated = G(noise).cpu().view(-1, 28, 28)
    # Денормализация: [-1,1] → [0,1]
    generated = (generated + 1) / 2

fig, axes = plt.subplots(2, 10, figsize=(18, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(generated[i].numpy(), cmap="gray")
    ax.axis("off")

plt.suptitle("GAN — 20 сгенерированных цифр (MNIST)", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("mnist_generated_digits.png", dpi=150, bbox_inches="tight")
plt.show()
print("Примеры сохранены: mnist_generated_digits.png")

with torch.no_grad():
    imgs_fixed = G(fixed_noise).cpu().view(-1, 28, 28)
    imgs_fixed = (imgs_fixed + 1) / 2

fig, axes = plt.subplots(2, 8, figsize=(16, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(imgs_fixed[i].numpy(), cmap="gray")
    ax.axis("off")
plt.suptitle(f"GAN — финальные результаты (эпоха {EPOCHS})", fontsize=13)
plt.tight_layout()
plt.savefig("mnist_final_fixed.png", dpi=150, bbox_inches="tight")
plt.show()
print("Финальные результаты: mnist_final_fixed.png")
