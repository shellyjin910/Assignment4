# train_gan.py
import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils as vutils
from tqdm import tqdm

from models import Generator, Discriminator, init_weights


def main():
    # ----------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z_dim = 100
    batch_size = 128
    lr = 2e-4
    betas = (0.5, 0.999)
    epochs = 10
    sample_every = 200  
    out_dir = Path("runs")
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_set = datasets.MNIST(root="./data", train=True, transform=tfm, download=True)
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    # ---------------------------------------------
    G = Generator(z_dim).to(device)
    D = Discriminator().to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=betas)
    criterion = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(64, z_dim, device=device)

    global_step = 0
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")
        for real, _ in pbar:
            real = real.to(device)
            bsz = real.size(0)

            # ===== 1) Train D =====
            z = torch.randn(bsz, z_dim, device=device)
            fake = G(z).detach()

            D_real = D(real)
            D_fake = D(fake)

            real_targets = torch.ones(bsz, device=device)
            fake_targets = torch.zeros(bsz, device=device)

            loss_D_real = criterion(D_real, real_targets)
            loss_D_fake = criterion(D_fake, fake_targets)
            loss_D = loss_D_real + loss_D_fake

            opt_D.zero_grad(set_to_none=True)
            loss_D.backward()
            opt_D.step()

            # ===== 2) Train G (non-saturating) =====
            z = torch.randn(bsz, z_dim, device=device)
            fake = G(z)
            D_fake_for_G = D(fake)

            loss_G = criterion(D_fake_for_G, real_targets)

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            pbar.set_postfix(loss_D=f"{loss_D.item():.3f}", loss_G=f"{loss_G.item():.3f}")

         
            if global_step % sample_every == 0:
                with torch.no_grad():
                    fake_fixed = G(fixed_z).cpu()
                grid = vutils.make_grid(fake_fixed, nrow=8, normalize=True, value_range=(-1, 1))
                vutils.save_image(grid, out_dir / "samples" / f"step_{global_step:07d}.png")
            global_step += 1

      
        torch.save(G.state_dict(), out_dir / "ckpt" / f"generator_e{epoch}.pth")
        torch.save(D.state_dict(), out_dir / "ckpt" / f"discriminator_e{epoch}.pth")
        with torch.no_grad():
            grid = vutils.make_grid(G(fixed_z).cpu(), nrow=8, normalize=True, value_range=(-1, 1))
            vutils.save_image(grid, out_dir / "samples" / f"epoch_{epoch:03d}.png")

    print("Training finished.")


if __name__ == "__main__":

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    os.environ["PYTHONHASHSEED"] = "42"
    main()
