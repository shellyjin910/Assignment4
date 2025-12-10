# inference.py
from io import BytesIO
import base64
import torch
from torchvision.utils import make_grid
from models import Generator


# ==========================
# Common utility: tensor -> base64 PNG
# ==========================
def tensor_to_png_base64(img: torch.Tensor) -> str:
    """
    Convert a single image tensor to a base64-encoded PNG string.
    Supports shapes (H, W), (1, H, W), and (C, H, W).
    Assumes pixel values are roughly in [-1, 1] or [0, 1], and normalizes to [0, 1] automatically.
    """
    from torchvision.transforms.functional import to_pil_image

    img = img.detach().cpu()

    # Ensure shape is (C, H, W)
    if img.ndim == 2:           # (H, W)
        img = img.unsqueeze(0)  # -> (1, H, W)
    elif img.ndim == 3:
        pass
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    # Simple normalization to [0, 1]
    img_min = img.min()
    img_max = img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = torch.zeros_like(img)

    pil = to_pil_image(img)
    buf = BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


# ==========================
# 1. Original GANService (unchanged)
# ==========================
class GANService:
    def __init__(self, ckpt_path: str, z_dim: int = 100, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.z_dim = z_dim
        self.G = Generator(z_dim).to(self.device).eval()
        state = torch.load(ckpt_path, map_location=self.device)
        self.G.load_state_dict(state)

    @torch.inference_mode()
    def sample_grid_b64(self, n: int = 16, seed: int | None = None, nrow: int | None = None) -> str:
        """
        Generate n fake 28x28 images, stitch them into a grid, and return a base64-encoded PNG.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        z = torch.randn(n, self.z_dim, device=self.device)
        imgs = self.G(z).cpu()
        grid = make_grid(imgs, nrow=nrow or int(n**0.5), normalize=True, value_range=(-1, 1))

        # 转为 PNG 的 bytes
        from torchvision.transforms.functional import to_pil_image
        pil = to_pil_image(grid)
        buf = BytesIO()
        pil.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"


# ==========================
# 2. DiffusionService (new in Assignment 4)
# ==========================
class DiffusionService:
    """
    A highly simplified toy diffusion model:
    - Start from pure noise x_T
    - Perform num_steps reverse “denoising” steps: x <- x - alpha * x + noise
    This is only to demonstrate the idea of “multi-step updates” and does not rely on a trained UNet.
    """

    def __init__(self, image_size: int = 28, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size

    def sample_image_b64(
        self,
        prompt: str | None = None,
        num_steps: int = 10,
        seed: int | None = None,
    ) -> str:
        """
        Generate a 1x28x28 grayscale image and return it as a base64-encoded PNG.
        This is just a toy example, so the prompt is not actually used; it is kept only for API compatibility.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

        # x_T ~ N(0, 1)
        x = torch.randn(1, 1, self.image_size, self.image_size, device=self.device)

        # Simple reverse “denoising” process
        for t in range(num_steps):
            # Gradually reduce noise as the step index decreases
            step_alpha = 0.1  
            noise_scale = 0.1 * (num_steps - t) / num_steps

            noise = torch.randn_like(x) * noise_scale
         
            x = x - step_alpha * x + noise

        # Output a single image (take the 0-th in the batch)
        img = x[0, 0]  # (H, W)
        return tensor_to_png_base64(img)


# ==========================
# 3. EBMService (new in Assignment 4, with gradient updates)
# ==========================
class EBMService:
    """
    A toy Energy-Based Model (EBM) example:
    - Define a simple energy function E(x) = mean((x - m)^2)
    - Start from random noise and treat x as the tensor to optimize (requires_grad=True)
    - Use gradient descent + Langevin noise to update in image space.
    Key idea: we do not update model parameters; instead, we update the “input image” itself.
    """

    def __init__(self, image_size: int = 28, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        
        self.target_mean = 0.3

    def energy(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simple energy function: E(x) = mean((x - target_mean)^2)
        Smaller values indicate being “closer” to the target distribution.
        """
        return ((x - self.target_mean) ** 2).mean()

    def sample_image_b64(
        self,
        num_steps: int = 30,
        step_size: float = 0.1,
        noise_scale: float = 0.01,
        seed: int | None = None,
    ) -> str:
        """
        Use Langevin dynamics to perform gradient updates in image space,
        starting from random noise to generate a single image.
        """
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

         # Initial image: pure noise, with gradients enabled
        x = torch.randn(1, 1, self.image_size, self.image_size, device=self.device, requires_grad=True)

        for _ in range(num_steps):
            # 1. Compute energy
            E = self.energy(x)

            # 2. Compute gradient with respect to x (not parameters)
            E.backward()

            # 3. Gradient descent + noise (Langevin dynamics)
            with torch.no_grad():
                # x <- x - step_size * dE/dx + noise
                grad = x.grad
                x = x - step_size * grad

                if noise_scale > 0.0:
                    x = x + noise_scale * torch.randn_like(x)

                # Clamp to [-1, 1] to avoid numerical explosion
                x.clamp_(-1.0, 1.0)

            # 4. Detach and re-enable gradients for the next step
            x = x.detach().requires_grad_(True)

        img = x[0, 0]  # (H, W)
        return tensor_to_png_base64(img)

