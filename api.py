# api.py
# api.py
from fastapi import FastAPI, Query
from pydantic import BaseModel
import os

from inference import GANService, DiffusionService, EBMService

# ===============================

CKPT_PATH = os.getenv("GAN_CKPT", "runs/ckpt/generator_e10.pth")

app = FastAPI(title="MNIST Image Generation API", version="2.0")


gan_service = GANService(CKPT_PATH)
diffusion_service = DiffusionService()
ebm_service = EBMService()

# ===============================


class GenerateResponse(BaseModel):
    """Original GAN grid image response"""
    n: int
    seed: int | None = None
    image_base64: str  # data:image/png;base64,...

class ImageResponse(BaseModel):
    """General response for a single image (used for Diffusion / EBM)"""
    seed: int | None = None
    image_base64: str  # data:image/png;base64,...

# ===============================


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gan_ckpt": CKPT_PATH,
        "services": ["gan", "diffusion", "ebm"],
    }

# ===============================


@app.get("/generate", response_model=GenerateResponse)
def generate(
    n: int = Query(16, ge=1, le=100),
    seed: int | None = Query(None, description="Optional, fix the random seed"),
    nrow: int | None = Query(None, description="Number of images per row in the grid, default is sqrt(n)"),
):
    """
    Generate n MNIST images using the trained GAN and compose them into a single grid image.
    """
    img_b64 = gan_service.sample_grid_b64(n=n, seed=seed, nrow=nrow)
    return GenerateResponse(n=n, seed=seed, image_base64=img_b64)

# ===============================


class DiffusionRequest(BaseModel):
    prompt: str | None = None          
    num_steps: int = 10                
    seed: int | None = None           

@app.post("/diffusion_generate", response_model=ImageResponse)
def diffusion_generate(req: DiffusionRequest):
    """
    Generate an image using the toy diffusion model.

    Implement later in inference.py:
    diffusion_service.sample_image_b64(prompt, num_steps, seed)
    """
    img_b64 = diffusion_service.sample_image_b64(
        prompt=req.prompt,
        num_steps=req.num_steps,
        seed=req.seed,
    )
    return ImageResponse(seed=req.seed, image_base64=img_b64)

# ===============================
# 3. Energy-Based Model 

class EBMRequest(BaseModel):
    num_steps: int = 30                # Langevin / gradient update
    step_size: float = 0.1             
    noise_scale: float = 0.01          
    seed: int | None = None

@app.post("/ebm_generate", response_model=ImageResponse)
def ebm_generate(req: EBMRequest):
    """
    Generate an image using a toy Energy-Based Model (EBM) via gradient descent on the input image.

    Implementation to be added later in inference.py:
    ebm_service.sample_image_b64(num_steps, step_size, noise_scale, seed)
    """
    img_b64 = ebm_service.sample_image_b64(
        num_steps=req.num_steps,
        step_size=req.step_size,
        noise_scale=req.noise_scale,
        seed=req.seed,
    )
    return ImageResponse(seed=req.seed, image_base64=img_b64)

