import gradio as gr
import torch
import numpy as np
import random
from diffusers import DiffusionPipeline

# -------------------------------
# Device setup
# -------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if device == "cuda" else torch.float32

# -------------------------------
# Load Stable Diffusion Model
# -------------------------------
MODEL_ID = "stabilityai/sdxl-turbo"

pipe = DiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch_dtype
)
pipe = pipe.to(device)

MAX_SEED = np.iinfo(np.int32).max

# -------------------------------
# Inference function
# -------------------------------
def generate_image(
    prompt,
    negative_prompt,
    seed,
    randomize_seed,
    width,
    height,
    guidance_scale,
    steps
):
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        guidance_scale=guidance_scale,
        num_inference_steps=steps,
        generator=generator,
    ).images[0]

    return image, seed

# -------------------------------
# Gradio UI
# -------------------------------
with gr.Blocks() as demo:
    gr.Markdown("# 🎨 AI Text-to-Image Generator")
    gr.Markdown("Generate images from text using Stable Diffusion")

    with gr.Row():
        prompt = gr.Textbox(
            label="Prompt",
            placeholder="Describe the image you want to generate"
        )

    negative_prompt = gr.Textbox(
        label="Negative Prompt",
        placeholder="What should NOT appear in the image",
        visible=False
    )

    with gr.Row():
        seed = gr.Slider(0, MAX_SEED, step=1, value=0, label="Seed")
        randomize_seed = gr.Checkbox(value=True, label="Randomize Seed")

    with gr.Row():
        width = gr.Slider(256, 1024, step=32, value=512, label="Width")
        height = gr.Slider(256, 1024, step=32, value=512, label="Height")

    with gr.Row():
        guidance_scale = gr.Slider(0.0, 10.0, step=0.1, value=0.0, label="Guidance Scale")
        steps = gr.Slider(1, 10, step=1, value=2, label="Inference Steps")

    run_btn = gr.Button("Generate 🚀")
    output = gr.Image(label="Generated Image")

    run_btn.click(
        fn=generate_image,
        inputs=[
            prompt,
            negative_prompt,
            seed,
            randomize_seed,
            width,
            height,
            guidance_scale,
            steps
        ],
        outputs=[output, seed]
    )

if __name__ == "__main__":
    demo.launch()
