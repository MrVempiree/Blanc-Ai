"""Blanc-Ai Hugging Face Space demo (prepared, not yet published).

Honest note: Blanc-Ai is a 10.04M-parameter learning model trained
from scratch, checkpoint step 2,400. Generated samples are still
weak and often garbled. This demo exists so anyone can try the real
model and see its current limits — it is not an expert assistant.

The demo downloads blanc_nano.npz, vocab.json, and config.json (if
present) from the model repo MrVempiree/Blanc-Ai on first start, then
generates with NumPy on CPU.
"""
import gradio as gr
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from blanc_ai import load_model

MODEL_REPO = "MrVempiree/Blanc-Ai"

_weights = hf_hub_download(MODEL_REPO, "blanc_nano.npz")
_vocab = hf_hub_download(MODEL_REPO, "vocab.json")
try:
    _config = hf_hub_download(MODEL_REPO, "config.json")
except EntryNotFoundError:
    _config = None
_model = load_model(_weights, _vocab, _config)


def generate(prompt, max_new_tokens, temperature, seed):
    if not prompt.strip():
        return "Please type a prompt first."
    seed_val = int(seed) if seed is not None else 3
    text = _model.generate(
        f"user: {prompt.strip()} blanc:",
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        seed=seed_val,
    )
    return text or "(empty generation — the model is still learning)"


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="xss kya hota hai?"),
        gr.Slider(5, 80, value=40, step=1, label="Max new tokens"),
        gr.Slider(0.0, 1.5, value=0.8, step=0.1, label="Temperature (0 = greedy)"),
        gr.Number(value=3, precision=0, label="Seed"),
    ],
    outputs=gr.Textbox(label="Blanc-Ai output (weak samples expected)"),
    title="Blanc-Ai — 10.04M model trained from scratch",
    description=(
        "Learning model by Lavish Gangwar, checkpoint step 2,400, "
        "train loss 4.02 / held-out test loss 4.08. Samples are still "
        "weak and often garbled — this is an honest demo, not an expert."
    ),
    examples=[
        ["tum kaun ho bhai?", 40, 0.8, 3],
        ["xss kya hota hai?", 40, 0.8, 3],
        ["bug report kaise likhu?", 40, 0.8, 3],
    ],
)

if __name__ == "__main__":
    demo.launch()
