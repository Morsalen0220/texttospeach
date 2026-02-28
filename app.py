import os
import tempfile

import gradio as gr
from dotenv import load_dotenv

from yapper import GroqEnhancer, Yapper
from yapper.speaker import PiperSpeaker


load_dotenv()


def build_yapper(use_groq: bool) -> Yapper:
    if use_groq:
        key = os.getenv("GROQ_KEY") or os.getenv("groq_key")
        if not key:
            raise RuntimeError("GROQ_KEY is not set")
        return Yapper(enhancer=GroqEnhancer(api_key=key))
    return Yapper()


def synthesize(text: str, use_groq: bool):
    text = (text or "").strip()
    if not text:
        return None, "Please enter text"

    yapper = build_yapper(use_groq)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        out_path = tmp.name

    if isinstance(yapper.speaker, PiperSpeaker):
        final_text = text if not use_groq else yapper.enhancer.enhance(text)
        yapper.speaker.text_to_wave(final_text, out_path)
        return out_path, final_text

    yapper.speaker.text_to_wave(text, out_path)
    return out_path, text


demo = gr.Interface(
    fn=synthesize,
    inputs=[
        gr.Textbox(lines=4, label="Input Text", placeholder="Type text to speak..."),
        gr.Checkbox(value=False, label="Use Groq Enhancer"),
    ],
    outputs=[
        gr.Audio(type="filepath", label="Generated Speech"),
        gr.Textbox(label="Spoken Text"),
    ],
    title="Yapper TTS",
    description="Convert text to speech with optional Groq enhancement.",
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "10000")))