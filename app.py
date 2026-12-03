"""Local Ollama chat. Run ``python app.py`` and open http://127.0.0.1:7860."""

import os
import sys
from pathlib import Path

try:
    import gradio as gr
    import ollama
except ModuleNotFoundError as exc:
    project_venv = Path(__file__).parent / ".venv"
    venv_python = project_venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv_python.is_file() and Path(sys.executable).absolute() != venv_python.absolute():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])
    raise SystemExit(
        "Missing packages. Run: python -m pip install 'gradio>=6,<7' 'ollama>=0.6,<1'"
    ) from exc


DEFAULT_MODEL = "gemma3n:e2b"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
client = ollama.Client(host=OLLAMA_HOST)


def refresh_models(current_model=None):
    """Return installed model choices and a useful connection status."""
    try:
        models = sorted(
            model.model
            for model in client.list().models
            if model.model and "completion" in client.show(model.model).capabilities
        )
    except Exception as exc:
        return gr.update(choices=[], value=None), (
            f"Cannot reach Ollama at {OLLAMA_HOST}: {exc}. Start Ollama and refresh models."
        )

    if not models:
        return gr.update(choices=[], value=None), (
            "No chat models found. Run `ollama pull gemma4:e2b`, then refresh models."
        )

    selected = current_model if current_model in models else (
        DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
    )
    return gr.update(choices=models, value=selected), f"Connected to Ollama at {OLLAMA_HOST}."


def chat_fn(message, history, model_name, system_prompt, temperature):
    """Stream one turn while keeping only completed turns as model context."""
    history = history or []
    if not message or not message.strip():
        yield history, message, "Enter a message to send."
        return
    if not model_name:
        yield history, message, "Select an installed model first."
        return

    message = message.strip()
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.extend(
        {"role": item["role"], "content": item["content"]}
        for item in history
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str)
    )
    messages.append({"role": "user", "content": message})

    partial = ""
    pending = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ""},
    ]
    yield pending, "", "Generating…"
    try:
        for chunk in client.chat(
            model=model_name,
            messages=messages,
            stream=True,
            options={"temperature": temperature},
        ):
            content = chunk.message.content or ""
            if content:
                partial += content
                yield pending[:-1] + [{"role": "assistant", "content": partial}], "", "Generating…"
    except Exception as exc:
        yield history, message, f"Ollama request failed: {exc}"
        return

    if not partial:
        yield history, message, "The model returned no text. Try again."
    else:
        yield pending[:-1] + [{"role": "assistant", "content": partial}], "", "Ready."


with gr.Blocks(title="Ollama Local Chat") as demo:
    gr.Markdown("# Ollama Local Chat")
    with gr.Row():
        model = gr.Dropdown(label="Installed model", choices=[], interactive=True, scale=4)
        refresh = gr.Button("Refresh models", scale=1)
    status = gr.Markdown("Connecting to Ollama…")
    with gr.Accordion("Chat settings", open=False):
        system_prompt = gr.Textbox(
            label="System prompt", value="You are a helpful assistant.", lines=3
        )
        temperature = gr.Slider(0, 1, value=0.7, step=0.05, label="Temperature")
    chatbot = gr.Chatbot(label="Conversation", height=500)
    user_input = gr.Textbox(
        label="Your message", placeholder="Type a message and press Enter…", lines=3
    )
    with gr.Row():
        send = gr.Button("Send", variant="primary")
        stop = gr.Button("Stop")
        clear = gr.Button("Clear chat")

    demo.load(refresh_models, inputs=model, outputs=[model, status])
    refresh.click(refresh_models, inputs=model, outputs=[model, status])
    inputs = [user_input, chatbot, model, system_prompt, temperature]
    outputs = [chatbot, user_input, status]
    send_event = send.click(chat_fn, inputs=inputs, outputs=outputs)
    submit_event = user_input.submit(chat_fn, inputs=inputs, outputs=outputs)
    stop.click(
        lambda: "Stopped.", outputs=status, cancels=[send_event, submit_event], queue=False
    )
    clear.click(
        lambda: ([], "", "Chat cleared."),
        outputs=outputs,
        cancels=[send_event, submit_event],
        queue=False,
    )


if __name__ == "__main__":
    demo.launch(
        auth=(
            os.getenv("CHAT_USERNAME", "DaveDB"),
            os.getenv("CHAT_PASSWORD", "enedetto"),
        ),
        server_name="127.0.0.1",
        share=True,
    )
