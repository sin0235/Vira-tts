import multiprocessing as mp
import json
import os
import shutil
import threading
import time

import gradio as gr
from huggingface_hub import snapshot_download

from mira.utils import split_text

# Model config
HF_MODEL_ID = "dolly-vn/Vira-TTS"
MODEL_PATH = "model_pretrained"
SAMPLE_RATE = 48000
REQUIRED_MODEL_FILES = (
    "added_tokens.json",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
REQUIRED_CUSTOM_TOKENS = (
    "speech_token_0",
    "speech_token_1",
    "context_token_0",
    "context_token_1",
)

_mira_tts = None
_model_lock = threading.Lock()


def has_required_token(token_map: dict, token_name: str) -> bool:
    """Accept both plain and wrapped HF token spellings."""
    return token_name in token_map or f"<|{token_name}|>" in token_map


def download_model_if_needed():
    """Download or repair the local model snapshot from HuggingFace."""
    snapshot_valid, reason = validate_model_snapshot(MODEL_PATH)
    missing_files = [
        filename for filename in REQUIRED_MODEL_FILES
        if not os.path.isfile(os.path.join(MODEL_PATH, filename))
    ]

    if not os.path.exists(MODEL_PATH) or not os.listdir(MODEL_PATH) or missing_files or not snapshot_valid:
        print(f"📥 Downloading model from HuggingFace: {HF_MODEL_ID}...")
        if missing_files:
            print(f"⚠️ Missing model files: {', '.join(missing_files)}")
        if reason:
            print(f"⚠️ {reason}")
        if os.path.isdir(MODEL_PATH):
            shutil.rmtree(MODEL_PATH, ignore_errors=True)
        snapshot_download(
            repo_id=HF_MODEL_ID,
            local_dir=MODEL_PATH,
            local_dir_use_symlinks=False
        )
        snapshot_valid, reason = validate_model_snapshot(MODEL_PATH)
        if not snapshot_valid:
            raise RuntimeError(
                f"Downloaded model snapshot is still invalid: {reason}. "
                "Please delete model_pretrained and try downloading again."
            )
        print("✅ Model downloaded!")
    else:
        print(f"✅ Model found at: {MODEL_PATH}")


def validate_model_snapshot(model_path: str) -> tuple[bool, str]:
    """Check that the local snapshot contains the custom TTS token definitions."""
    if not os.path.isdir(model_path) or not os.listdir(model_path):
        return False, "Model snapshot is missing or empty."

    for filename in REQUIRED_MODEL_FILES:
        if not os.path.isfile(os.path.join(model_path, filename)):
            return False, f"Model snapshot is missing required file {filename}."

    added_tokens_path = os.path.join(model_path, "added_tokens.json")
    try:
        with open(added_tokens_path, "r", encoding="utf-8") as f:
            added_tokens = json.load(f)
    except Exception as error:
        return False, f"Cannot read added_tokens.json: {error}"

    missing_tokens = [token for token in REQUIRED_CUSTOM_TOKENS if not has_required_token(added_tokens, token)]
    if missing_tokens:
        return False, (
            "Tokenizer snapshot is missing required custom tokens: "
            + ", ".join(missing_tokens)
        )

    return True, ""


def get_model():
    """Lazy-load MiraTTS to avoid multiprocessing spawn issues on Colab."""
    global _mira_tts

    if _mira_tts is not None:
        return _mira_tts

    with _model_lock:
        if _mira_tts is None:
            from mira.model import MiraTTS

            download_model_if_needed()
            print("🔄 Loading Vira-TTS...")
            _mira_tts = MiraTTS(MODEL_PATH)
            print(f"✅ Model loaded! Backend: {_mira_tts.backend}")

    return _mira_tts


def generate_speech(text: str, reference_audio: str):
    """Generate speech from text using reference audio for voice cloning."""

    if not text.strip():
        return None, "Vui lòng nhập văn bản."

    if reference_audio is None:
        return None, "Vui lòng upload file audio tham chiếu."

    try:
        mira_tts = get_model()

        # Encode reference audio
        context_tokens = mira_tts.encode_audio(reference_audio)

        # Split text into sentences
        sentences = split_text(text)

        # Generate audio and measure time
        start_time = time.time()

        if len(sentences) == 1:
            audio = mira_tts.generate(sentences[0], context_tokens)
        else:
            audio = mira_tts.batch_generate(sentences, [context_tokens])

        inference_time = time.time() - start_time

        # Calculate RTF
        audio_np = audio.float().cpu().numpy()
        audio_duration = len(audio_np) / SAMPLE_RATE
        rtf = inference_time / audio_duration

        stats = f"📝 Số câu: {len(sentences)} | ⏱️ Inference: {inference_time:.2f}s | 🎵 Audio: {audio_duration:.2f}s | 📊 RTF: {rtf:.4f}"

        return (SAMPLE_RATE, audio_np), stats

    except Exception as e:
        return None, f"Lỗi: {str(e)}"


def create_demo():
    """Build the Gradio UI without initializing the model at import time."""
    with gr.Blocks(title="Vira-TTS Vietnamese", theme=gr.themes.Soft()) as demo:  # type: ignore
        gr.Markdown("""
        # 🎙️ Vira-TTS Vietnamese
        ### Text-to-Speech với Voice Cloning

        Upload một file audio tham chiếu để clone giọng nói, sau đó nhập văn bản để tạo audio.

        **Upsampler:** FlashSR (48kHz output, 14x realtime)
        """)

        with gr.Row():
            with gr.Column(scale=1):
                text_input = gr.Textbox(
                    label="Văn bản",
                    placeholder="Nhập văn bản tiếng Việt tại đây...",
                    lines=5
                )
                reference_audio = gr.Audio(
                    label="Audio tham chiếu (để clone giọng)",
                    type="filepath"
                )
                generate_btn = gr.Button("🎵 Tạo Audio", variant="primary", size="lg")

            with gr.Column(scale=1):
                output_audio = gr.Audio(
                    label="Audio đầu ra",
                    type="numpy"
                )
                stats_output = gr.Textbox(
                    label="Thống kê",
                    interactive=False
                )

        gr.Markdown("### 📝 Ví dụ văn bản:")
        with gr.Row():
            gr.Button("Xin chào, tôi là trợ lý ảo.").click(
                fn=lambda: "Xin chào, tôi là trợ lý ảo Vira-TTS.",
                outputs=[text_input]
            )
            gr.Button("Thời tiết hôm nay").click(
                fn=lambda: "Hôm nay thời tiết rất đẹp, chúng ta đi dạo nhé!",
                outputs=[text_input]
            )
            gr.Button("Công nghệ AI").click(
                fn=lambda: "Công nghệ trí tuệ nhân tạo đang phát triển rất nhanh chóng.",
                outputs=[text_input]
            )

        generate_btn.click(
            fn=generate_speech,
            inputs=[text_input, reference_audio],
            outputs=[output_audio, stats_output]
        )

    return demo


def main():
    mp.freeze_support()
    demo = create_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
