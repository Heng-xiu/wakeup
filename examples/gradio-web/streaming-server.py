import gradio as gr
import numpy as np
from openwakeword import Model
import librosa

owwModel = Model(wakeword_models=['../hi_kmu_0721.onnx'], inference_framework='onnx')

AUDIO_WINDOW = 16000   # 1s window for wake word (16kHz)
BUFFER_STEP = 1600     # 假設每 0.1s 送一次 chunk
audio_buffer = np.array([], dtype=np.int16)

def stream_wakeword(audio_chunk):
    global audio_buffer
    sr, chunk = audio_chunk
    if chunk is None or len(chunk) == 0:
        return

    # 重采样为16kHz并转int16
    if sr != 16000:
        chunk = librosa.resample(chunk.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr = 16000
    chunk = (chunk * 32767).astype(np.int16) if chunk.dtype != np.int16 else chunk

    # 累積進 buffer
    audio_buffer = np.concatenate([audio_buffer, chunk])
    # 只保留最新一秒
    if len(audio_buffer) > AUDIO_WINDOW:
        audio_buffer = audio_buffer[-AUDIO_WINDOW:]

    # buffer 滿 1 秒才判斷
    if len(audio_buffer) == AUDIO_WINDOW:
        preds = owwModel.predict(audio_buffer)
        activations = [k for k, v in preds.items() if v >= 0.5]
        if activations:
            print(f"Wakeword triggered: {activations}")
            # 可 yield 一段提示音 or event
            yield generate_beep(sr)
        else:
            # 沒偵測到可以 yield silence, 或直接 yield None
            yield None
    else:
        yield None

def generate_beep(sr=16000, duration_s=0.15):
    t = np.linspace(0, duration_s, int(sr*duration_s))
    beep = (0.3 * np.sin(2*np.pi*1000*t)).astype(np.float32)
    return sr, beep

with gr.Blocks() as demo:
    mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy")
    out = gr.Audio(streaming=True, autoplay=True)
    mic.stream(fn=stream_wakeword, inputs=mic, outputs=out)
    gr.Markdown("### Streaming Wakeword Demo（Gradio）")
demo.launch()
