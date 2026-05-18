"""
Streamlit UI for Audio Customer Support Agent

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import time
import io
import wave
import numpy as np
import base64
from typing import Dict, Any, Optional
from datetime import datetime

# Audio recording
try:
    import sounddevice as sd
    AUDIO_RECORDING_AVAILABLE = True
except ImportError:
    AUDIO_RECORDING_AVAILABLE = False

DEFAULT_SERVER_URL = "http://localhost:8000"
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

# Recording state that survives Streamlit reruns and works with background threads
@st.cache_resource
def get_recording_state():
    return {"frames": [], "stream": None}


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_session_state():
    defaults = {
        "server_url": DEFAULT_SERVER_URL,
        "chat_history": [],
        "audio_history": [],
        "server_status": "Unknown",
        "audio_data": None,
        "is_recording": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def check_server_status(server_url: str) -> Dict[str, Any]:
    try:
        root = requests.get(f"{server_url}/", timeout=5).json()
        health = requests.get(f"{server_url}/health", timeout=5).json()
        return {"server_running": True, "root_info": root, "health_info": health}
    except Exception as e:
        return {"server_running": False, "error": str(e)}


def send_text_message(server_url: str, text: str) -> Dict[str, Any]:
    try:
        resp = requests.post(
            f"{server_url}/chat/text",
            json={"text": text, "parameters": {}},
            timeout=30,
        )
        if resp.status_code == 200:
            return {"success": True, "data": resp.json()}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def send_audio_message(server_url: str, audio_data: bytes) -> Dict[str, Any]:
    try:
        resp = requests.post(
            f"{server_url}/chat/audio",
            files={"audio": ("audio.wav", audio_data, "audio/wav")},
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("success"):
                return {
                    "success": True,
                    "audio_data": base64.b64decode(data["audio_response"]),
                    "transcript": data["transcript"],
                    "processing_time_ms": data["processing_time_ms"],
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }
            return {"success": False, "error": "Server returned success=false",
                    "timestamp": datetime.now().strftime("%H:%M:%S")}
        return {"success": False, "error": f"HTTP {resp.status_code}: {resp.text}",
                "timestamp": datetime.now().strftime("%H:%M:%S")}
    except Exception as e:
        return {"success": False, "error": str(e),
                "timestamp": datetime.now().strftime("%H:%M:%S")}


# ---------------------------------------------------------------------------
# Audio recording helpers
# ---------------------------------------------------------------------------

def frames_to_wav(frames: list) -> bytes:
    """Convert recorded float32 frames to WAV bytes."""
    audio_np = np.concatenate(frames, axis=0)
    audio_int16 = (audio_np * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())
    return buf.getvalue()


def start_recording():
    """Start a non-blocking audio stream."""
    state = get_recording_state()

    if not AUDIO_RECORDING_AVAILABLE:
        st.error("sounddevice not installed. Run: pip install sounddevice")
        return

    state["frames"] = []

    def callback(indata, frames, time_info, status):
        # Runs on a background thread
        state["frames"].append(indata.copy())

    state["stream"] = sd.InputStream(
        samplerate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        dtype=np.float32,
        callback=callback,
    )
    state["stream"].start()
    st.session_state.is_recording = True


def stop_recording() -> Optional[bytes]:
    """Stop the stream and convert buffered frames to WAV bytes."""
    state = get_recording_state()

    if state["stream"]:
        state["stream"].stop()
        state["stream"].close()
        state["stream"] = None

    st.session_state.is_recording = False

    if not state["frames"]:
        return None

    wav = frames_to_wav(state["frames"])
    state["frames"] = []
    return wav


def render_waveform(audio_bytes: bytes):
    """
    Bonus: Render a simple amplitude waveform chart for the given WAV audio bytes.
    Downsamples to ~500 points for a clean visual.
    """
    try:
        buf = io.BytesIO(audio_bytes)
        with wave.open(buf, "rb") as wf:
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        # Downsample to 500 points
        step = max(1, len(samples) // 500)
        downsampled = samples[::step]
        st.line_chart(downsampled, height=80, use_container_width=True)
    except Exception:
        pass  # Waveform is a bonus — silently skip if audio format isn't WAV


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Audio Support Agent",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.title("🎙️ Audio Customer Support Agent")

    # Sidebar — server config
    with st.sidebar:
        st.header("⚙️ Configuration")
        server_url = st.text_input(
            "API Server URL",
            value=st.session_state.server_url,
            help="URL of your FastAPI server",
        )
        st.session_state.server_url = server_url

        if st.button("🔄 Check Server Status"):
            with st.spinner("Checking..."):
                st.session_state.server_status = check_server_status(server_url)

        status = st.session_state.server_status
        if isinstance(status, dict):
            if status.get("server_running"):
                st.success("✅ Server running")
                health = status.get("health_info", {})
                if health.get("status") == "healthy":
                    st.success("✅ All components ready")
                else:
                    st.warning(f"⚠️ {health.get('message', 'Some components not ready')}")
            else:
                st.error("❌ Server not accessible")

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        ["💬 Text Chat", "🎙️ Audio Chat", "🩺 Health Monitor", "📖 Documentation"]
    )

    # ------------------------------------------------------------------
    # Tab 1 — Text Chat
    # ------------------------------------------------------------------
    with tab1:
        st.header("💬 Text Chat")

        user_message = st.text_input(
            "Your message:",
            placeholder="Ask about returns, shipping, support, etc.",
            key="text_input",
        )

        if st.button("Send Message", type="primary", key="send_text_btn"):
            if user_message:
                with st.spinner("Thinking..."):
                    result = send_text_message(server_url, user_message)
                st.session_state.chat_history.append({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "user": user_message,
                    "result": result,
                })

        if st.session_state.chat_history:
            st.subheader("Conversation History")
            for chat in reversed(st.session_state.chat_history[-10:]):
                st.markdown(f"**[{chat['timestamp']}] You:** {chat['user']}")
                if chat["result"]["success"]:
                    data = chat["result"]["data"]
                    st.markdown(f"**🤖 Agent:** {data.get('response_text', '')}")
                    st.caption(f"⏱ {data.get('processing_time_ms', 0)}ms")
                else:
                    st.error(f"Error: {chat['result']['error']}")
                st.divider()

            if st.button("🗑️ Clear History"):
                st.session_state.chat_history = []
                st.rerun()

    # ------------------------------------------------------------------
    # Tab 2 — Enhanced Audio Chat (mid-session layout)
    # ------------------------------------------------------------------
    with tab2:
        st.header("🎙️ Enhanced Audio Chat")

        left_col, right_col = st.columns(2)

        # ── Left: Audio Controls ──────────────────────────────────────
        with left_col:
            st.subheader("🎛️ Audio Controls")

            # Record / Stop
            if AUDIO_RECORDING_AVAILABLE:
                is_recording = st.session_state.get("is_recording", False)
                if not is_recording:
                    if st.button("🔴 Record", type="primary", key="record_btn"):
                        start_recording()
                        st.rerun()
                else:
                    st.warning("🎙️ Recording... Click Stop when done.")
                    if st.button("⏹️ Stop", type="primary", key="stop_btn"):
                        wav_bytes = stop_recording()
                        if wav_bytes:
                            st.session_state.audio_data = wav_bytes
                            st.success("✅ Recording saved")
                        else:
                            st.warning("No audio captured")
                        st.rerun()
            else:
                st.warning("Install sounddevice to enable recording: `pip install sounddevice`")

            # Upload fallback
            uploaded = st.file_uploader(
                "Or upload an audio file",
                type=["wav", "mp3", "ogg", "flac", "m4a"],
                key="audio_upload",
            )
            if uploaded:
                st.session_state.audio_data = uploaded.read()

            # Preview + waveform
            if st.session_state.audio_data:
                st.audio(st.session_state.audio_data, format="audio/wav")
                render_waveform(st.session_state.audio_data)

                # Send to agent — with real-time stage progress
                if st.button("▶️ Send to Agent", type="primary", key="send_audio_btn"):
                    progress_bar = st.progress(0, text="Starting pipeline...")
                    status_text = st.empty()

                    status_text.info("🎤 Step 1/3 — Transcribing speech...")
                    progress_bar.progress(10, text="STT: transcribing audio...")

                    start_ts = time.time()
                    result = send_audio_message(server_url, st.session_state.audio_data)
                    elapsed = time.time() - start_ts

                    # Simulate stage progress based on returned timing
                    if result.get("success"):
                        t = result["transcript"]
                        total = result["processing_time_ms"] or 1
                        stt_pct = min(int(t.get("stt_time_ms", 0) / total * 60) + 10, 60)
                        llm_pct = min(stt_pct + int(t.get("llm_time_ms", 0) / total * 25) + 5, 90)

                        progress_bar.progress(stt_pct, text="🧠 Step 2/3 — LLM generating response...")
                        status_text.info("🧠 Step 2/3 — LLM generating response...")
                        time.sleep(0.2)

                        progress_bar.progress(llm_pct, text="🔊 Step 3/3 — Synthesizing speech...")
                        status_text.info("🔊 Step 3/3 — Synthesizing speech...")
                        time.sleep(0.2)

                        progress_bar.progress(100, text="✅ Done!")
                        status_text.success(f"✅ Completed in {result['processing_time_ms']}ms")
                    else:
                        progress_bar.progress(100, text="❌ Failed")
                        status_text.error(f"Error: {result.get('error')}")

                    # Append to history and clear progress after a moment
                    st.session_state.audio_history.append(result)
                    time.sleep(0.5)
                    progress_bar.empty()
                    status_text.empty()
                    st.rerun()
            else:
                st.info("👆 Record or upload audio to get started")

            # Processing time for the latest result
            if st.session_state.audio_history:
                latest = st.session_state.audio_history[-1]
                if latest.get("success"):
                    st.markdown("---")
                    st.markdown("**⏱ Processing Time**")
                    total_ms = latest["processing_time_ms"]
                    t = latest["transcript"]
                    st.metric("Total", f"{total_ms / 1000:.2f}s")
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("STT", f"{t.get('stt_time_ms', 0)}ms")
                    col_b.metric("LLM", f"{t.get('llm_time_ms', 0)}ms")
                    col_c.metric("TTS", f"{t.get('tts_time_ms', 0)}ms")

        # ── Right: Transcript (latest + history) ─────────────────────
        with right_col:
            st.subheader("📝 Transcript")

            if not st.session_state.audio_history:
                st.info("Send audio to see the transcript here")
            else:
                # Latest result at the top
                latest = st.session_state.audio_history[-1]

                if not latest.get("success"):
                    st.error(f"[{latest.get('timestamp')}] Error: {latest.get('error', 'Unknown error')}")
                else:
                    t = latest["transcript"]
                    st.markdown(f"**🕐 {latest.get('timestamp', '')}**")
                    st.markdown("**You asked:**")
                    st.info(t.get("user_input", "—"))
                    st.markdown("**Agent responded:**")
                    st.success(t.get("agent_response", "—"))

                    st.markdown("**🔊 Play Response**")
                    st.audio(latest["audio_data"], format="audio/mpeg")
                    st.download_button(
                        label="⬇️ Download Response",
                        data=latest["audio_data"],
                        file_name=f"response_{latest.get('timestamp', 'audio').replace(':', '')}.mp3",
                        mime="audio/mpeg",
                        key=f"dl_latest",
                    )
                    st.caption(f"Processing: {latest['processing_time_ms']}ms")

                # History (older entries)
                if len(st.session_state.audio_history) > 1:
                    st.markdown("---")
                    with st.expander(f"📜 History ({len(st.session_state.audio_history) - 1} earlier)"):
                        for i, entry in enumerate(reversed(st.session_state.audio_history[:-1])):
                            ts = entry.get("timestamp", "")
                            if not entry.get("success"):
                                st.error(f"[{ts}] Error: {entry.get('error')}")
                            else:
                                t = entry["transcript"]
                                st.markdown(f"**🕐 {ts}**")
                                st.markdown(f"**You:** {t.get('user_input', '—')}")
                                st.markdown(f"**Agent:** {t.get('agent_response', '—')}")
                                st.audio(entry["audio_data"], format="audio/mpeg")
                                st.caption(f"Processing: {entry['processing_time_ms']}ms")
                            st.divider()

                if st.button("🗑️ Clear Audio History", key="clear_audio_history"):
                    st.session_state.audio_history = []
                    st.rerun()

    # ------------------------------------------------------------------
    # Tab 3 — Health Monitor
    # ------------------------------------------------------------------
    with tab3:
        st.header("🩺 Health Monitor")

        if st.button("🔄 Refresh Status"):
            with st.spinner("Checking..."):
                st.session_state.server_status = check_server_status(server_url)

        status = st.session_state.server_status
        if isinstance(status, dict) and status.get("server_running"):
            root_info = status.get("root_info", {})
            health_info = status.get("health_info", {})
            components = health_info.get("components", {})

            c1, c2, c3 = st.columns(3)
            c1.metric("Server", "✅ Running")
            c2.metric("API Version", root_info.get("version", "—"))
            c3.metric("Checked", datetime.now().strftime("%H:%M:%S"))

            st.subheader("Component Status")
            cols = st.columns(len(components)) if components else []
            for col, (name, healthy) in zip(cols, components.items()):
                col.metric(name, "✅ Ready" if healthy else "❌ Not Ready")

            overall = health_info.get("status", "unknown")
            if overall == "healthy":
                st.success(f"✅ {health_info.get('message', 'All components ready')}")
            else:
                st.warning(f"⚠️ {health_info.get('message', 'Some components not ready')}")
        elif isinstance(status, dict):
            st.error(f"❌ Server not accessible: {status.get('error', '')}")
        else:
            st.info("Click Refresh Status to check")

    # ------------------------------------------------------------------
    # Tab 4 — Documentation
    # ------------------------------------------------------------------
    with tab4:
        st.header("📖 Documentation")

        st.subheader("Getting Started")
        st.markdown("""
1. Start the API server:
   ```bash
   python -m src.api.server
   ```
2. Check server status in the sidebar.
3. Use **Text Chat** to test the LLM + RAG pipeline.
4. Use **Audio Chat** to test the full STT → LLM → TTS pipeline.
        """)

        st.subheader("API Endpoints")
        for ep, desc in {
            "GET /health": "Health check for all components",
            "POST /chat/text": "Text query → LLM + RAG response",
            "POST /chat/audio": "Audio → STT → LLM → TTS (JSON with base64 audio + transcript)",
            "POST /debug/stt": "Test STT independently",
            "GET /chat/audio/{text}": "Test TTS independently (returns raw MP3)",
        }.items():
            st.markdown(f"- **`{ep}`** — {desc}")

        st.subheader("Audio Tips")
        st.markdown("""
- WAV format at 16kHz works best for STT accuracy.
- Speak clearly in a quiet environment.
- Supported upload formats: WAV, MP3, OGG, FLAC, M4A.
- Install `sounddevice` for microphone recording: `pip install sounddevice`
        """)


if __name__ == "__main__":
    main()
