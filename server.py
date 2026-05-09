#!/usr/bin/env python3
"""
SenseVoice Hotword WebSocket ASR Server

基于 ONNX 热词增强版 SenseVoiceSmall 的实时语音识别服务。
支持动态热词注入、VAD 语音端点检测。
"""

import asyncio
import json
import logging
import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import websockets

# ── VAD ──
import silero_vad

# ── 热词版 ASR ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensevoice_bin_hot import SenseVoiceSmall
from funasr_onnx.utils.postprocess_utils import rich_transcription_postprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("sensevoice-hotword-ws")

# ── 常量 ──
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "SenseVoiceSmall_hotword")
DEFAULT_PORT = 8765
DEFAULT_HOST = "0.0.0.0"
SAMPLE_RATE = 16000
VAD_FRAME_SIZE = 512  # 32ms @ 16kHz
VAD_GRACE_PERIOD_MS = 600


class HotwordManager:
    """管理热词列表"""

    def __init__(self):
        self.hotwords = set()
        self.lock = asyncio.Lock()

    async def add(self, word: str):
        async with self.lock:
            word = word.strip()
            if word:
                self.hotwords.add(word)
                logger.info(f"Hotword added: {word}")
                return True
            return False

    async def remove(self, word: str):
        async with self.lock:
            word = word.strip()
            if word in self.hotwords:
                self.hotwords.remove(word)
                logger.info(f"Hotword removed: {word}")
                return True
            return False

    async def list(self):
        async with self.lock:
            return sorted(self.hotwords)

    async def get_str(self):
        """返回用 | 分隔的热词字符串"""
        async with self.lock:
            return "|".join(sorted(self.hotwords))

    async def clear(self):
        async with self.lock:
            self.hotwords.clear()
            logger.info("All hotwords cleared")


class ASREngine:
    """封装 ONNX 热词版 ASR 引擎"""

    def __init__(self, model_dir: str, device_id: str = "-1", quantize: bool = False,
                 vad_threshold: float = 0.5, vad_grace_period_ms: int = VAD_GRACE_PERIOD_MS):
        self.model_dir = model_dir
        self.device_id = device_id
        self.quantize = quantize
        self.hotword_manager = HotwordManager()

        # 加载模型
        logger.info(f"Loading model from {model_dir} ...")
        self.model = SenseVoiceSmall(
            model_dir=model_dir,
            batch_size=1,
            device_id=device_id,
            quantize=quantize,
            intra_op_num_threads=4,
        )
        logger.info("Model loaded successfully.")

        # VAD
        logger.info("Initializing VAD ...")
        self.vad_model = silero_vad.load_silero_vad_model()
        self.vad_threshold = vad_threshold
        self.vad_grace_period_ms = vad_grace_period_ms
        self.vad_grace_frames = int(vad_grace_period_ms / 32)  # 每帧32ms
        logger.info(f"VAD ready: threshold={vad_threshold}, grace_period={vad_grace_period_ms}ms")

    async def transcribe(self, audio: np.ndarray, hotwords: str = "", hotwords_score: float = 1.0) -> str:
        """
        对一段音频进行识别
        audio: shape=(samples,) float32, 范围[-1, 1]
        """
        if len(audio) == 0:
            return ""

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.model(
                audio,
                hotwords_str=hotwords,
                hotwords_score=hotwords_score,
            )
        )
        if result and len(result) > 0:
            raw = result[0]
            text = rich_transcription_postprocess(raw)
            return text
        return ""

    def process_vad(self, audio_chunk: np.ndarray, state):
        """
        处理 VAD，返回 (speech_detected, utterance_end)
        state: dict 维护当前会话状态
        """
        speech_prob = self.vad_model(audio_chunk, SAMPLE_RATE).item()

        if speech_prob > self.vad_threshold:
            state["speaking"] = True
            state["silence_frames"] = 0
            if not state.get("speech_started", False):
                state["speech_started"] = True
                state["triggered"] = True
                return True, False  # speech_start
            return False, False
        else:
            if state.get("speaking", False):
                state["silence_frames"] += 1
                if state["silence_frames"] >= self.vad_grace_frames:
                    state["speaking"] = False
                    if state.get("speech_started", False):
                        state["speech_started"] = False
                        state["silence_frames"] = 0
                        return False, True  # utterance_end
            return False, False

    def create_vad_state(self):
        return {
            "speaking": False,
            "speech_started": False,
            "silence_frames": 0,
            "triggered": False,
            "buffer": [],
        }


class Session:
    """管理单个 WebSocket 连接会话"""

    def __init__(self, engine: ASREngine):
        self.engine = engine
        self.vad_state = engine.create_vad_state()
        self.language = "zh"
        self.use_itn = True
        self.hotwords_score = 1.0
        self.lock = asyncio.Lock()

    async def feed_audio(self, pcm_bytes: bytes):
        """处理接收到的 PCM 音频帧"""
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        speech_start, utterance_end = self.engine.process_vad(audio, self.vad_state)

        events = []
        if speech_start:
            events.append(("speech_start", None))
            self.vad_state["buffer"] = [audio]
        elif self.vad_state.get("speaking", False):
            self.vad_state["buffer"].append(audio)

        if utterance_end:
            if self.vad_state["buffer"]:
                full_audio = np.concatenate(self.vad_state["buffer"])
                self.vad_state["buffer"] = []
                hotwords = await self.engine.hotword_manager.get_str()
                text = await self.engine.transcribe(
                    full_audio,
                    hotwords=hotwords,
                    hotwords_score=self.hotwords_score,
                )
                events.append(("transcription", text))
            events.append(("done", None))

        return events

    async def handle_command(self, cmd: dict) -> dict:
        """处理控制命令"""
        action = cmd.get("action", "")
        if action == "config":
            params = cmd.get("params", {})
            if "language" in params:
                self.language = params["language"]
            if "hotwords_score" in params:
                self.hotwords_score = float(params["hotwords_score"])
            return {"type": "info", "message": "Config updated", "config": {
                "language": self.language,
                "hotwords_score": self.hotwords_score,
            }}
        elif action == "hotword_add":
            word = cmd.get("word", "")
            ok = await self.engine.hotword_manager.add(word)
            return {
                "type": "hotword_added" if ok else "error",
                "word": word,
                "hotwords": await self.engine.hotword_manager.list(),
            }
        elif action == "hotword_remove":
            word = cmd.get("word", "")
            ok = await self.engine.hotword_manager.remove(word)
            return {
                "type": "hotword_removed" if ok else "error",
                "word": word,
                "hotwords": await self.engine.hotword_manager.list(),
            }
        elif action == "hotword_list":
            words = await self.engine.hotword_manager.list()
            return {
                "type": "hotword_list",
                "count": len(words),
                "hotwords": words,
            }
        elif action == "hotword_clear":
            await self.engine.hotword_manager.clear()
            return {
                "type": "hotword_cleared",
                "hotwords": [],
            }
        else:
            return {"type": "error", "message": f"Unknown action: {action}"}


async def handler(websocket, engine: ASREngine):
    """WebSocket 连接处理"""
    session = Session(engine)

    # 发送连接信息
    await websocket.send(json.dumps({
        "type": "info",
        "message": "Connected. Send PCM 16-bit 16kHz mono audio.",
        "hotword_supported": True,
        "config": {
            "sample_rate": SAMPLE_RATE,
            "model": "SenseVoiceSmall_hotword (ONNX)",
            "vad": "silero-vad",
            "hotword_engine": "hot_emb + hot_module",
        }
    }))

    try:
        async for message in websocket:
            if isinstance(message, bytes):
                events = await session.feed_audio(message)
                for event_type, data in events:
                    if event_type == "speech_start":
                        await websocket.send(json.dumps({"type": "speech_start"}))
                    elif event_type == "transcription":
                        await websocket.send(json.dumps({
                            "type": "transcription",
                            "text": data if data else "",
                        }))
                    elif event_type == "done":
                        await websocket.send(json.dumps({"type": "done"}))
            elif isinstance(message, str):
                try:
                    cmd = json.loads(message)
                    resp = await session.handle_command(cmd)
                    await websocket.send(json.dumps(resp))
                except json.JSONDecodeError:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": "Invalid JSON command"
                    }))
    except websockets.exceptions.ConnectionClosed:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"Session error: {e}")
        try:
            await websocket.send(json.dumps({
                "type": "error",
                "message": str(e)
            }))
        except:
            pass


def main():
    parser = argparse.ArgumentParser(description="SenseVoice Hotword WebSocket ASR Server")
    parser.add_argument("--host", type=str, default=DEFAULT_HOST, help="Bind address")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="WebSocket port")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR,
                        help="Path to SenseVoiceSmall_hotword model directory")
    parser.add_argument("--device-id", type=str, default="-1",
                        help="ONNX device ID (-1 for CPU, 0 for first GPU)")
    parser.add_argument("--quantize", action="store_true", help="Use quantized model")
    parser.add_argument("--vad-threshold", type=float, default=0.5,
                        help="VAD speech probability threshold (0.0-1.0)")
    parser.add_argument("--vad-grace-period-ms", type=int, default=VAD_GRACE_PERIOD_MS,
                        help="Silence duration before utterance end (ms)")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)

    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Device ID: {args.device_id}")
    logger.info(f"Quantize: {args.quantize}")

    engine = ASREngine(
        model_dir=args.model_dir,
        device_id=args.device_id,
        quantize=args.quantize,
        vad_threshold=args.vad_threshold,
        vad_grace_period_ms=args.vad_grace_period_ms,
    )

    start_server = websockets.serve(
        lambda ws: handler(ws, engine),
        args.host,
        args.port,
    )

    logger.info(f"SenseVoice Hotword WS Server started on ws://{args.host}:{args.port}")
    logger.info("Hotword commands: hotword_add, hotword_remove, hotword_list, hotword_clear")
    logger.info("Config commands: config (language, hotwords_score)")

    asyncio.get_event_loop().run_until_complete(start_server)
    asyncio.get_event_loop().run_forever()


if __name__ == "__main__":
    main()
