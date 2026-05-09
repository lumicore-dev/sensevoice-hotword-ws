# SenseVoice Hotword WebSocket ASR Server

基于 ONNX 热词增强版 SenseVoiceSmall 的实时语音识别 WebSocket 服务。

支持动态热词注入，通过热词增强模块提升特定词汇的识别准确率。

## 特性

- **热词增强**: 基于 SenseVoiceSmall_hotword 模型，支持动态添加/删除热词
- **实时流式**: WebSocket 协议，支持实时音频流处理
- **VAD 检测**: 集成 Silero-VAD，自动检测语音开始和结束
- **ONNX 推理**: 纯 ONNX Runtime 推理，CPU/GPU 均可运行

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载模型

```bash
bash download_model.sh
```

或手动从 [ModelScope](https://modelscope.cn/models/dengcunqin/SenseVoiceSmall_hotword) 下载。

### 3. 启动服务

```bash
# 默认配置
python server.py

# 自定义端口和模型路径
python server.py --port 8765 --model-dir ./models/SenseVoiceSmall_hotword

# GPU 加速
python server.py --device-id 0

# 调试模式
python server.py --debug
```

## WebSocket 协议

### 客户端发送

- **二进制数据**: 16kHz 16-bit 单声道 PCM 音频帧
- **文本命令**: JSON 格式控制消息

### 服务端返回

| 消息类型 | 说明 |
|---------|------|
| `speech_start` | 检测到语音开始 |
| `transcription` | 识别结果文本 |
| `done` | 当前语音段处理完成 |

### 热词管理

```json
{"action": "hotword_add", "word": "打磨院"}
{"action": "hotword_remove", "word": "打磨院"}
{"action": "hotword_list"}
{"action": "hotword_clear"}
```

### 配置命令

```json
{"action": "config", "params": {"language": "zh", "hotwords_score": 1.0}}
```

## 架构说明

- 无热词时: `encoder → nohot_module (原版 ctc_lo) → decoder`
- 有热词时: `encoder → hot_module (热词增强) → decoder`

`hot_emb` 模块将热词编码为 embedding，与 encoder 输出融合后通过 hot_module 生成热词增强的 CTC logits。

## 客户端示例

见 `examples/` 目录下的客户端代码示例。

## 协议兼容

与 [sensevoice-ws](https://github.com/lumicore-dev/sensevoice-ws) 协议兼容，可复用已有客户端。

## License

MIT
