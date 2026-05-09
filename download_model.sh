#!/bin/bash
# SenseVoiceSmall_hotword 模型下载脚本
# 用法: bash download_model.sh [模型保存目录]

set -e

MODEL_DIR="${1:-./models/SenseVoiceSmall_hotword}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR_ABS="$SCRIPT_DIR/$MODEL_DIR"

# 检查模型是否已存在
if [ -f "$MODEL_DIR_ABS/model.onnx" ] && [ -f "$MODEL_DIR_ABS/sensevoice_model_hot_emb.onnx" ]; then
    echo "✓ 模型文件已存在: $MODEL_DIR_ABS"
    echo "  如有需要请删除目录后重新下载"
    exit 0
fi

mkdir -p "$MODEL_DIR_ABS"
echo "正在从 ModelScope 下载 SenseVoiceSmall_hotword 模型..."

# 方式1: 使用 git clone 直接下载
if command -v git &>/dev/null; then
    echo "→ 使用 git clone ..."
    git clone https://www.modelscope.cn/dengcunqin/SenseVoiceSmall_hotword.git "$MODEL_DIR_ABS" 2>&1
    echo "✓ 下载完成!"
else
    echo "✗ 请先安装 git"
    exit 1
fi

# 下载模型完成后，检查关键文件
echo ""
echo "=== 文件列表 ==="
ls -lh "$MODEL_DIR_ABS"/*.onnx 2>/dev/null || echo "（未找到 .onnx 文件）"
ls -lh "$MODEL_DIR_ABS"/*.yaml 2>/dev/null
echo ""
echo "✓ 下载完成! 模型路径: $MODEL_DIR_ABS"
