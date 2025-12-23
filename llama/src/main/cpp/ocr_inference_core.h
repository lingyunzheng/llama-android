//
// Created by l on 12/16/2025.
//

#ifndef LLAMAANDROID_OCR_INFERENCE_CORE_H
#define LLAMAANDROID_OCR_INFERENCE_CORE_H


// app/src/main/cpp/ocr_inference_core.h

#pragma once

#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <onnxruntime_cxx_api.h>
#include "llava_api.h" // 包含定制的 Projector/LLaVA API

// 引入 llama.cpp 核心头文件
#include "llama.cpp/llama.h"

class OcrInferenceCore {
public:
    OcrInferenceCore();
    ~OcrInferenceCore();

    // 协调 Encoder-Decoder 推理的入口函数
    std::string run(
            uint8_t* imageBuffer,
            int bufferSize,
            int width,
            int height,
            const std::string& modelPath
    );

private:
    // ONNX Runtime 成员变量 (Encoder)
    std::unique_ptr<Ort::Env> ortEnv;
    // 假设 clip_ctx 包含 Projector 权重
    struct clip_ctx* clip_ctx_ = nullptr;

    // llama.cpp 成员变量 (Decoder)
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;

    // 1. 模型初始化和加载 (加载 Qwen GGUF 和 Projector 权重)
    bool loadModels(const std::string& ggufPath);

    // 2. 视觉编码器推理 (ORT)
    std::vector<float> runEncoder(const std::string& onnxPath, uint8_t* imageBuffer, int width, int height);

    // 3. 特征注入和解码循环 (Projector + Decoder)
    std::string decodeAndGenerate(llava_image_embed * image_embed, const std::string& initialPrompt);
};

#endif //LLAMAANDROID_OCR_INFERENCE_CORE_H
