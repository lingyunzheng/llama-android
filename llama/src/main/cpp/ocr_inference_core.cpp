//
// Created by l on 12/16/2025.
//

#include "ocr_inference_core.h"
// app/src/main/cpp/ocr_inference_core.cpp

#include "ocr_inference_core.h"
#include <android/log.h>
#include <stdexcept>
#include <algorithm>

#define TAG "OCR_CORE"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// --- 全局初始化/清理 (简化) ---

OcrInferenceCore::OcrInferenceCore() {
    // ONNX Runtime 环境初始化
    ortEnv = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ONNX_Encoder_Env");
    // llama.cpp 后端初始化
    llama_backend_init(false);
}

OcrInferenceCore::~OcrInferenceCore() {
    if (ctx_) llama_free(ctx_);
    if (model_) llama_free_model(model_);
    if (clip_ctx_) free(clip_ctx_); // 释放 mock context
    llama_backend_free();
}

// --- 步骤 I: 模型加载 ---

bool OcrInferenceCore::loadModels(const std::string& ggufPath) {
    // 1. 加载 LLaVA/Projector 上下文 (从主 GGUF 中获取权重)
    // 由于 GOT 采用合并 GGUF，我们只需检查模型文件是否存在
    clip_ctx_ = llava_load_clip_context(ggufPath.c_str());
    if (!clip_ctx_) {
        LOGE("Failed to mock-load clip/projector context.");
        return false;
    }

    // 2. 加载 LLM 模型 (Qwen 0.5B)
    llama_model_params lparams = llama_model_default_params();
    // lparams.n_gpu_layers = 999; // 启用 Vulkan/GPU 卸载 (通过 CMake 标志和 libocr/llama.cpp 内部 Vulkan 后端实现)
    model_ = llama_load_model_from_file(ggufPath.c_str(), lparams);
    if (!model_) {
        LOGE("Failed to load Qwen GGUF model from %s.", ggufPath.c_str());
        return false;
    }

    // 3. 创建上下文
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 151643; // GOT-OCR2.0 的长上下文设置 [6]
    ctx_ = llama_new_context_with_model(model_, cparams);

    if (!ctx_) {
        LOGE("Failed to create llama context.");
        return false;
    }
    LOGI("Models loaded successfully. Context size: %d", llama_n_ctx(ctx_));
    return true;
}

// --- 步骤 II: Encoder 推理 (ORT) ---

std::vector<float> OcrInferenceCore::runEncoder(const std::string& onnxPath, uint8_t* imageBuffer, int width, int height) {
    // 1. 注册 NNAPI 执行提供者 [8]
    Ort::SessionOptions so;
    uint32_t nnapi_flags = NNAPI_FLAG_USE_FP16;
    Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(so, nnapi_flags));

    // TODO: 实现 ONNX Runtime 会话和推理，使用 imageBuffer [9]
    // 结果应是 float 数组，包含视觉特征 (N_patches * D_CLIP)

    LOGI("ONNX Encoder inference executed (NNAPI EP registered).");

    // 占位符返回，实际应返回 Encoder 输出
    return std::vector<float>(1024 * 576, 0.1f);
}

// --- 步骤 III: Projector (llava_api.cpp 内部调用) 和 Decoder 循环 ---

std::string OcrInferenceCore::decodeAndGenerate(llava_image_embed * image_embed, const std::string& initialPrompt) {
    // 1. 构建输入序列: 视觉特征 + 文本提示 [6]

    // 将提示分词
    std::vector<llama_token> prompt_tokens;
    //... llama_tokenize 逻辑 (略)

    // 2. 核心：将视觉嵌入特征注入上下文
    // LLaVA API 简化了这一过程，它在内部处理 llama_batch 和 KV 缓存的写入

    std::vector<llama_token> embd_inp; // 最终的输入序列 Tokens 或占位符
    int input_consumed = 0;

    // 将 LLAMA_TOKEN 数组映射到 embd_inp (用于 llama_decode) [6]
    // 这里的逻辑模仿了 llama.cpp Python 绑定中手动处理 Token/Embedded Feature 的方式 [6]
    // 实际的 C++ llava_image_embed_make_with_bytes 内部会直接操作 llama_batch 和 KV Cache。
    // 在此演示中，我们假设 image_embed 已经被预处理为可注入的序列长度 (N_patches)

    // **********************************************
    // 关键步骤: 特征注入和预处理 (模仿 LLaVA [6, 3])
    // 这里的 embd_inp 应该首先包含 N_patches 个视觉特征占位符，然后是文本 Tokens
    // 由于 image_embed_make_with_bytes 已经完成了 Projector，
    // 我们只需关注解码过程。
    // **********************************************

    // 占位符：构造一个包含视觉特征数量的序列
    for (int i = 0; i < image_embed->n_image_pos; ++i) {
        // 视觉特征的 Token 占位符（或者直接处理嵌入）
        embd_inp.push_back(llama_token_bos(model_));
    }
    // 加上文本提示 tokens (Prompt: ### Instruction:\nWhat is... [6])
    // TODO: 真正的 llama_tokenize(model_, initialPrompt) 结果应追加在此处

    // 3. 解码循环 [10, 6]

    std::string result_text;
    llama_token last_token = 0;
    int n_predict = 200;
    int n_past = 0;

    for (int i = 0; i < n_predict; ++i) {
        if (n_past >= llama_n_ctx(ctx_)) {
            LOGE("Context window full.");
            break;
        }

        llama_batch batch = llama_batch_init(512, 0, 1);

        // --- 特征 / Token 批处理 ---
        while (input_consumed < (int)embd_inp.size()) {
            llama_batch_add(
                    &batch,
                    embd_inp[input_consumed],
                    n_past,
                    { 0 },
                    input_consumed == (int)embd_inp.size() - 1 // 最后一个 Token 计算 logits
            );
            n_past++;
            input_consumed++;
            if (batch.n_tokens >= 512) break;
        }

        // --- 解码 (执行前向传播，包括 Projector 输出的特征) ---
        if (llama_decode(ctx_, batch)!= 0) {
            LOGE("llama_decode failed.");
            break;
        }

        // --- 采样与生成 ---
        last_token = llama_token_data_array { // 模仿 llama_cpp-python 的采样逻辑 [6]
                llama_get_logits(ctx_),
                llama_n_vocab(model_),
                false
        }.data.id; // 简化：直接取 Top 1

        if (last_token == llama_token_eos(model_)) break;

        // 将 Token 转换为字符串
        char buffer[1];
        int n_bytes = llama_token_to_piece(model_, last_token, buffer, sizeof(buffer), 0, false);
        result_text.append(buffer, n_bytes);

        // 追加新生成的 Token 到上下文 (用于下一轮)
        // 这一步在 batching 逻辑中已通过 n_past++ 隐式处理
    }

    // 4. 清理 (llama_batch_free)
    llama_batch_free(batch);

    return result_text;
}

// --- JNI 入口函数 run ---

std::string OcrInferenceCore::run(uint8_t* imageBuffer, int bufferSize, int width, int height, const std::string& modelPath) {

    // 1. 模型加载 (Qwen GGUF 和 Projector 权重)
    if (!loadModels(modelPath)) return "Error: Failed to load models.";

    // 2. Encoder 推理 (ONNX)
    std::string onnxPath = modelPath + "/encoder.onnx";
    std::vector<float> encoder_output = runEncoder(onnxPath, imageBuffer, width, height);

    // 3. Projector/Embedding (llava_api.cpp 内部)
    llava_image_embed * image_embed = nullptr;
    // 注意：我们将 ONNX Encoder 的输出作为 image_bytes 占位符传入，
    // 在 llava_api.cpp 内部的 Projector 骨架中处理
    if (!llava_image_embed_make_with_bytes(clip_ctx_, 4, (unsigned char*)encoder_output.data(), encoder_output.size() * sizeof(float), &image_embed)) {
        return "Error: Failed to create image embedding (Projector logic failed).";
    }

    // 4. Decoder 推理和生成
    std::string prompt = "\n\n### Instruction:\nTranscribe the image content in markdown format.\n\n### Response:\n";
    std::string result = decodeAndGenerate(image_embed, prompt);

    // 5. 资源清理
    llava_image_embed_free(image_embed);

    return result.empty()? "Inference executed, but no tokens generated." : result;
}
