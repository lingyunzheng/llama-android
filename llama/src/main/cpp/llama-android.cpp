#include <android/log.h>
#include <jni.h>
#include <iomanip>
#include <math.h>
#include <string>
#include <unistd.h>
#include <vector>
#include <map>
#include <mutex>
#include <cstring>
#include <dlfcn.h>
#include <algorithm>
#include <stdexcept>

// Core headers
#include "llama.h"

// Ignore unused function warnings in common.h
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
// #include "common.h" // 如果你没有 common.h，请注释掉这行。为了稳健性建议尽量只依赖 llama.h
#pragma clang diagnostic pop

// =================================================================================
// 🔧 Configuration
#define ENABLE_VISION 1
// =================================================================================

#if ENABLE_VISION
#include "clip.h"
#include "llava.h"
#endif

// =================================================================================
// Part 2: Custom Implementation
// Package: com.example.llama
// =================================================================================

#define TAG_CUSTOM "LlamaAndroid"
#define LOGI_C(...) __android_log_print(ANDROID_LOG_INFO,  TAG_CUSTOM, __VA_ARGS__)
#define LOGE_C(...) __android_log_print(ANDROID_LOG_ERROR, TAG_CUSTOM, __VA_ARGS__)

// Custom Log Callback
static void llama_log_callback_custom(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, "LlamaInternal", "%s", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, "LlamaInternal", "%s", text);
    } else {
        __android_log_print(ANDROID_LOG_INFO, "LlamaInternal", "%s", text);
    }
}

// ✅ 核心修改：增加 n_past 计数器
struct LLaVAInstance {
    llama_model* model     = nullptr;
    llama_context* ctx_llama = nullptr;
#if ENABLE_VISION
    struct clip_ctx* ctx_clip  = nullptr;
#endif
    struct llama_sampler* sampler  = nullptr;

    // ✅ 手动维护 KV Cache 位置，解决 API 兼容性问题
    int n_past = 0;
};

static std::map<std::string, LLaVAInstance*> g_instances;
static std::mutex g_mutex;

static std::string jstring2string_custom(JNIEnv *env, jstring jStr) {
    if (!jStr) return "";
    const char *cstr = env->GetStringUTFChars(jStr, nullptr);
    std::string str(cstr);
    env->ReleaseStringUTFChars(jStr, cstr);
    return str;
}

// UTF-8 Validation
static bool is_valid_utf8(const char* str, int len) {
    int remaining = 0;
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)str[i];
        if (remaining > 0) {
            if ((c & 0xC0) == 0x80) remaining--;
            else return false;
        } else {
            if ((c & 0x80) == 0) continue;
            else if ((c & 0xE0) == 0xC0) remaining = 1;
            else if ((c & 0xF0) == 0xE0) remaining = 2;
            else if ((c & 0xF8) == 0xF0) remaining = 3;
            else return false;
        }
    }
    return remaining == 0;
}

// Sampler initialization
static struct llama_sampler * init_sampler_custom(
        llama_model * model,
        const char * grammar_str,
        float temp, float top_p, int top_k, float repeat_penalty) {

    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(params);

    // 1. Add Grammar (GBNF) Sampler
    if (grammar_str != nullptr && strlen(grammar_str) > 0) {
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        struct llama_sampler * grammar_sampler = llama_sampler_init_grammar(vocab, grammar_str, "root");

        if (grammar_sampler) {
            llama_sampler_chain_add(chain, grammar_sampler);
            LOGI_C("✅ Grammar sampler added successfully");
        } else {
            LOGE_C("❌ Failed to init grammar sampler (Check your GBNF syntax)");
        }
    }

    // 2. Add Penalties
    if (repeat_penalty != 1.0f) {
        llama_sampler_chain_add(
                chain,
                llama_sampler_init_penalties(
                        -1,            // penalty_last_n
                        repeat_penalty,// penalty_repeat
                        0.0f,          // penalty_freq
                        0.0f           // penalty_present
                )
        );
    }

    // 3. Add Sampling Strategies
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(1234)); // Random seed

    return chain;
}

// =================================================================================
// ✅ 新增函数：直接注入 float 数组形式的图片特征 (Hybrid Architecture)
// =================================================================================
// llama-android.cpp

// llama-android.cpp

// llama-android.cpp

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_llama_LLamaAndroid_embedImageFeatures(
        JNIEnv *env,
        jobject /* thiz */,
        jstring jInstanceId,
        jfloatArray jEmbeds,
        jint nTokens,
        jint nEmbdDim) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it == g_instances.end()) {
        LOGE_C("Instance not found for embedding injection");
        return JNI_FALSE;
    }

    LLaVAInstance* instance = it->second;
    llama_context* ctx = instance->ctx_llama;
    llama_model* model = instance->model;

    // 1. 维度检查
    int model_n_embd = llama_n_embd(model);
    if (nEmbdDim != model_n_embd) {
        LOGE_C("❌ Dimension Mismatch! Java says %d, Model expects %d.", nEmbdDim, model_n_embd);
        return JNI_FALSE;
    }

    jfloat* embedsRaw = env->GetFloatArrayElements(jEmbeds, nullptr);
    if (embedsRaw == nullptr) return JNI_FALSE;

    // 2. 准备 Batch
    int chunk_size = 64;

    // 初始化 batch (分配了 token, pos, seq_id 等数组的内存)
    llama_batch batch = llama_batch_init(chunk_size, 0, 1);

    // ⚠️⚠️⚠️ 关键修改：保存原始指针 ⚠️⚠️⚠️
    // llama_batch_init 分配了 token 数组，我们要先存起来，
    // 否则一会把它设为 nullptr 后，原来的内存就泄露了（虽然不会崩，但不好）。
    llama_token* original_token_data = batch.token;

    int start_pos = instance->n_past;
    int processed = 0;

    std::vector<float> chunk_buffer;
    chunk_buffer.resize(chunk_size * nEmbdDim);

    LOGI_C("🚀 Starting Injection (MemSafe): Total=%d, Chunk=%d", nTokens, chunk_size);

    while (processed < nTokens) {
        int current_chunk = std::min(chunk_size, nTokens - processed);

        batch.n_tokens = current_chunk;

        // 3. 数据拷贝
        float* src_ptr = embedsRaw + (processed * nEmbdDim);
        std::memcpy(chunk_buffer.data(), src_ptr, current_chunk * nEmbdDim * sizeof(float));

        for (int i = 0; i < current_chunk; i++) {
            batch.pos[i] = start_pos + processed + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = false;
        }

        // 临时修改指针供 llama_decode 使用
        batch.token = nullptr;           // 告诉模型忽略 token
        batch.embd = chunk_buffer.data(); // 指向我们的数据

        // 4. 解码
        int res = llama_decode(ctx, batch);

        if (res != 0) {
            LOGE_C("❌ llama_decode failed at chunk %d error %d", processed, res);

            // 出错时的清理逻辑也要对
            batch.token = original_token_data; // 还原
            batch.embd = nullptr;              // 还原

            env->ReleaseFloatArrayElements(jEmbeds, embedsRaw, JNI_ABORT);
            llama_batch_free(batch);
            return JNI_FALSE;
        }

        processed += current_chunk;
    }

    instance->n_past += nTokens;
    LOGI_C("✅ Injection Complete. n_past is now %d", instance->n_past);

    // 5. ⚠️⚠️⚠️ 关键修改：还原指针 ⚠️⚠️⚠️
    // 在调用 free 之前，必须把指针还原成 llama_batch_init 初始的状态
    // 否则 free() 会试图释放 chunk_buffer.data() 导致 Scudo 报错
    batch.token = original_token_data;
    batch.embd = nullptr;

    // 现在可以安全释放了
    env->ReleaseFloatArrayElements(jEmbeds, embedsRaw, JNI_ABORT);
    llama_batch_free(batch);

    return JNI_TRUE;
}
// =================================================================================
// 模型加载函数 (保留原有逻辑 + n_past 初始化)
// =================================================================================
extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_llama_LLamaAndroid_loadModelInstance(
        JNIEnv *env,
        jobject /* thiz */,
        jstring jInstanceId,
        jstring jModelPath,
        jstring jMmprojPath,
        jint nCtx) {

    std::lock_guard<std::mutex> lock(g_mutex);
    llama_log_set(llama_log_callback_custom, nullptr);

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string modelPath  = jstring2string_custom(env, jModelPath);
    std::string mmprojPath = jstring2string_custom(env, jMmprojPath);

    LOGI_C("Loading model: %s with n_ctx=%d", modelPath.c_str(), nCtx);

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_mmap     = true;

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model) {
        LOGE_C("Failed to load LLM model.");
        return JNI_FALSE;
    }

#if ENABLE_VISION
    struct clip_ctx* ctx_clip = nullptr;
    if (!mmprojPath.empty()) {
        ctx_clip = clip_model_load(mmprojPath.c_str(), 1);
        if (!ctx_clip) LOGE_C("Failed to load CLIP model");
        else LOGI_C("CLIP model loaded successfully");
    }
#endif

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx   = nCtx;
    ctx_params.n_batch = 2048; // 加大 batch 以支持 Vision
    LOGI_C("🔎 Config check: n_ctx=%d, n_batch=%d", ctx_params.n_ctx, ctx_params.n_batch);
    llama_context* ctx_llama = llama_init_from_model(model, ctx_params);
    if (!ctx_llama) {
        LOGE_C("Failed to create llama context");
#if ENABLE_VISION
        if (ctx_clip) clip_free(ctx_clip);
#endif
        llama_model_free(model);
        return JNI_FALSE;
    }

    LLaVAInstance* instance = new LLaVAInstance();
    instance->model     = model;
    instance->ctx_llama = ctx_llama;
#if ENABLE_VISION
    instance->ctx_clip  = ctx_clip;
#endif
    instance->sampler   = nullptr;
    instance->n_past    = 0; // ✅ 初始化计数器

    g_instances[instanceId] = instance;
    return JNI_TRUE;
}

// =================================================================================
// 文本生成函数 (保留原有逻辑 + 使用 n_past)
// =================================================================================
extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_generateStreamingInstance(
        JNIEnv *env,
        jobject /* thiz */,
        jstring jInstanceId,
        jstring jPrompt,
        jstring jGrammar,
        jstring jImagePath,
        jint   maxTokens,
        jfloat temperature,
        jfloat topP,
        jint   topK,
        jfloat repeatPenalty,
        jobject callback) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string prompt     = jstring2string_custom(env, jPrompt);
    std::string grammarStr = jstring2string_custom(env, jGrammar);
    std::string imagePath  = jstring2string_custom(env, jImagePath);

    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it == g_instances.end()) {
        LOGE_C("Instance not found");
        return;
    }

    LLaVAInstance* instance = it->second;
    llama_context* ctx      = instance->ctx_llama;
    llama_model* model      = instance->model;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    jclass callbackClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;I)V");

    // Initialize Sampler
    if (instance->sampler) {
        llama_sampler_free(instance->sampler);
        instance->sampler = nullptr;
    }

    instance->sampler = init_sampler_custom(
            model,
            grammarStr.empty() ? nullptr : grammarStr.c_str(),
            temperature, topP, topK, repeatPenalty
    );

    // 1. Tokenize Prompt
    std::vector<llama_token> tokens_list;
    int n_tokens = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, true, true);
    if (n_tokens < 0) n_tokens = -n_tokens;

    if (n_tokens <= 0) {
        LOGE_C("Tokenization failed");
        return;
    }

    tokens_list.resize(n_tokens);
    int n_tokens_actual = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens_list.data(), tokens_list.size(), true, true);
    if (n_tokens_actual < 0) n_tokens_actual = -n_tokens_actual;
    tokens_list.resize(n_tokens_actual);

    int n_ctx = llama_n_ctx(ctx);
    int batch_size = 512;
    llama_batch batch = llama_batch_init(batch_size, 0, 1);

    // 2. Process Image from File (Original Logic)
    // 如果有 imagePath 参数，说明是用 GGUF 内置的 Projector 处理文件
#if ENABLE_VISION
    if (!imagePath.empty() && instance->ctx_clip) {
        struct llava_image_embed * embed = llava_image_embed_make_with_filename(instance->ctx_clip, 4, imagePath.c_str());
        if (embed) {
            // 注意：llava_eval_image_embed 通常会自动更新 n_past，
            // 但为了兼容我们手动维护的 n_past，我们需要知道它推进了多少
            int n_past_before = instance->n_past;
            llava_eval_image_embed(ctx, embed, batch_size, &instance->n_past);

            // 确保同步：llava_eval 可能会修改传入的 int*，所以这里已经是最新的了
            llava_image_embed_free(embed);
        }
    }
#endif

    // 3. Eval Prompt Text
    int tokens_processed = 0;
    while (tokens_processed < n_tokens_actual) {
        int batch_n_tokens = std::min(batch_size - 1, n_tokens_actual - tokens_processed);
        batch.n_tokens = 0;

        for (int i = 0; i < batch_n_tokens; ++i) {
            batch.token[batch.n_tokens]   = tokens_list[tokens_processed + i];

            // ✅ 使用手动维护的 n_past
            batch.pos[batch.n_tokens]     = instance->n_past + i;

            batch.n_seq_id[batch.n_tokens]= 1;
            batch.seq_id[batch.n_tokens][0] = 0;
            batch.logits[batch.n_tokens]  = false;
            batch.n_tokens++;
        }

        if (batch.n_tokens > 0) batch.logits[batch.n_tokens - 1] = true;

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("llama_decode failed");
            llama_batch_free(batch);
            return;
        }

        // 更新计数器
        instance->n_past += batch_n_tokens;
        tokens_processed += batch_n_tokens;
    }

    int n_decode = 0;

    // 4. Generation Loop
    while (n_decode < maxTokens && instance->n_past < n_ctx) {

        llama_token new_token_id;
        try {
            new_token_id = llama_sampler_sample(instance->sampler, ctx, -1);
            llama_sampler_accept(instance->sampler, new_token_id);
        } catch (const std::exception& e) {
            LOGE_C("⚠️ Sampler error: %s", e.what());
            break;
        }

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            LOGI_C("EOG token encountered");
            break;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);

        if (n > 0 && is_valid_utf8(buf, n)) {
            std::string tokenStr(buf, n);
            jstring jToken = env->NewStringUTF(tokenStr.c_str());
            env->CallVoidMethod(callback, onTokenMethod, jToken, 0);
            env->DeleteLocalRef(jToken);
        }

        batch.n_tokens       = 0;
        batch.token[0]       = new_token_id;

        // ✅ 使用手动维护的 n_past
        batch.pos[0]         = instance->n_past;

        batch.n_seq_id[0]    = 1;
        batch.seq_id[0][0]   = 0;
        batch.logits[0]      = true;
        batch.n_tokens       = 1;

        if (llama_decode(ctx, batch) != 0) break;

        // 递增计数器
        instance->n_past++;
        n_decode++;
    }

    llama_batch_free(batch);

    jstring jDone = env->NewStringUTF("DONE");
    env->CallVoidMethod(callback, onTokenMethod, jDone, 0);
    env->DeleteLocalRef(jDone);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_freeInstance(
        JNIEnv *env,
        jobject /* thiz */,
        jstring jInstanceId) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it != g_instances.end()) {
        LLaVAInstance* instance = it->second;
        if (instance->sampler) llama_sampler_free(instance->sampler);
        if (instance->ctx_llama) llama_free(instance->ctx_llama);
#if ENABLE_VISION
        if (instance->ctx_clip) clip_free(instance->ctx_clip);
#endif
        if (instance->model) llama_model_free(instance->model);
        delete instance;
        g_instances.erase(it);
    }
}
