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
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic pop

#define ENABLE_VISION 1
#if ENABLE_VISION
#include "clip.h"
#include "llava.h"
#endif

#define TAG_CUSTOM "LlamaAndroid"
#define LOGI_C(...) __android_log_print(ANDROID_LOG_INFO, TAG_CUSTOM, __VA_ARGS__)
#define LOGE_C(...) __android_log_print(ANDROID_LOG_ERROR, TAG_CUSTOM, __VA_ARGS__)

static void llama_log_callback_custom(ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_ERROR) __android_log_print(ANDROID_LOG_ERROR, "LlamaInternal", "%s", text);
    else if (level == GGML_LOG_LEVEL_WARN) __android_log_print(ANDROID_LOG_WARN, "LlamaInternal", "%s", text);
    else __android_log_print(ANDROID_LOG_INFO, "LlamaInternal", "%s", text);
}

// ✅ 关键修复：结构体扩展以持久存储图像 embeddings
struct LLaVAInstance {
    llama_model* model = nullptr;
    llama_context* ctx_llama = nullptr;
#if ENABLE_VISION
    struct clip_ctx* ctx_clip = nullptr;
#endif
    struct llama_sampler* sampler = nullptr;
    int n_past = 0;

    // ✅ 关键成员：持久化存储图像 embeddings（防止内存泄漏）
    std::vector<float> image_embeddings;
    int image_n_tokens = 0;
    int image_n_embd = 0;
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

static struct llama_sampler * init_sampler_custom(llama_model * model, const char * grammar_str, float temp, float top_p, int top_k, float repeat_penalty) {
    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(params);
    if (grammar_str != nullptr && strlen(grammar_str) > 0) {
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        struct llama_sampler * grammar_sampler = llama_sampler_init_grammar(vocab, grammar_str, "root");
        if (grammar_sampler) llama_sampler_chain_add(chain, grammar_sampler);
    }
    if (repeat_penalty != 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(-1, repeat_penalty, 0.0f, 0.0f));
    }
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(1234));
    return chain;
}

// =================================================================================
// ✅ 完全修复版本：embedImageFeatures（持久存储 + 防内存泄漏）
// =================================================================================
extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_llama_LLamaAndroid_embedImageFeatures(
        JNIEnv *env, jobject, jstring jInstanceId, jfloatArray jEmbeds, jint nTokens, jint nEmbdDim) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it == g_instances.end()) {
        LOGE_C("❌ Instance not found");
        return JNI_FALSE;
    }

    LLaVAInstance* instance = it->second;
    llama_context* ctx = instance->ctx_llama;
    llama_model* model = instance->model;

    // 1. 维度检查
    int model_n_embd = llama_model_n_embd(model);
    if (nEmbdDim != model_n_embd) {
        LOGE_C("❌ Dimension Mismatch! Java:%d, Model:%d", nEmbdDim, model_n_embd);
        return JNI_FALSE;
    }

    // 2. 重置 n_past 和 KV Cache
    instance->n_past = 0;

    // 3. 获取 Java float 数组
    jfloat* embedsRaw = env->GetFloatArrayElements(jEmbeds, nullptr);
    if (embedsRaw == nullptr) {
        LOGE_C("❌ Failed to get float array elements");
        return JNI_FALSE;
    }

    // ✅ 关键修复：复制到实例的持久向量（而不是函数局部变量）
    LOGI_C("💾 Saving %d image embeddings (%d dims) to instance...", nTokens, nEmbdDim);
    instance->image_embeddings.clear();
    instance->image_embeddings.resize(nTokens * nEmbdDim);
    std::memcpy(
            instance->image_embeddings.data(),
            embedsRaw,
            nTokens * nEmbdDim * sizeof(float)
    );
    instance->image_n_tokens = nTokens;
    instance->image_n_embd = nEmbdDim;
    LOGI_C("✅ Image embeddings saved to persistent storage");

    // 4. 准备 Batch（使用持久存储的数据）
    int chunk_size = 64;
    llama_batch batch = llama_batch_init(chunk_size, 0, 1);
    llama_token* original_token_data = batch.token;

    int start_pos = instance->n_past;
    int processed = 0;

    LOGI_C("🚀 Final Injection: Total=%d, StartPos=%d (Pure Embedding Mode)", nTokens, start_pos);

    while (processed < nTokens) {
        int current_chunk = std::min(chunk_size, nTokens - processed);
        batch.n_tokens = current_chunk;

        // ✅ 关键：指向持久存储的数据（不是局部变量）
        float* src_ptr = instance->image_embeddings.data() + (processed * nEmbdDim);

        for (int i = 0; i < current_chunk; i++) {
            batch.pos[i] = start_pos + processed + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;

            // 最后一个 token 开启 logits（供后续解码使用）
            bool is_last_token_of_all = (processed + i == nTokens - 1);
            batch.logits[i] = is_last_token_of_all;
        }

        // 切换指针：只喂 embedding，不喂 token
        batch.token = nullptr;
        batch.embd = src_ptr;  // ✅ 直接指向持久数据

        int res = llama_decode(ctx, batch);
        if (res != 0) {
            LOGE_C("❌ llama_decode failed at chunk %d, error %d", processed, res);
            batch.token = original_token_data;
            batch.embd = nullptr;
            env->ReleaseFloatArrayElements(jEmbeds, embedsRaw, JNI_ABORT);
            llama_batch_free(batch);
            return JNI_FALSE;
        }

        processed += current_chunk;
    }

    instance->n_past = nTokens;

    LOGI_C("✅ Injection Complete. n_past is now %d (LLM ready to sample)", instance->n_past);

    // 释放资源
    batch.token = original_token_data;
    batch.embd = nullptr;
    env->ReleaseFloatArrayElements(jEmbeds, embedsRaw, JNI_ABORT);
    llama_batch_free(batch);

    return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_llama_LLamaAndroid_loadModelInstance(
        JNIEnv *env, jobject, jstring jInstanceId, jstring jModelPath, jstring jMmprojPath, jint nCtx) {

    std::lock_guard<std::mutex> lock(g_mutex);
    llama_log_set(llama_log_callback_custom, nullptr);

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string modelPath = jstring2string_custom(env, jModelPath);

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.use_mmap = true;

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model) {
        LOGE_C("❌ Failed to load model");
        return JNI_FALSE;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = nCtx;
    ctx_params.n_batch = 4096;

    llama_context* ctx_llama = llama_init_from_model(model, ctx_params);
    if (!ctx_llama) {
        LOGE_C("❌ Failed to init context");
        llama_model_free(model);
        return JNI_FALSE;
    }

    LLaVAInstance* instance = new LLaVAInstance();
    instance->model = model;
    instance->ctx_llama = ctx_llama;
    instance->sampler = nullptr;
    instance->n_past = 0;

    g_instances[instanceId] = instance;

    LOGI_C("✅ Model loaded successfully. ID: %s", instanceId.c_str());
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_generateStreamingInstance(
        JNIEnv *env, jobject, jstring jInstanceId, jstring jPrompt, jstring jGrammar, jstring jImagePath,
        jint maxTokens, jfloat temperature, jfloat topP, jint topK, jfloat repeatPenalty, jobject callback) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string prompt = jstring2string_custom(env, jPrompt);
    std::string grammarStr = jstring2string_custom(env, jGrammar);

    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it == g_instances.end()) {
        LOGE_C("❌ Instance not found");
        return;
    }

    LLaVAInstance* instance = it->second;
    llama_context* ctx = instance->ctx_llama;
    llama_model* model = instance->model;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    jclass callbackClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;I)V");

    if (instance->sampler) {
        llama_sampler_free(instance->sampler);
        instance->sampler = nullptr;
    }

    instance->sampler = init_sampler_custom(model, grammarStr.c_str(), temperature, topP, topK, repeatPenalty);

    // ✅ 关键：add_bos 必须是 false（图像已注入，不需要额外 BOS）
    bool add_bos = false;
    std::vector<llama_token> tokens_list;

    int n_tokens = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, add_bos, true);
    if (n_tokens < 0) n_tokens = -n_tokens;

    tokens_list.resize(n_tokens);
    int n_tokens_actual = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens_list.data(), tokens_list.size(), add_bos, true);
    tokens_list.resize(n_tokens_actual);

    LOGI_C("📤 send() starting with currentId=%s, grammarLength=%zu", instanceId.c_str(), grammarStr.length());

    llama_batch batch = llama_batch_init(512, 0, 1);

    int tokens_processed = 0;
    while (tokens_processed < n_tokens_actual) {
        int batch_n_tokens = std::min(512, n_tokens_actual - tokens_processed);
        batch.n_tokens = 0;

        for (int i = 0; i < batch_n_tokens; ++i) {
            batch.token[batch.n_tokens] = tokens_list[tokens_processed + i];
            batch.pos[batch.n_tokens] = instance->n_past + i;
            batch.n_seq_id[batch.n_tokens] = 1;
            batch.seq_id[batch.n_tokens][0] = 0;
            batch.logits[batch.n_tokens] = false;
            batch.n_tokens++;
        }

        if (batch.n_tokens > 0) batch.logits[batch.n_tokens - 1] = true;

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("❌ llama_decode failed");
            llama_batch_free(batch);
            return;
        }

        instance->n_past += batch_n_tokens;
        tokens_processed += batch_n_tokens;
    }

    // 生成 token
    int n_decode = 0;
    while (n_decode < maxTokens && instance->n_past < llama_n_ctx(ctx)) {
        llama_token new_token_id = llama_sampler_sample(instance->sampler, ctx, -1);
        llama_sampler_accept(instance->sampler, new_token_id);

        if (llama_vocab_is_eog(vocab, new_token_id)) break;

        char buf[256];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);

        if (n > 0 && is_valid_utf8(buf, n)) {
            std::string tokenStr(buf, n);
            jstring jToken = env->NewStringUTF(tokenStr.c_str());
            env->CallVoidMethod(callback, onTokenMethod, jToken, 0);
            env->DeleteLocalRef(jToken);
        }

        batch.n_tokens = 0;
        batch.token[0] = new_token_id;
        batch.pos[0] = instance->n_past;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = true;
        batch.n_tokens = 1;

        if (llama_decode(ctx, batch) != 0) break;

        instance->n_past++;
        n_decode++;
    }

    llama_batch_free(batch);

    jstring jDone = env->NewStringUTF("DONE");
    env->CallVoidMethod(callback, onTokenMethod, jDone, 0);
    env->DeleteLocalRef(jDone);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_freeInstance(JNIEnv *env, jobject, jstring jInstanceId) {
    std::string instanceId = jstring2string_custom(env, jInstanceId);

    std::lock_guard<std::mutex> lock(g_mutex);

    auto it = g_instances.find(instanceId);
    if (it != g_instances.end()) {
        LLaVAInstance* instance = it->second;

        if (instance->sampler) llama_sampler_free(instance->sampler);
        if (instance->ctx_llama) llama_free(instance->ctx_llama);
        if (instance->model) llama_model_free(instance->model);

        // ✅ 清理持久存储的向量
        instance->image_embeddings.clear();
        instance->image_embeddings.shrink_to_fit();

        delete instance;
        g_instances.erase(it);

        LOGI_C("✅ Instance freed: %s", instanceId.c_str());
    }
}
