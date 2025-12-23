#include <jni.h>
#include <android/log.h>
#include <string>
#include <map>
#include <mutex>
#include <vector>
#include <algorithm>
#include <memory>
#include <cstring>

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
#define LOGD_C(...) __android_log_print(ANDROID_LOG_DEBUG, TAG_CUSTOM, __VA_ARGS__)

static void llama_log_callback_custom(ggml_log_level level, const char *text, void *user_data) {
    (void)user_data;
    if (level == GGML_LOG_LEVEL_ERROR)
        __android_log_print(ANDROID_LOG_ERROR, "LlamaInternal", "%s", text);
    else if (level == GGML_LOG_LEVEL_WARN)
        __android_log_print(ANDROID_LOG_WARN, "LlamaInternal", "%s", text);
    else
        __android_log_print(ANDROID_LOG_INFO, "LlamaInternal", "%s", text);
}

struct LLaVAInstance {
    llama_model* model = nullptr;
    llama_context* ctx_llama = nullptr;
#if ENABLE_VISION
    struct clip_ctx* ctx_clip = nullptr;
#endif
    struct llama_sampler* sampler = nullptr;
    int n_past = 0;

    std::vector<float> image_embeddings;
    int image_n_tokens = 0;
    int image_n_embd = 0;
    bool has_image = false;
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
    llama_model* model = instance->model;

    int model_n_embd = llama_model_n_embd(model);
    if (nEmbdDim != model_n_embd) {
        LOGE_C("❌ Dimension Mismatch! Java:%d, Model:%d", nEmbdDim, model_n_embd);
        return JNI_FALSE;
    }

    jfloat* embeds_raw = env->GetFloatArrayElements(jEmbeds, nullptr);
    if (embeds_raw == nullptr) {
        LOGE_C("❌ Failed to get float array elements");
        return JNI_FALSE;
    }

    LOGI_C("💾 Saving %d image embeddings (%d dims) to instance...", nTokens, nEmbdDim);
    instance->image_embeddings.clear();
    instance->image_embeddings.resize(nTokens * nEmbdDim);
    std::memcpy(
            instance->image_embeddings.data(),
            embeds_raw,
            nTokens * nEmbdDim * sizeof(float)
    );
    instance->image_n_tokens = nTokens;
    instance->image_n_embd = nEmbdDim;
    instance->has_image = true;

    LOGI_C("✅ Image embeddings saved to persistent storage");
    env->ReleaseFloatArrayElements(jEmbeds, embeds_raw, JNI_ABORT);
    return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_llama_LLamaAndroid_loadModelInstance(
        JNIEnv *env, jobject, jstring jInstanceId, jstring jModelPath, jstring jMmprojPath, jint nCtx) {

    std::lock_guard<std::mutex> lock(g_mutex);
    llama_log_set(llama_log_callback_custom, nullptr);

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string modelPath = jstring2string_custom(env, jModelPath);

    LOGI_C("========== loadModelInstance START ==========");
    LOGI_C("Instance ID: %s", instanceId.c_str());
    LOGI_C("Model path: %s", modelPath.c_str());
    LOGI_C("Context size: %d", nCtx);

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.use_mmap = true;

    llama_model* model = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model) {
        LOGE_C("❌ Failed to load model");
        return JNI_FALSE;
    }
    LOGI_C("✅ Model loaded");

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = nCtx;
    ctx_params.n_batch = 4096;

    llama_context* ctx_llama = llama_init_from_model(model, ctx_params);
    if (!ctx_llama) {
        LOGE_C("❌ Failed to init context");
        llama_model_free(model);
        return JNI_FALSE;
    }
    LOGI_C("✅ Context initialized");

    struct clip_ctx* ctx_clip = nullptr;

    LLaVAInstance* instance = new LLaVAInstance();
    instance->model = model;
    instance->ctx_llama = ctx_llama;
    instance->ctx_clip = ctx_clip;
    instance->sampler = nullptr;
    instance->n_past = 0;
    instance->has_image = false;

    g_instances[instanceId] = instance;

    LOGI_C("========== loadModelInstance END (SUCCESS) ==========");
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_generateStreamingInstance(
        JNIEnv *env, jobject, jstring jInstanceId, jstring jPrompt, jstring jGrammar, jstring jImagePath,
        jint maxTokens, jfloat temperature, jfloat topP, jint topK, jfloat repeatPenalty,
        jstring jStopStrings, jobject callback) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string prompt = jstring2string_custom(env, jPrompt);
    std::string grammarStr = jstring2string_custom(env, jGrammar);
    std::string stopStrings = jstring2string_custom(env, jStopStrings);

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

    LOGI_C("========== generateStreamingInstance START ==========");
    LOGI_C("Prompt: %s", prompt.c_str());
    LOGI_C("Max tokens: %d, Temp: %.2f", maxTokens, temperature);
    LOGI_C("Vision context loaded: %s", instance->ctx_clip ? "YES" : "NO");
    LOGI_C("Image has been injected: %s", instance->has_image ? "YES" : "NO");
    if (instance->has_image) {
        LOGI_C("Image tokens: %d, Image embd dim: %d", instance->image_n_tokens, instance->image_n_embd);
    }

    instance->n_past = 0;

    bool add_bos = false;
    std::vector<llama_token> tokens_list;
    int n_tokens = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, add_bos, true);
    if (n_tokens < 0) n_tokens = -n_tokens;
    tokens_list.resize(n_tokens);

    int n_tokens_actual = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                                         tokens_list.data(), tokens_list.size(), add_bos, true);
    tokens_list.resize(n_tokens_actual);

    LOGI_C("Prompt tokens: %d", n_tokens_actual);

    llama_batch batch = llama_batch_init(512, 0, 1);

    // Step 3: Process prompt tokens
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

        if (batch.n_tokens > 0) {
            batch.logits[batch.n_tokens - 1] = true;
        }

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("❌ llama_decode failed for prompt");
            llama_batch_free(batch);
            return;
        }

        instance->n_past += batch_n_tokens;
        tokens_processed += batch_n_tokens;
    }

    LOGI_C("✅ Prompt processed. n_past=%d", instance->n_past);

    // Step 4: Inject image embeddings - CRITICAL FIX
    // 图像 embedding 不应该计算 logits，只用于扩充 context
    if (instance->has_image && instance->image_n_tokens > 0) {
        LOGI_C("🖼️  Step 4: Injecting %d image tokens...", instance->image_n_tokens);

        int chunk_size = 64;
        int processed = 0;

        while (processed < instance->image_n_tokens) {
            int current_chunk = std::min(chunk_size, instance->image_n_tokens - processed);
            batch.n_tokens = 0;

            float* src_ptr = instance->image_embeddings.data() + (processed * instance->image_n_embd);

            for (int i = 0; i < current_chunk; i++) {
                batch.pos[batch.n_tokens] = instance->n_past + i;
                batch.n_seq_id[batch.n_tokens] = 1;
                batch.seq_id[batch.n_tokens][0] = 0;
                // ✅ CRITICAL: ALL image embeddings set to false
                // 图像 embedding 不计算 logits，只用于 context
                batch.logits[batch.n_tokens] = false;
                batch.n_tokens++;
            }

            // ✅ Never set logits[n-1] = true for image embeddings!
            // 不要在最后一个图像 embedding 设置 logits = true

            batch.token = nullptr;
            batch.embd = src_ptr;

            if (llama_decode(ctx, batch) != 0) {
                LOGE_C("❌ llama_decode failed for image embeddings");
                batch.token = nullptr;
                batch.embd = nullptr;
                llama_batch_free(batch);
                return;
            }

            batch.token = nullptr;
            batch.embd = nullptr;

            processed += current_chunk;
            instance->n_past += current_chunk;
            LOGD_C("✓ Image chunk %d processed, n_past=%d", processed / chunk_size, instance->n_past);
        }

        LOGI_C("✅ Image embeddings injected. n_past=%d (context only)", instance->n_past);
    }

    // Step 5: Start generation
    LOGI_C("🚀 Starting generation (n_past=%d)...", instance->n_past);

    int n_decode = 0;
    while (n_decode < maxTokens && instance->n_past < (int)llama_n_ctx(ctx)) {
        llama_token new_token_id = llama_sampler_sample(instance->sampler, ctx, -1);
        llama_sampler_accept(instance->sampler, new_token_id);

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            LOGI_C("🛑 EOG token detected");
            break;
        }

        char buf[256];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);

        if (n > 0 && is_valid_utf8(buf, n)) {
            std::string tokenStr(buf, n);

            if (!stopStrings.empty() && tokenStr.find(stopStrings) != std::string::npos) {
                LOGI_C("🛑 Stop string detected: '%s'", stopStrings.c_str());
                break;
            }

            LOGI_C("Token %d: '%s'", n_decode, tokenStr.c_str());
            jstring jToken = env->NewStringUTF(tokenStr.c_str());
            env->CallVoidMethod(callback, onTokenMethod, jToken, 0);
            env->DeleteLocalRef(jToken);
        }

        // ✅ Re-initialize batch each iteration
        llama_batch_free(batch);
        batch = llama_batch_init(512, 0, 1);

        batch.token[0] = new_token_id;
        batch.pos[0] = instance->n_past;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = true;
        batch.n_tokens = 1;

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("❌ llama_decode failed during generation");
            break;
        }

        instance->n_past++;
        n_decode++;
    }

    LOGI_C("✅ Generation complete. Generated %d tokens", n_decode);
    LOGI_C("========== generateStreamingInstance END ==========");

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
        if (instance->ctx_clip) clip_free(instance->ctx_clip);

        instance->image_embeddings.clear();
        instance->image_embeddings.shrink_to_fit();

        delete instance;
        g_instances.erase(it);

        LOGI_C("✅ Instance freed: %s", instanceId.c_str());
    }
}
