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
#include <stdexcept> // Required for std::exception

// Core headers
#include "llama.h"

// Ignore unused function warnings in common.h
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "common.h"
// ❌ REMOVED: #include "llama-grammar.h" or "common/grammar-parser.h"
// We are using the public API which does not require internal headers.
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

struct LLaVAInstance {
    llama_model* model     = nullptr;
    llama_context* ctx_llama = nullptr;
#if ENABLE_VISION
    struct clip_ctx* ctx_clip  = nullptr;
#endif
    struct llama_sampler* sampler  = nullptr;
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

// ✅ NEW: Sampler initialization with Grammar support (Simplified for new API)
static struct llama_sampler * init_sampler_custom(
        llama_model * model,
        const char * grammar_str,
        float temp, float top_p, int top_k, float repeat_penalty) {

    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(params);

    // 1. Add Grammar (GBNF) Sampler
    // Using the simplified API available in newer llama.cpp versions
    if (grammar_str != nullptr && strlen(grammar_str) > 0) {
        const struct llama_vocab * vocab = llama_model_get_vocab(model);

        // "root" is the default entry point rule name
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
    ctx_params.n_batch = 512;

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

    g_instances[instanceId] = instance;
    return JNI_TRUE;
}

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

    // 1. Tokenize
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

    // 2. Check Context
    int n_ctx = llama_n_ctx(ctx);
    if (n_tokens_actual >= n_ctx) {
        LOGE_C("Prompt too long");
        jstring jErr = env->NewStringUTF("Error: Prompt too long");
        env->CallVoidMethod(callback, onTokenMethod, jErr, 0);
        return;
    }

    // 3. Batch Process
    int batch_size = 512;
    llama_batch batch = llama_batch_init(batch_size, 0, 1);

    int n_past = 0;
#if ENABLE_VISION
    if (!imagePath.empty() && instance->ctx_clip) {
        struct llava_image_embed * embed = llava_image_embed_make_with_filename(instance->ctx_clip, 4, imagePath.c_str());
        if (embed) {
            llava_eval_image_embed(ctx, embed, batch_size, &n_past);
            llava_image_embed_free(embed);
        }
    }
#endif

    // Eval Prompt
    int tokens_processed = 0;
    while (tokens_processed < n_tokens_actual) {
        int batch_n_tokens = std::min(batch_size - 1, n_tokens_actual - tokens_processed);
        batch.n_tokens = 0;

        for (int i = 0; i < batch_n_tokens; ++i) {
            batch.token[batch.n_tokens]   = tokens_list[tokens_processed + i];
            batch.pos[batch.n_tokens]     = n_past + tokens_processed + i;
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
        tokens_processed += batch_n_tokens;
    }

    n_past += n_tokens_actual;
    int n_decode = 0;

    // 4. Generation Loop
    while (n_decode < maxTokens && n_past < n_ctx) {

        // ✅ CRITICAL: Try-Catch block to prevent crashes from Grammar errors
        llama_token new_token_id;
        try {
            // Sample
            new_token_id = llama_sampler_sample(instance->sampler, ctx, -1);

            // Accept (This is where grammar validation might throw exception)
            llama_sampler_accept(instance->sampler, new_token_id);
        } catch (const std::exception& e) {
            LOGE_C("⚠️ Sampler error (Grammar mismatch?): %s", e.what());
            // Force stop generation to avoid crash
            break;
        }

        // Check for EOG (End of Generation)
        if (llama_vocab_is_eog(vocab, new_token_id)) {
            LOGI_C("EOG token encountered (JSON complete or EOS)");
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
        batch.pos[0]         = n_past;
        batch.n_seq_id[0]    = 1;
        batch.seq_id[0][0]   = 0;
        batch.logits[0]      = true;
        batch.n_tokens       = 1;

        ++n_past;
        ++n_decode;

        if (llama_decode(ctx, batch) != 0) break;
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
