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

// 引入核心头文件
#include "llama.h"

// 忽略 common.h 中的未使用函数警告
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "common.h"
#pragma clang diagnostic pop

// =================================================================================
// 🔧 配置区域
// 开启视觉支持 (GLM-4V / LLaVA / Qwen-VL)
// 如果你的 CMakeLists.txt 中没有包含 clip.cpp 和 llava.cpp，请将此值改为 0
#define ENABLE_VISION 1
// =================================================================================

#if ENABLE_VISION
#include "clip.h"
#include "llava.h"
#endif

// =================================================================================
// Part 1: Official Example Implementation (官方标准实现)
// 包名: android.llama.cpp
// =================================================================================

#define TAG "llama-android.cpp"
#define LOGi(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGe(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

// 官方日志回调
static void log_callback(ggml_log_level level, const char * fmt, void * data) {
    if (level == GGML_LOG_LEVEL_ERROR)     __android_log_print(ANDROID_LOG_ERROR, TAG, fmt, data);
    else if (level == GGML_LOG_LEVEL_INFO) __android_log_print(ANDROID_LOG_INFO, TAG, fmt, data);
    else if (level == GGML_LOG_LEVEL_WARN) __android_log_print(ANDROID_LOG_WARN, TAG, fmt, data);
    else __android_log_print(ANDROID_LOG_DEFAULT, TAG, fmt, data);
}

extern "C"
JNIEXPORT jlong JNICALL
Java_android_llama_cpp_LLamaAndroid_load_1model(JNIEnv *env, jobject, jstring filename) {
    llama_model_params model_params = llama_model_default_params();
    auto path_to_model = env->GetStringUTFChars(filename, 0);
    LOGi("Loading model from %s", path_to_model);
    auto model = llama_model_load_from_file(path_to_model, model_params);
    env->ReleaseStringUTFChars(filename, path_to_model);
    if (!model) {
        LOGe("load_model() failed");
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "load_model() failed");
        return 0;
    }
    return reinterpret_cast<jlong>(model);
}

extern "C"
JNIEXPORT void JNICALL
Java_android_llama_cpp_LLamaAndroid_free_1model(JNIEnv *, jobject, jlong model) {
    llama_model_free(reinterpret_cast<llama_model *>(model));
}

extern "C"
JNIEXPORT jlong JNICALL
Java_android_llama_cpp_LLamaAndroid_new_1context(JNIEnv *env, jobject, jlong model) {
    auto * model_ptr = reinterpret_cast<llama_model *>(model);
    if (!model_ptr) {
        LOGe("new_context(): model is null");
        env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "Model is null");
        return 0;
    }
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    auto context = llama_init_from_model(model_ptr, ctx_params);
    if (!context) {
        LOGe("new_context() failed");
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), "new_context() failed");
        return 0;
    }
    return reinterpret_cast<jlong>(context);
}

extern "C"
JNIEXPORT void JNICALL
Java_android_llama_cpp_LLamaAndroid_free_1context(JNIEnv *, jobject, jlong context) {
    llama_free(reinterpret_cast<llama_context *>(context));
}

extern "C"
JNIEXPORT void JNICALL
Java_android_llama_cpp_LLamaAndroid_backend_1free(JNIEnv *, jobject) {
    llama_backend_free();
}

extern "C"
JNIEXPORT void JNICALL
Java_android_llama_cpp_LLamaAndroid_log_1to_1android(JNIEnv *, jobject) {
    llama_log_set(log_callback, NULL);
}

// ... 官方其他函数省略 ...


// =================================================================================
// Part 2: Your Custom Implementation (你的自定义代码)
// 包名: com.example.llama
// =================================================================================

#define TAG_CUSTOM "LlamaAndroid"
#define LOGI_C(...) __android_log_print(ANDROID_LOG_INFO,  TAG_CUSTOM, __VA_ARGS__)
#define LOGE_C(...) __android_log_print(ANDROID_LOG_ERROR, TAG_CUSTOM, __VA_ARGS__)
#define LOGW_C(...) __android_log_print(ANDROID_LOG_WARN,  TAG_CUSTOM, __VA_ARGS__)
#define LOGD_C(...) __android_log_print(ANDROID_LOG_DEBUG, TAG_CUSTOM, __VA_ARGS__)

// ✅ 1. 自定义日志回调函数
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

// ✅ UTF-8 完整性检查函数
// 检查字节序列是否是有效的完整 UTF-8 字符串
static bool is_valid_utf8(const char* str, int len) {
    int remaining = 0;
    for (int i = 0; i < len; i++) {
        unsigned char c = (unsigned char)str[i];
        if (remaining > 0) {
            // 期望的后续字节必须是 10xxxxxx 格式
            if ((c & 0xC0) == 0x80) {
                remaining--;
            } else {
                return false; // 格式错误
            }
        } else {
            // 检查首字节格式，确定需要多少个字节
            if ((c & 0x80) == 0) {
                // ASCII: 0xxxxxxx，0 个额外字节
                continue;
            } else if ((c & 0xE0) == 0xC0) {
                // 2 字节字符: 110xxxxx，需要 1 个额外字节
                remaining = 1;
            } else if ((c & 0xF0) == 0xE0) {
                // 3 字节字符: 1110xxxx，需要 2 个额外字节
                remaining = 2;
            } else if ((c & 0xF8) == 0xF0) {
                // 4 字节字符: 11110xxx，需要 3 个额外字节
                remaining = 3;
            } else {
                // 无效的首字节
                return false;
            }
        }
    }
    // 如果还有待处理的字节，说明字符不完整
    return remaining == 0;
}

// 辅助函数：初始化采样链
static struct llama_sampler * init_sampler_custom(float temp, float top_p, int top_k, float repeat_penalty) {
    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    struct llama_sampler * chain = llama_sampler_chain_init(params);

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

    llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(1234));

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

    // ✅ 3. 注册日志回调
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
        LOGE_C("Failed to load LLM model. Check 'LlamaInternal' logs above for details.");
        return JNI_FALSE;
    }

#if ENABLE_VISION
    struct clip_ctx* ctx_clip = nullptr;
    if (!mmprojPath.empty()) {
        ctx_clip = clip_model_load(mmprojPath.c_str(), 1);
        if (!ctx_clip) {
            LOGE_C("Failed to load CLIP model from %s", mmprojPath.c_str());
        } else {
            LOGI_C("CLIP model loaded successfully");
        }
    }
#endif

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx   = nCtx;
    ctx_params.n_batch = 512;

    // 使用 llama_init_from_model (适配最新 API)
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

    LOGI_C("Model loaded successfully (Instance ID: %s)", instanceId.c_str());
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_llama_LLamaAndroid_generateStreamingInstance(
        JNIEnv *env,
        jobject /* thiz */,
        jstring jInstanceId,
        jstring jPrompt,
        jstring jImagePath,
        jint   maxTokens,
        jfloat temperature,
        jfloat topP,
        jint   topK,
        jfloat repeatPenalty,
        jobject callback) {

    std::string instanceId = jstring2string_custom(env, jInstanceId);
    std::string prompt     = jstring2string_custom(env, jPrompt);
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

    if (instance->sampler) {
        llama_sampler_free(instance->sampler);
        instance->sampler = nullptr;
    }
    instance->sampler = init_sampler_custom(temperature, topP, topK, repeatPenalty);

    // 1. Tokenize
    std::vector<llama_token> tokens_list;
    int n_tokens = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, true, true);
    if (n_tokens < 0) n_tokens = -n_tokens;

    if (n_tokens <= 0) {
        LOGE_C("Tokenization failed");
        jstring jDone = env->NewStringUTF("DONE");
        env->CallVoidMethod(callback, onTokenMethod, jDone, 0);
        return;
    }

    tokens_list.resize(n_tokens);
    int n_tokens_actual = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens_list.data(), tokens_list.size(), true, true);
    if (n_tokens_actual < 0) n_tokens_actual = -n_tokens_actual;
    tokens_list.resize(n_tokens_actual);

    LOGI_C("Tokenized to %d tokens", n_tokens_actual);

    // 2. 检查 Context 溢出
    int n_ctx = llama_n_ctx(ctx);
    if (n_tokens_actual >= n_ctx) {
        LOGE_C("Prompt too long (%d) for context size (%d)", n_tokens_actual, n_ctx);
        jstring jErr = env->NewStringUTF("Error: Prompt exceeds context window");
        env->CallVoidMethod(callback, onTokenMethod, jErr, 0);
        jstring jDone = env->NewStringUTF("DONE");
        env->CallVoidMethod(callback, onTokenMethod, jDone, 0);
        return;
    }

    // 3. Batch 初始化 - ⭐ 修复：使用更安全的大小
    int batch_size = 512; // 固定一个合理的大小，不要超大
    llama_batch batch = llama_batch_init(batch_size, 0, 1);

    if (!batch.token) {
        LOGE_C("Failed to allocate batch");
        return;
    }

    // 处理图片逻辑 (仅当开启 VISION 且有图片路径时)
    int n_past = 0;
#if ENABLE_VISION
    if (!imagePath.empty() && instance->ctx_clip) {
        LOGI_C("Processing image: %s", imagePath.c_str());
        struct llava_image_embed * embed = llava_image_embed_make_with_filename(instance->ctx_clip, 4, imagePath.c_str());
        if (embed) {
            bool ok = llava_eval_image_embed(ctx, embed, batch_size, &n_past);
            llava_image_embed_free(embed);
            if (!ok) {
                LOGE_C("Failed to eval image embed");
            }
        } else {
            LOGE_C("Failed to load image");
        }
    }
#endif

    // 处理文本 - 分批处理，避免一次性加载太多 token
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

        // 只对最后一个 token 预测
        if (batch.n_tokens > 0) {
            batch.logits[batch.n_tokens - 1] = true;
        }

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("llama_decode failed during prompt processing (batch %d)", tokens_processed);
            llama_batch_free(batch);
            jstring jDone = env->NewStringUTF("DONE");
            env->CallVoidMethod(callback, onTokenMethod, jDone, 0);
            return;
        }

        tokens_processed += batch_n_tokens;
    }

    n_past += n_tokens_actual;
    int n_cur    = batch.n_tokens;
    int n_decode = 0;

    // 4. 生成循环
    while (n_decode < maxTokens && n_past < n_ctx) {
        llama_token new_token_id = llama_sampler_sample(instance->sampler, ctx, -1);
        llama_sampler_accept(instance->sampler, new_token_id);

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            LOGI_C("EOG token encountered, stopping generation");
            break;
        }

        char buf[512];
        int n = llama_token_to_piece(vocab, new_token_id, buf, (int)sizeof(buf), 0, true);

        // ⭐ 修复：检查 UTF-8 有效性，防止 NewStringUTF 崩溃
        if (n > 0 && is_valid_utf8(buf, n)) {
            // 只有当是有效完整的 UTF-8 时才发送给 Java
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

        if (llama_decode(ctx, batch) != 0) {
            LOGE_C("llama_decode failed at generation step %d", n_decode);
            break;
        }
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

        if (instance->sampler) { llama_sampler_free(instance->sampler); }
        if (instance->ctx_llama) { llama_free(instance->ctx_llama); }
#if ENABLE_VISION
        if (instance->ctx_clip) { clip_free(instance->ctx_clip); }
#endif
        if (instance->model) { llama_model_free(instance->model); }

        delete instance;
        g_instances.erase(it);

        // 尝试释放内存
        void* handle = dlopen("libc.so", RTLD_NOW);
        if (handle) {
            typedef int (*malloc_trim_func)(size_t);
            malloc_trim_func trim = (malloc_trim_func)dlsym(handle, "malloc_trim");
            if (trim) trim(0);
            dlclose(handle);
        }
    }
}
