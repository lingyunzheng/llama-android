package com.example.llama

import android.util.Log
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.util.UUID

// Callback Interface
fun interface TokenCallback {
    fun onToken(token: String, type: Int)
}

class LLamaAndroid private constructor() {
    private val TAG = "LLamaAndroidKt"
    private var activeInstanceId: String? = null

    // Helper constant for JSON Grammar
    companion object {
        @Volatile
        private var _instance: LLamaAndroid? = null

        val instance: LLamaAndroid
            get() = _instance ?: synchronized(this) {
                _instance ?: LLamaAndroid().also { _instance = it }
            }

        // ✅ 修复版 Grammar：
        // 1. 将 root 修改为 "ws object ws"，允许前后有空格/换行
        // 2. 优化了 string 的定义，支持转义字符
        val JSON_GRAMMAR = """
            root   ::= ws object ws

            value  ::= object | array | string | number | ("true" | "false" | "null") ws
            object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
            array  ::= "[" ws ( value ("," ws value)* )? "]" ws
            string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
            number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
            ws     ::= [ \t\n]*
        """.trimIndent()
    }

    enum class TokenType {
        ANSWER, REASONING, UNKNOWN
    }

    data class TokenEventWithType(
        val text: String,
        val type: TokenType
    )

    private inner class TokenTypeDetector {
        private var inThinkingBlock = false

        fun detectType(tokenStr: String): TokenType {
            if (tokenStr.contains("Thinking Process:") || tokenStr.contains("<")) {
                inThinkingBlock = true
                return TokenType.REASONING
            }

            if (tokenStr.contains(">")) {
                inThinkingBlock = false
                return TokenType.ANSWER
            }

            return if (inThinkingBlock) TokenType.REASONING else TokenType.ANSWER
        }
    }

    init {
        try {
            System.loadLibrary("llama-android")
            Log.i("LLamaAndroidKt", "✅ Native library loaded successfully")
        } catch (e: UnsatisfiedLinkError) {
            Log.e("LLamaAndroidKt", "❌ Failed to load library", e)
        }
    }

    // =================================================================================
    // JNI Interfaces
    // =================================================================================
    private external fun loadModelInstance(id: String, model: String, mmproj: String?, nCtx: Int): Boolean
    private external fun freeInstance(id: String)

    // ✅ NEW: Added 'grammar' parameter to JNI
    private external fun generateStreamingInstance(
        id: String,
        prompt: String?,
        grammar: String?, // New parameter
        imagePath: String?,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        callback: TokenCallback
    )

    // ✅ NEW: 混合架构核心接口 - 注入图片特征
    // 对应 C++ 中的 Java_com_example_llama_LLamaAndroid_embedImageFeatures
    private external fun embedImageFeatures(
        id: String,
        embeds: FloatArray,
        nTokens: Int,
        nEmbdDim: Int
    ): Boolean

    // =================================================================================
    // Public API
    // =================================================================================

    fun load(modelPath: String, nCtx: Int = 4096): Boolean = loadVision(modelPath, null, nCtx)

    fun loadVision(modelPath: String, mmprojPath: String?, nCtx: Int = 4096): Boolean {
        unload()
        val newId = UUID.randomUUID().toString()
        Log.d(TAG, "🚀 Loading model. Path: $modelPath, nCtx: $nCtx")

        val success = loadModelInstance(newId, modelPath, mmprojPath, nCtx)
        return if (success) {
            activeInstanceId = newId
            Log.i(TAG, "✅ Model loaded successfully. ID: $activeInstanceId")
            true
        } else {
            Log.e(TAG, "❌ JNI returned false. Model load failed.")
            false
        }
    }

    fun unload() {
        activeInstanceId?.let { id ->
            Log.d(TAG, "🔄 Unloading model: $id")
            try {
                freeInstance(id)
            } catch (e: Exception) {
                Log.e(TAG, "❌ Error unloading", e)
            }
        }
        activeInstanceId = null
    }

    /**
     * ✅ NEW: 注入图片特征 (供 OCRModel 调用)
     * 将 ONNX 视觉编码器计算出的 Embeddings 注入到 LLM 的 KV Cache 中
     * @param embeddings float数组，来自 Vision Encoder 输出
     * @param nTokens 图片 Token 数量 (通常 GOT-OCR 为 256)
     * @param hiddenSize 维度 (通常 GOT-OCR 为 1024)
     */
    fun injectImageEmbeds(embeddings: FloatArray, nTokens: Int = 256, hiddenSize: Int = 1024): Boolean {
        val currentId = activeInstanceId ?: return false
        Log.d(TAG, "💉 Injecting ${embeddings.size} floats as image embeddings...")
        return embedImageFeatures(currentId, embeddings, nTokens, hiddenSize)
    }

    /**
     * Send a message to the model.
     * @param grammar If passed LLamaAndroid.JSON_GRAMMAR, forces JSON output.
     */
    fun send(
        message: String,
        imagePath: String? = null,
        grammar: String = "", // ✅ NEW: Optional grammar parameter
        maxTokens: Int = 4096,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        topK: Int = 40,
        repeatPenalty: Float = 1.1f
    ): Flow<TokenEventWithType> = flow {
        val currentId = activeInstanceId
        if (currentId == null) {
            Log.e(TAG, "❌ ERROR: Model not loaded")
            emit(TokenEventWithType("Error: Model not loaded", TokenType.UNKNOWN))
            return@flow
        }

        Log.i(TAG, "📤 send() starting with currentId=$currentId, grammarLength=${grammar.length}")
        val channel = Channel<TokenEventWithType>(Channel.UNLIMITED)
        val detector = TokenTypeDetector()

        val callback = TokenCallback { token, _ ->
            if (token == "DONE") {
                channel.close()
            } else {
                val type = detector.detectType(token)
                channel.trySend(TokenEventWithType(token, type))
            }
        }

        val thread = Thread {
            try {
                Log.d(TAG, "🧵 Background thread starting generateStreamingInstance")
                generateStreamingInstance(
                    currentId,
                    message,
                    grammar, // ✅ Pass grammar to C++
                    imagePath,
                    maxTokens,
                    temperature,
                    topP,
                    topK,
                    repeatPenalty,
                    callback
                )
                Log.d(TAG, "🧵 Background thread completed")
            } catch (e: Exception) {
                Log.e(TAG, "🧵 Background thread error: ${e.message}", e)
                channel.close(e)
            }
        }
        thread.start()

        for (event in channel) {
            emit(event)
        }

        try {
            Log.d(TAG, "⏳ Waiting for background thread to finish...")
            thread.join(5000)
            Log.d(TAG, "✅ Background thread finished")
        } catch (e: InterruptedException) {
            Log.w(TAG, "⚠️ Thread join interrupted: ${e.message}")
        }
    }
}
