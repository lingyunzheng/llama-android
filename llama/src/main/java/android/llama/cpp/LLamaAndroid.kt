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

    companion object {
        @Volatile
        private var _instance: LLamaAndroid? = null

        val instance: LLamaAndroid
            get() = _instance ?: synchronized(this) {
                _instance ?: LLamaAndroid().also { _instance = it }
            }

        val JSON_GRAMMAR = """
root ::= ws object ws
value ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws ::= [ \t\n]*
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

    // ✅ FIXED: 完整的 JNI 函数签名，包含所有参数
    private external fun generateStreamingInstance(
        id: String,
        prompt: String?,
        grammar: String?,
        imagePath: String?,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        stopStrings: String?,  // ✅ NEW: Stop strings parameter
        callback: TokenCallback
    )

    // ✅ NEW: 注入图片特征接口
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
     * @param stopStrings Optional stop sequence (e.g., "\n" or "Assistant:")
     */
    fun send(
        message: String,
        imagePath: String? = null,
        grammar: String = "",
        maxTokens: Int = 4096,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        topK: Int = 40,
        repeatPenalty: Float = 1.1f,
        stopStrings: String = ""  // ✅ NEW: Optional stop strings parameter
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
                    grammar,  // ✅ Pass grammar to C++
                    imagePath,
                    maxTokens,
                    temperature,
                    topP,
                    topK,
                    repeatPenalty,
                    stopStrings,  // ✅ Pass stopStrings to C++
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
