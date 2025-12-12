package com.example.llama

import android.util.Log
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import java.util.UUID

// 回调接口
fun interface TokenCallback {
    fun onToken(token: String, type: Int)
}

class LLamaAndroid private constructor() {

    private val TAG = "LLamaAndroidKt"
    private var activeInstanceId: String? = null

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
            if (tokenStr.contains("Thinking Process:") || tokenStr.contains("<think>")) {
                inThinkingBlock = true
                return TokenType.REASONING
            }
            if (tokenStr.contains("</think>")) {
                inThinkingBlock = false
                return TokenType.ANSWER
            }
            return if (inThinkingBlock) TokenType.REASONING else TokenType.ANSWER
        }
    }

    companion object {
        @Volatile
        private var _instance: LLamaAndroid? = null

        val instance: LLamaAndroid
            get() = _instance ?: synchronized(this) {
                _instance ?: LLamaAndroid().also { _instance = it }
            }

        init {
            try {
                System.loadLibrary("llama-android")
                Log.i("LLamaAndroidKt", "✅ Native library loaded successfully")
            } catch (e: UnsatisfiedLinkError) {
                Log.e("LLamaAndroidKt", "❌ Failed to load library", e)
            }
        }
    }

    // ✅ JNI 接口：新增 nCtx 参数
    private external fun loadModelInstance(id: String, model: String, mmproj: String?, nCtx: Int): Boolean
    private external fun freeInstance(id: String)
    private external fun generateStreamingInstance(
        id: String,
        prompt: String?,
        imagePath: String?,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        callback: TokenCallback
    )

    /**
     * 加载模型
     * @param nCtx 上下文窗口大小。
     * - VibeThinker (大模型) 建议 4096 或 8192
     * - Model1 (总结模型) 建议 2048 以节省内存
     */
    fun load(modelPath: String, nCtx: Int = 4096): Boolean = loadVision(modelPath, null, nCtx)

    fun loadVision(modelPath: String, mmprojPath: String?, nCtx: Int = 4096): Boolean {
        unload() // 先卸载旧的

        val newId = UUID.randomUUID().toString()
        Log.d(TAG, "🚀 Loading model. Path: $modelPath, nCtx: $nCtx")

        // 传递 nCtx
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

    fun send(
        message: String,
        imagePath: String? = null,
        maxTokens: Int = 4096,
        temperature: Float = 0.7f,
        topP: Float = 0.9f,
        topK: Int = 40,
        repeatPenalty: Float = 1.1f
    ): Flow<TokenEventWithType> = flow {
        val currentId = activeInstanceId
        if (currentId == null) {
            emit(TokenEventWithType("Error: Model not loaded", TokenType.UNKNOWN))
            return@flow
        }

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
                generateStreamingInstance(
                    currentId,
                    message,
                    imagePath,
                    maxTokens,
                    temperature,
                    topP,
                    topK,
                    repeatPenalty,
                    callback
                )
            } catch (e: Exception) {
                channel.close(e)
            }
        }
        thread.start()

        for (event in channel) {
            emit(event)
        }
    }
}
