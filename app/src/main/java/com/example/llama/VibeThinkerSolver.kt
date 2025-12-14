package com.example.llama

import android.util.Log
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.flow.collect

data class MathResult(
    val isSuccess: Boolean,
    val reasoning: String,
    val finalAnswer: String,
    val reasoningTokenCount: Int,
    val answerTokenCount: Int,
    val reasoningCharCount: Int,
    val answerCharCount: Int,
    val timeMs: Long
)

class VibeThinkerSolver(private val model: LLamaAndroid) {
    private val TAG = "VibeThinkerSolver"

    fun solveMathProblem(
        question: String,
        onTokenReceived: (Int, String) -> Unit // 0 for reasoning, 1 for answer
    ): MathResult {
        Log.i(TAG, "🔍 Solving question...")

        val systemPrompt = """
            You are an expert mathematician solving problems step by step.
            Your task:
            1. First, carefully analyze the problem.
            2. Show your complete reasoning inside <think> tags.
            3. Then provide the final answer.

            Think step by step and show all your work.
        """.trimIndent()

        // Construct user message
        // 注意：新版 LLamaAndroid.send 内部可能已经有简单的模板
        // 如果你需要完全自定义 prompt (如 ChatML 格式)，请直接传
        val userMessage = """
            <|im_start|>user
            $systemPrompt

            $question
            <|im_end|>
            <|im_start|>assistant
        """.trimIndent()

        Log.d(TAG, "📝 Using prompt:\n$userMessage")

        val startTime = System.currentTimeMillis()
        val reasoningText = StringBuilder()
        val answerText = StringBuilder()

        var reasoningTokenCount = 0
        var answerTokenCount = 0

        return try {
            runBlocking {
                // ✅ FIX: Removed formatChat parameter
                model.send(
                    message = userMessage,
                    // formatChat = false, // 已删除
                    maxTokens = 40960, // 增加 token 数以支持完整推理
                    temperature = 0.6f,
                    topP = 0.95f,
                    topK = -1,
                    repeatPenalty = 1.1f
                ).collect { event ->
                    val token = event.text

                    // ✅ FIX: Use TokenType from event
                    when (event.type) {
                        LLamaAndroid.TokenType.REASONING -> {
                            reasoningText.append(token)
                            reasoningTokenCount++
                            onTokenReceived(0, token)
                        }
                        LLamaAndroid.TokenType.ANSWER -> {
                            answerText.append(token)
                            answerTokenCount++
                            onTokenReceived(1, token)
                        }
                        else -> {
                            // 处理未知类型，默认当作答案
                            if (token.isNotEmpty()) {
                                answerText.append(token)
                                answerTokenCount++
                                onTokenReceived(1, token)
                            }
                        }
                    }
                }
            }

            val reasoning = reasoningText.toString()
            val answer = answerText.toString()
            val timeMs = System.currentTimeMillis() - startTime

            Log.i(TAG, "✅ Solve completed in ${timeMs}ms")

            MathResult(
                isSuccess = true,
                reasoning = reasoning,
                finalAnswer = answer.takeLast(1000), // 取最后部分作为答案概览
                reasoningTokenCount = reasoningTokenCount,
                answerTokenCount = answerTokenCount,
                reasoningCharCount = reasoning.length,
                answerCharCount = answer.length,
                timeMs = timeMs
            )

        } catch (e: Exception) {
            Log.e(TAG, "❌ Error solving: ${e.message}", e)
            val timeMs = System.currentTimeMillis() - startTime

            MathResult(
                isSuccess = false,
                reasoning = reasoningText.toString(),
                finalAnswer = "Error: ${e.message}",
                reasoningTokenCount = reasoningTokenCount,
                answerTokenCount = answerTokenCount,
                reasoningCharCount = reasoningText.length,
                answerCharCount = answerText.length,
                timeMs = timeMs
            )
        }
    }
}
