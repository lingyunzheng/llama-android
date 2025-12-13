package com.example.llama

import android.util.Log
import org.json.JSONObject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class Model1Summarizer(private val model1: LLamaAndroid) {
    private val TAG = "Model1Summarizer"

    suspend fun summarizeVibeThinkerOutput(
        originalQuestion: String,
        vibethinkerOutput: String
    ): SummaryResult = withContext(Dispatchers.IO) {
        Log.i(TAG, "🔍 Starting Model1 (GLM-4) summary...")
        val startTime = System.currentTimeMillis()

        return@withContext try {
            // 1. 准备上下文：VibeThinker 输出如果太长，取首尾关键信息
            val contextToFeed = if (vibethinkerOutput.length > 15000) {
                vibethinkerOutput.take(2000) +
                    "\n...[middle content omitted for brevity]...\n" +
                    vibethinkerOutput.takeLast(8000)
            } else {
                vibethinkerOutput
            }

            // 2. 简化的 Prompt：因为有 Grammar 约束，不用强调 "JSON ONLY" 了
            // 模型除了填空，别无选择
            val systemPrompt = """
                You are a Logic Summarizer.
                Task: Analyze the 'Raw Trace' and extract the correct logical steps and the final answer.
                Ignore any self-correction or dead ends.
            """.trimIndent()

            val userPrompt = """
                Question: $originalQuestion

                Raw Trace:
                $contextToFeed
            """.trimIndent()

            val fullMessage = "$systemPrompt\n\n$userPrompt"

            // 3. 调用生成，传入 JSON Grammar
            val rawJsonOutput = generateSummaryForGLM4Model(fullMessage)

            // 4. 解析结果
            val (steps, finalAnswer) = parseGLM4Output(rawJsonOutput)

            val elapsed = System.currentTimeMillis() - startTime
            Log.i(TAG, "✅ Summary finished in ${elapsed}ms")

            SummaryResult(
                originalQuestion = originalQuestion,
                steps = steps,
                finalAnswer = finalAnswer,
                briefExplanation = formatToHumanReadable(steps, finalAnswer),
                vibethinkerOutput = vibethinkerOutput,
                timeMsForSummary = elapsed,
                isSuccess = steps.isNotEmpty()
            )

        } catch (e: Exception) {
            val elapsed = System.currentTimeMillis() - startTime
            Log.e(TAG, "❌ Summary failed: ${e.message}", e)
            SummaryResult(
                originalQuestion = originalQuestion,
                steps = emptyList(),
                finalAnswer = "Error: ${e.message}",
                briefExplanation = "",
                vibethinkerOutput = vibethinkerOutput,
                timeMsForSummary = elapsed,
                isSuccess = false,
                diagnosticInfo = "Exception: ${e.stackTraceToString()}"
            )
        }
    }

    private suspend fun generateSummaryForGLM4Model(fullMessage: String): String {
        Log.d(TAG, "📤 Sending request to Model1 with Grammar...")
        val sb = StringBuilder()

        try {
            // ✅ 关键修改：传入 JSON_GRAMMAR
            model1.send(
                message = fullMessage,
                grammar = LLamaAndroid.JSON_GRAMMAR, // 🔥 启用强制 JSON 模式
                maxTokens = 2048,
                temperature = 0.1f, // 低温配合 Grammar 效果极佳
                topP = 0.9f,
                topK = 20
            ).collect { event ->
                sb.append(event.text)
                // 此时 event.text 必定是 JSON 的一部分
            }
        } catch (e: Exception) {
            Log.e(TAG, "Stream error: ${e.message}", e)
            if (sb.isEmpty()) throw e
        }

        val result = sb.toString().trim()
        Log.d(TAG, "✅ Final JSON output: $result")

        if (result.isBlank()) {
            throw Exception("Empty response from Model1")
        }
        return result
    }

    // 简化后的解析逻辑：因为 Grammar 保证了输出一定是合法的 JSON
    private fun parseGLM4Output(jsonString: String): Pair<List<String>, String> {
        return try {
            val jsonObject = JSONObject(jsonString)

            // 提取 steps
            val stepsArray = jsonObject.optJSONArray("steps")
            val steps = mutableListOf<String>()
            if (stepsArray != null) {
                for (i in 0 until stepsArray.length()) {
                    steps.add(stepsArray.optString(i, ""))
                }
            } else {
                // 兼容：有时可能直接输出单字符串
                steps.add(jsonObject.optString("steps", "No steps found"))
            }

            // 提取 final_answer
            val answer = jsonObject.optString("final_answer", "No Answer Found")

            Pair(steps, answer)
        } catch (e: Exception) {
            Log.e(TAG, "JSON parse failed even with Grammar?", e)
            // 如果真的解析失败（极低概率），尝试抢救
            Pair(listOf("Error parsing result"), jsonString)
        }
    }

    private fun formatToHumanReadable(steps: List<String>, finalAnswer: String): String {
        val sb = StringBuilder()
        if (steps.isNotEmpty()) {
            sb.append("**Steps:**\n")
            steps.forEachIndexed { index, step ->
                if (step.isNotBlank()) {
                    sb.append("${index + 1}. $step\n")
                }
            }
            sb.append("\n")
        }

        if (finalAnswer.isNotBlank()) {
            sb.append("**Final Answer:**\n")
            sb.append(finalAnswer)
        }

        return sb.toString().trim()
    }

    data class SummaryResult(
        val originalQuestion: String,
        val steps: List<String>,
        val finalAnswer: String,
        val briefExplanation: String,
        val vibethinkerOutput: String = "",
        val timeMsForSummary: Long = 0,
        val isSuccess: Boolean = true,
        val diagnosticInfo: String = ""
    )
}
