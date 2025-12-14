package com.example.llama

import android.util.Log
import org.json.JSONObject
import org.json.JSONException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.regex.Pattern

/**
 * Model1Summarizer: Extract after </think> and summarize with Qwen2.5-3B
 * Strategy: Only process content after Vibethinker's reasoning ends
 */
class Model1Summarizer(private val model1: LLamaAndroid) {

    private val TAG = "Model1Summarizer"

    /**
     * Main function: Extract content after </think> and summarize
     */
    suspend fun summarizeVibeThinkerOutput(
        originalQuestion: String,
        vibethinkerOutput: String
    ): SummaryResult = withContext(Dispatchers.IO) {
        Log.i(TAG, "🔍 Starting Qwen2.5-3B summarization...")
        val totalStart = System.currentTimeMillis()

        return@withContext try {
            // ⏱️ Stage 1: Extract content after </think>
            val t1 = System.currentTimeMillis()
            val contextToFeed = extractAfterThink(vibethinkerOutput)

            if (contextToFeed.isBlank()) {
                throw Exception("No content found after </think>")
            }

            Log.i(TAG, "⏱️ Stage 1 (Extract after </think>): ${System.currentTimeMillis() - t1}ms")
            Log.i(TAG, "📏 Extracted ${contextToFeed.length} chars")

            // ⏱️ Stage 2: Build prompt
            val t2 = System.currentTimeMillis()
            val fullMessage = buildPrompt(originalQuestion, contextToFeed)
            Log.i(TAG, "⏱️ Stage 2 (Build Prompt): ${System.currentTimeMillis() - t2}ms")

            // ⏱️ Stage 3: Model generation
            val t3 = System.currentTimeMillis()
            val rawOutput = generateSummaryWithQwen(fullMessage)
            val genTime = System.currentTimeMillis() - t3
            Log.i(TAG, "⏱️ Stage 3 (Model Gen): ${genTime}ms ← PREFILL BOTTLENECK")

            // ⏱️ Stage 4: Parse JSON
            val t4 = System.currentTimeMillis()
            val (steps, finalAnswer) = parseJsonOutput(rawOutput)
            Log.i(TAG, "⏱️ Stage 4 (Parse JSON): ${System.currentTimeMillis() - t4}ms")

            val elapsed = System.currentTimeMillis() - totalStart
            Log.i(TAG, "✅ Total time: ${elapsed}ms")

            SummaryResult(
                originalQuestion = originalQuestion,
                steps = steps,
                finalAnswer = finalAnswer,
                briefExplanation = formatToHumanReadable(steps, finalAnswer),
                vibethinkerOutput = vibethinkerOutput,
                timeMsForSummary = elapsed,
                isSuccess = steps.isNotEmpty() && finalAnswer.isNotBlank()
            )

        } catch (e: Exception) {
            Log.e(TAG, "❌ Summary failed", e)
            SummaryResult(
                originalQuestion = originalQuestion,
                steps = emptyList(),
                finalAnswer = "Error: ${e.message}",
                briefExplanation = "Processing failed.",
                isSuccess = false
            )
        }
    }

    /**
     * Extract content after </think> tag
     * This is the key optimization - skip the long reasoning chain
     */
    private fun extractAfterThink(text: String): String {
        // Method 1: Find exact </think> tag
        val thinkEndIndex = text.indexOf("</think>")

        if (thinkEndIndex != -1) {
            // Found </think>, return everything after it
            val afterThink = text.substring(thinkEndIndex + "</think>".length).trim()
            Log.d(TAG, "✅ Found </think> at position $thinkEndIndex")
            Log.d(TAG, "📊 Content after </think>: ${afterThink.take(200)}...")
            return afterThink
        }

        // Method 2: Fallback if no </think> tag - extract last 15%
        Log.w(TAG, "⚠️ No </think> tag found, using fallback (last 15%)")
        val keepPercent = 0.15f
        val startIdx = (text.length * (1 - keepPercent)).toInt()
        return text.substring(startIdx)
    }

    /**
     * Build the complete prompt with Plan C constraints
     */
    /**
     * Build minimal prompt - drastically reduce system message size
     */
    private fun buildPrompt(originalQuestion: String, reasoning: String): String {
        return """
<|system|>
You are a math solution summarizer. Extract final answer and 2-3 key steps. Output valid JSON only:
{"final_answer": "...", "steps": ["...", "..."]}

<|user|>
【Problem】$originalQuestion

【Solution】
$reasoning

Output JSON:
<|assistant|>
    """.trimIndent()
    }


    /**
     * Generate summary using Qwen2.5-3B with Plan C parameters
     */
    private suspend fun generateSummaryWithQwen(fullMessage: String): String {
        val sb = StringBuilder()

        try {
            Log.d(TAG, "📤 Sending prompt to model (${fullMessage.length} chars)")
            model1.send(
                message = fullMessage,
                grammar = "",
                maxTokens = 150,
                temperature = 0.15f,
                topP = 0.85f,
                topK = 40,
                repeatPenalty = 1.10f
            ).collect { event ->
                sb.append(event.text)
            }
        } catch (e: Exception) {
            if (sb.isEmpty()) throw e
        }

        val res = sb.toString().trim()
        if (res.isBlank()) throw Exception("Empty response from Qwen model")

        Log.d(TAG, "📥 Model output (${res.length} chars): ${res.take(200)}")
        return res
    }

    /**
     * Parse JSON output with robustness
     */
    private fun parseJsonOutput(text: String): Pair<List<String>, String> {
        return try {
            // Non-greedy regex to find first JSON object
            val pattern = Pattern.compile("\\{[\\s\\S]*?\\}", Pattern.DOTALL)
            val matcher = pattern.matcher(text)

            if (!matcher.find()) {
                Log.w(TAG, "❌ No JSON found in output")
                return Pair(listOf("Could not extract JSON"), text)
            }

            val jsonString = matcher.group(0)
            Log.d(TAG, "✅ Extracted JSON: $jsonString")

            val jsonObject = JSONObject(jsonString)

            // Extract steps
            val steps = mutableListOf<String>()
            val stepsJson = jsonObject.optJSONArray("steps")

            if (stepsJson != null) {
                for (i in 0 until minOf(stepsJson.length(), 3)) {
                    val step = stepsJson.optString(i).trim()
                    if (step.isNotBlank()) {
                        steps.add(step.take(60))
                    }
                }
            } else {
                val stepStr = jsonObject.optString("steps", "").trim()
                if (stepStr.isNotBlank()) {
                    steps.add(stepStr.take(60))
                }
            }

            // Extract final answer
            val finalAnswer = jsonObject.optString("final_answer", "").trim()

            val safeSteps = if (steps.isNotEmpty()) steps else listOf("No steps extracted")
            val safeAnswer = if (finalAnswer.isNotBlank()) finalAnswer else "No answer extracted"

            Log.d(TAG, "📊 Parsed: ${safeSteps.size} steps, answer length=${safeAnswer.length}")
            Pair(safeSteps, safeAnswer)

        } catch (e: JSONException) {
            Log.w(TAG, "❌ JSON parsing failed: ${e.message}")
            Pair(listOf("JSON parse error"), text.take(100))
        } catch (e: Exception) {
            Log.w(TAG, "❌ Parsing error: ${e.message}")
            Pair(listOf("Parsing error"), text.take(100))
        }
    }

    /**
     * Format steps and answer for UI display
     */
    private fun formatToHumanReadable(steps: List<String>, finalAnswer: String): String {
        if (steps.isEmpty() || finalAnswer.isBlank()) {
            return "Failed to extract summary"
        }

        val stepsStr = steps.mapIndexed { i, s -> "${i + 1}. $s" }.joinToString("\n")
        return "**Final Answer:**\n$finalAnswer\n\n**Key Steps:**\n$stepsStr"
    }
}

/**
 * Data class for summarization result
 */
data class SummaryResult(
    val originalQuestion: String,
    val steps: List<String>,
    val finalAnswer: String,
    val briefExplanation: String,
    val vibethinkerOutput: String = "",
    val timeMsForSummary: Long = 0,
    val isSuccess: Boolean = true
)
