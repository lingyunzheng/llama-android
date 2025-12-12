package com.example.llama

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.flow.collect

class Model1Summarizer(private val model1: LLamaAndroid) {
    private val TAG = "Model1Summarizer"
    private val MAX_STEPS = 3

    suspend fun summarizeVibeThinkerOutput(originalQuestion: String, vibethinkerOutput: String): SummaryResult = withContext(Dispatchers.IO) {
        Log.i(TAG, "🔍 Starting Model1 (GLM-4) summary...")

        val startTime = System.currentTimeMillis()

        return@withContext try {
            val summary = generateSummaryForGLM4Model(originalQuestion, vibethinkerOutput)
            val (steps, answer) = parseGLM4Output(summary)

            val elapsed = System.currentTimeMillis() - startTime
            Log.i(TAG, "✅ Summary finished in ${elapsed}ms")

            SummaryResult(
                originalQuestion = originalQuestion,
                steps = steps,
                finalAnswer = answer,
                briefExplanation = summary,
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
                diagnosticInfo = "Exception: ${e.message}"
            )
        }
    }

    private suspend fun generateSummaryForGLM4Model(originalQuestion: String, vibethinkerOutput: String): String {
        // Construct System Prompt for GLM-4
        val systemPrompt = """
            You are a helpful assistant that summarizes mathematical solutions concisely.
            IMPORTANT: Output EXACTLY 4 lines in this format (nothing else):
            Step 1: [ONE sentence]
            Step 2: [ONE sentence]
            Step 3: [ONE sentence]
            Final Answer: [solution, one line only]
        """.trimIndent()

        val essentialOutput = vibethinkerOutput
            .split("\n")
            .filter { it.isNotBlank() && it.length > 3 }
            .take(15) // Limit context
            .joinToString("\n")

        val userPrompt = """
            Question: $originalQuestion

            Solution notes:
            $essentialOutput

            Now output EXACTLY the 4-line format above. NO extra text.
        """.trimIndent()

        // Combine for the single message interface
        // GLM-4 template is handled inside LLamaAndroid.send or we pass full text if needed
        val fullMessage = "$systemPrompt\n\n$userPrompt"

        Log.d(TAG, "📤 Sending request to Model1...")

        val sb = StringBuilder()

        try {
            // ✅ FIX: Use generic send() method
            model1.send(
                message = fullMessage,
                maxTokens = 200,
                temperature = 0.3f,
                topP = 0.8f,
                topK = 15
            ).collect { event ->
                // ✅ FIX: Correct reference to LLamaAndroid.TokenType
                // Assuming TokenEventWithType has 'type' and 'text' fields
                if (event.type == LLamaAndroid.TokenType.ANSWER) {
                    sb.append(event.text)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Stream collection error: ${e.message}")
            if (sb.isEmpty()) throw e
        }

        val result = sb.toString().trim()
        if (result.isBlank()) {
            throw Exception("Empty response from Model1")
        }
        return result
    }

    private fun parseGLM4Output(text: String): Pair<List<String>, String> {
        val steps = mutableListOf<String>()
        var finalAnswer = ""

        val lines = text.split("\n").map { it.trim() }.filter { it.isNotBlank() }

        for (line in lines) {
            when {
                line.startsWith("Step 1", ignoreCase = true) -> steps.add(line.substringAfter(":").trim())
                line.startsWith("Step 2", ignoreCase = true) -> steps.add(line.substringAfter(":").trim())
                line.startsWith("Step 3", ignoreCase = true) -> steps.add(line.substringAfter(":").trim())

                (line.startsWith("Final Answer", ignoreCase = true) || line.startsWith("Answer", ignoreCase = true)) -> {
                    finalAnswer = line.substringAfter(":").trim()
                }

                // Fallback parsing for unstructured output
                !line.startsWith("Step") && !line.startsWith("Final") && steps.size < MAX_STEPS -> {
                    if (line.length in 10..200) steps.add(line)
                }
            }
        }

        if (finalAnswer.isEmpty() && steps.isNotEmpty()) {
            finalAnswer = steps.last() // Last step as answer fallback
        }

        if (finalAnswer.isEmpty()) finalAnswer = "Unable to extract final answer"

        return Pair(steps, finalAnswer)
    }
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
