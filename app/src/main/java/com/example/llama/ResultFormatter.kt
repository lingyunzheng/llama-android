package com.example.llama

/**
 * 格式化求解结果
 */
object ResultFormatter {

    /**
     * 格式化为 JSON（用于 API 响应）
     */
    fun toJson(result: MathResult): String {
        return buildString {
            append("{")
            append("\"success\":${result.isSuccess},")
            append("\"question\":\"${escapeJson(result.reasoning.take(100))}\",")
            append("\"reasoning\":\"${escapeJson(result.reasoning.take(500))}\",")
            append("\"answer\":\"${escapeJson(result.finalAnswer)}\"")
            append("}")
        }
    }

    /**
     * 格式化为可读的文本（用于日志/显示）
     */
    fun toReadableText(result: MathResult): String {
        return buildString {
            appendLine("=" * 50)
            appendLine("📊 求解结果")
            appendLine("=" * 50)
            appendLine()
            appendLine("📋 原始问题:")
            appendLine(result.reasoning.take(200))
            appendLine()

            if (result.reasoning.isNotEmpty()) {
                appendLine("🧠 推理过程:")
                appendLine(result.reasoning.take(1000))
                appendLine()
            }

            appendLine("✅ 最终答案:")
            appendLine(result.finalAnswer)
            appendLine()

            appendLine("📊 统计信息:")
            appendLine("  推理 Tokens: ${result.reasoningTokenCount}")
            appendLine("  答案 Tokens: ${result.answerTokenCount}")
            appendLine("  推理字符: ${result.reasoningCharCount}")
            appendLine("  答案字符: ${result.answerCharCount}")
            appendLine("  总耗时: ${result.timeMs}ms")
            appendLine("  成功: ${result.isSuccess}")
            appendLine()
        }
    }

    /**
     * 生成 HTML 格式输出
     */
    fun toHtml(result: MathResult): String {
        return buildString {
            append("<div class='math-result'>")
            append("<h2>求解结果</h2>")

            if (!result.isSuccess) {
                append("<div class='error'>${escapeHtml(result.finalAnswer)}</div>")
            } else {
                append("<h3>原始问题</h3>")
                append("<pre>${escapeHtml(result.reasoning.take(200))}</pre>")

                if (result.reasoning.isNotEmpty()) {
                    append("<h3>推理过程</h3>")
                    append("<pre>${escapeHtml(result.reasoning.take(1000))}</pre>")
                }

                append("<h3>最终答案</h3>")
                append("<pre><strong>${escapeHtml(result.finalAnswer)}</strong></pre>")

                append("<h3>统计信息</h3>")
                append("<ul>")
                append("<li>推理 Tokens: ${result.reasoningTokenCount}</li>")
                append("<li>答案 Tokens: ${result.answerTokenCount}</li>")
                append("<li>推理字符: ${result.reasoningCharCount}</li>")
                append("<li>答案字符: ${result.answerCharCount}</li>")
                append("<li>总耗时: ${result.timeMs}ms</li>")
                append("</ul>")
            }

            append("</div>")
        }
    }

    /**
     * 格式化为 Markdown
     */
    fun toMarkdown(result: MathResult): String {
        return buildString {
            appendLine("# 求解结果")
            appendLine()

            if (!result.isSuccess) {
                appendLine("❌ **错误**: ${result.finalAnswer}")
            } else {
                appendLine("## 原始问题")
                appendLine("```")
                appendLine(result.reasoning.take(200))
                appendLine("```")
                appendLine()

                if (result.reasoning.isNotEmpty()) {
                    appendLine("## 推理过程")
                    appendLine("```")
                    appendLine(result.reasoning.take(1000))
                    appendLine("```")
                    appendLine()
                }

                appendLine("## 最终答案")
                appendLine("```")
                appendLine(result.finalAnswer)
                appendLine("```")
                appendLine()

                appendLine("## 统计信息")
                appendLine("| 指标 | 值 |")
                appendLine("|-----|-----|")
                appendLine("| 推理 Tokens | ${result.reasoningTokenCount} |")
                appendLine("| 答案 Tokens | ${result.answerTokenCount} |")
                appendLine("| 推理字符 | ${result.reasoningCharCount} |")
                appendLine("| 答案字符 | ${result.answerCharCount} |")
                appendLine("| 总耗时 | ${result.timeMs}ms |")
                appendLine("| 成功 | ${result.isSuccess} |")
            }
        }
    }

    /**
     * 格式化为 CSV（用于数据导出）
     */
    fun toCsv(results: List<MathResult>): String {
        return buildString {
            // 表头
            appendLine("question,reasoning_tokens,answer_tokens,reasoning_chars,answer_chars,time_ms,success")

            // 数据行
            results.forEach { result: MathResult ->
                append("\"${escapecsv(result.reasoning.take(100))}\",")
                append("${result.reasoningTokenCount},")
                append("${result.answerTokenCount},")
                append("${result.reasoningCharCount},")
                append("${result.answerCharCount},")
                append("${result.timeMs},")
                appendLine("${result.isSuccess}")
            }
        }
    }

    /**
     * 格式化为统计摘要
     */
    fun toStatisticsSummary(results: List<MathResult>): String {
        val successCount = results.count { it.isSuccess }
        val totalCount = results.size
        val avgTime = if (results.isNotEmpty()) results.map { it.timeMs }.average() else 0.0
        val totalReasoningTokens = results.sumOf { it.reasoningTokenCount }
        val totalAnswerTokens = results.sumOf { it.answerTokenCount }
        val totalReasoningChars = results.sumOf { it.reasoningCharCount }
        val totalAnswerChars = results.sumOf { it.answerCharCount }

        return buildString {
            appendLine("📊 统计摘要")
            appendLine("================")
            appendLine("成功率: $successCount / $totalCount (${if (totalCount > 0) (successCount * 100 / totalCount) else 0}%)")
            appendLine("平均耗时: ${String.format("%.2f", avgTime)}ms")
            appendLine("总推理 Tokens: $totalReasoningTokens")
            appendLine("总答案 Tokens: $totalAnswerTokens")
            appendLine("总推理字符: $totalReasoningChars")
            appendLine("总答案字符: $totalAnswerChars")
        }
    }

    // ===== 辅助函数 =====

    private fun escapeJson(text: String): String {
        return text
            .replace("\\", "\\\\")
            .replace("\"", "\\\"")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
    }

    private fun escapeHtml(text: String): String {
        return text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")
            .replace("'", "&#39;")
    }

    private fun escapecsv(text: String): String {
        return if (text.contains(",") || text.contains("\"") || text.contains("\n")) {
            "\"${text.replace("\"", "\"\"")}\""
        } else {
            text
        }
    }

    private operator fun String.times(count: Int): String {
        return this.repeat(count)
    }
}
