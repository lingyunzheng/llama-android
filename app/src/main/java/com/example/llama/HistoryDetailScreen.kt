@file:OptIn(ExperimentalMaterial3Api::class)

package com.example.llama

import androidx.compose.material3.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * ✅ 新版历史详情界面 - 完整支持 VibeThinker + Model1
 *
 * 显示结构：
 * 1. 时间戳
 * 2. 问题（来自用户）
 * 3. 完整解释（来自 Model1）- 新增
 * 4. 解题步骤（来自 Model1 总结）
 * 5. 完整推理过程（来自 VibeThinker）- 可折叠
 * 6. 最终答案（来自 Model1）- 突出显示
 * 7. 耗时统计（VibeThinker + Model1）
 */

@Composable
fun HistoryDetailScreen(
    record: HistoryRecord,
    onBackPress: (() -> Unit)? = null
) {
    val dateStr = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.getDefault())
        .format(Date(record.timestamp))

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Solution Detail") },
                navigationIcon = {
                    if (onBackPress != null) {
                        IconButton(onClick = onBackPress) {
                            Icon(
                                Icons.AutoMirrored.Filled.ArrowBack,
                                contentDescription = "Back"
                            )
                        }
                    }
                }
            )
        }
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .padding(innerPadding)
                .padding(16.dp)
                .fillMaxSize(),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            // ==================== 时间信息 ====================
            item {
                Text(
                    text = "Time: $dateStr",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.outline
                )
            }

            item { HorizontalDivider() }

            // ==================== 问题部分 ====================
            item {
                Column {
                    Text(
                        "Question:",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(bottom = 8.dp)
                    )

                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.primaryContainer
                        )
                    ) {
                        Text(
                            text = record.question,
                            modifier = Modifier.padding(12.dp),
                            style = MaterialTheme.typography.bodyMedium,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                }
            }

            item { HorizontalDivider() }

            // ==================== Model1 清晰解释（新增）====================
            if (record.briefExplanation.isNotEmpty()) {
                item {
                    Column {
                        Text(
                            "Solution Explanation (by Model1):",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(bottom = 8.dp)
                        )

                        Card(
                            modifier = Modifier.fillMaxWidth(),
                            colors = CardDefaults.cardColors(
                                containerColor = Color(0xFFFFF9C4) // 浅黄色
                            ),
                            border = androidx.compose.foundation.BorderStroke(
                                1.5.dp,
                                Color(0xFFFBC02D)
                            )
                        ) {
                            Text(
                                text = cleanForDisplay(record.briefExplanation),
                                modifier = Modifier.padding(12.dp),
                                style = MaterialTheme.typography.bodyMedium,
                                color = Color(0xFF7D6E00)
                            )
                        }
                    }
                }

                item { HorizontalDivider() }
            }

            // ==================== 解题步骤（来自 Model1）====================
            item {
                Column {
                    Text(
                        "Solution Steps (Key Steps from Model1):",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(bottom = 12.dp)
                    )

                    val steps = parseSteps(record.keySteps)
                    if (steps.isNotEmpty()) {
                        steps.forEachIndexed { index, step ->
                            StepItemUltimate(
                                stepNumber = index + 1,
                                stepContent = step
                            )

                            if (index < steps.size - 1) {
                                Spacer(modifier = Modifier.height(8.dp))
                            }
                        }
                    } else {
                        Text(
                            "No detailed steps available",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.outline
                        )
                    }
                }
            }

            item { HorizontalDivider() }

            // ==================== 完整推理过程（来自 VibeThinker，可折叠）====================
            if (record.reasoningTrace.isNotEmpty()) {
                item {
                    val isReasoningExpanded = remember { mutableStateOf(false) }

                    Column {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(8.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
                        ) {
                            Text(
                                "Full Reasoning (by VibeThinker):",
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.Bold
                            )

                            TextButton(
                                onClick = { isReasoningExpanded.value = !isReasoningExpanded.value }
                            ) {
                                Text(
                                    if (isReasoningExpanded.value) "Hide" else "Show",
                                    fontSize = 12.sp,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }

                        if (isReasoningExpanded.value) {
                            Card(
                                colors = CardDefaults.cardColors(
                                    containerColor = MaterialTheme.colorScheme.surfaceVariant
                                ),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Text(
                                    text = cleanForDisplay(record.reasoningTrace).take(3000),
                                    modifier = Modifier.padding(12.dp),
                                    style = MaterialTheme.typography.bodySmall,
                                    fontSize = 11.sp,
                                    fontFamily = FontFamily.Monospace
                                )
                            }
                        }
                    }
                }

                item { HorizontalDivider() }
            }

            // ==================== 最终答案（突出显示）====================
            item {
                Column {
                    Text(
                        "Final Answer:",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(bottom = 8.dp)
                    )

                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(
                            containerColor = Color(0xFFE8F5E9) // 浅绿色
                        ),
                        border = androidx.compose.foundation.BorderStroke(
                            2.dp,
                            Color(0xFF4CAF50)
                        )
                    ) {
                        Text(
                            text = cleanForDisplay(record.finalAnswer),
                            modifier = Modifier
                                .padding(16.dp)
                                .fillMaxWidth(),
                            style = MaterialTheme.typography.headlineSmall,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            color = Color(0xFF1B5E20),
                            fontSize = 20.sp
                        )
                    }
                }
            }

            item { HorizontalDivider() }

            // ==================== 耗时统计（新增）====================
            item {
                Column {
                    Text(
                        "Performance Stats:",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(bottom = 8.dp)
                    )

                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.tertiaryContainer
                        )
                    ) {
                        Column(modifier = Modifier.padding(12.dp)) {
                            Text(
                                "VibeThinker reasoning: ${record.timeMs}ms",
                                style = MaterialTheme.typography.bodySmall
                            )

                            if (record.summaryTimeMs > 0) {
                                Text(
                                    "Model1 summarization: ${record.summaryTimeMs}ms",
                                    style = MaterialTheme.typography.bodySmall,
                                    modifier = Modifier.padding(top = 4.dp)
                                )
                                Text(
                                    "Total: ${record.timeMs + record.summaryTimeMs}ms",
                                    style = MaterialTheme.typography.bodySmall,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.padding(top = 4.dp)
                                )
                            }
                        }
                    }
                }
            }

            // 底部间距
            item {
                Spacer(modifier = Modifier.height(32.dp))
            }
        }
    }
}

/**
 * ✅ 终极步骤展示 - 带展开/折叠功能
 */
@Composable
fun StepItemUltimate(
    stepNumber: Int,
    stepContent: String
) {
    val isExpanded = remember { mutableStateOf(stepContent.length > 80) }
    val displayContent = if (isExpanded.value) stepContent else stepContent.take(80) + "..."

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(8.dp),
        horizontalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 步骤编号 - 圆形背景
        Surface(
            modifier = Modifier.size(36.dp),
            shape = androidx.compose.foundation.shape.CircleShape,
            color = MaterialTheme.colorScheme.primary
        ) {
            Text(
                text = stepNumber.toString(),
                modifier = Modifier.wrapContentSize(),
                style = MaterialTheme.typography.labelLarge,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onPrimary
            )
        }

        // 步骤内容
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(top = 4.dp)
        ) {
            Text(
                text = displayContent,
                style = MaterialTheme.typography.bodyMedium
            )

            // ✅ 展开/折叠按钮（仅当步骤过长时显示）
            if (stepContent.length > 80) {
                TextButton(
                    onClick = { isExpanded.value = !isExpanded.value },
                    modifier = Modifier.padding(top = 4.dp)
                ) {
                    Text(
                        text = if (isExpanded.value) "Show less" else "Show more",
                        style = MaterialTheme.typography.labelSmall,
                        fontSize = 10.sp,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
            }
        }
    }
}

/**
 * 从 keySteps 字符串解析步骤
 */
fun parseSteps(keyStepsText: String): List<String> {
    if (keyStepsText.isEmpty()) return emptyList()

    return when {
        keyStepsText.contains("##") -> {
            keyStepsText.split("##").map { it.trim() }.filter { it.isNotEmpty() }
        }

        keyStepsText.contains(Regex("""^\d+[.:]""", RegexOption.MULTILINE)) -> {
            keyStepsText.split(Regex("""^\d+[.:]""", RegexOption.MULTILINE))
                .filter { it.isNotEmpty() }
                .map { it.trim() }
        }

        else -> {
            keyStepsText.split(Regex("""\n+"""))
                .map { it.trim() }
                .filter { it.isNotEmpty() && it.length > 5 }
        }
    }
}

/**
 * 清理文本以供显示
 */
fun cleanForDisplay(text: String): String {
    return text
        .replace(Regex("""<\|[^|]*\|>"""), "")
        .replace(Regex("""<[a-z]+>"""), "")
        .replace(Regex("""</[a-z]+>"""), "")
        .replace(Regex("""\\\(|\\\)"""), "")  // 移除 LaTeX 标记
        .replace(Regex("""[\x00-\x1F]"""), "")
        .replace(Regex("""\s+"""), " ")
        .trim()
        .let { if (it.length > 5000) it.take(5000) + "..." else it }
}
