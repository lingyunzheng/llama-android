package com.example.llama

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp

/**
 * ✅ VibeThinkerScreen - 纯净版解题界面
 * * 移除了相机/相册逻辑（已迁移至 OCRScreen），专注于文本输入和结果展示。
 * 当 OCR 识别成功后，会自动填入识别到的问题。
 */
@Composable
fun VibeThinkerScreen(viewModel: MainViewModel) {
    val listState = rememberLazyListState()
    val thinkingScrollState = rememberScrollState()
    val summaryScrollState = rememberScrollState()

    // 输入框内容与 ViewModel 绑定
    var inputMessage by remember { mutableStateOf("") }
    val currentQuestion by viewModel.currentQuestion

    // 监听 ViewModel 中的问题变化（例如 OCR 识别完成后）
    LaunchedEffect(currentQuestion) {
        if (currentQuestion.isNotEmpty()) {
            inputMessage = currentQuestion
        }
    }

    LaunchedEffect(viewModel.messages.size) {
        if (viewModel.messages.isNotEmpty()) {
            listState.animateScrollToItem(viewModel.messages.size - 1)
        }
    }

    LaunchedEffect(viewModel.reasoningLog.value) {
        if (viewModel.reasoningLog.value.isNotEmpty()) {
            thinkingScrollState.animateScrollTo(thinkingScrollState.maxValue)
        }
    }

    LaunchedEffect(viewModel.summaryAnswer.value) {
        if (viewModel.summaryAnswer.value.isNotEmpty()) {
            summaryScrollState.animateScrollTo(summaryScrollState.maxValue)
        }
    }

    Column(modifier = Modifier.fillMaxSize()) {
        // 上半部分：内容展示区
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(8.dp)
        ) {
            // 1. 消息列表 (User/System 对话)
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .fillMaxWidth()
                    .wrapContentHeight()
            ) {
                items(viewModel.messages) { msg ->
                    val isUser = msg.startsWith("User:")
                    val displayText = if (isUser) {
                        msg.removePrefix("User:").trim()
                    } else {
                        msg.removePrefix("Assistant:").removePrefix("System:").trim()
                    }

                    val color = if (isUser) {
                        MaterialTheme.colorScheme.primaryContainer
                    } else {
                        MaterialTheme.colorScheme.surfaceVariant
                    }

                    Box(
                        modifier = Modifier.fillMaxWidth(),
                        contentAlignment = if (isUser) Alignment.CenterEnd else Alignment.CenterStart
                    ) {
                        Card(
                            colors = CardDefaults.cardColors(containerColor = color),
                            modifier = Modifier
                                .padding(vertical = 4.dp, horizontal = 8.dp)
                                .widthIn(max = 320.dp)
                        ) {
                            Text(
                                text = displayText,
                                modifier = Modifier.padding(8.dp),
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))
            Divider()

            // 2. 思考过程展示 (Reasoning Log)
            Text(
                text = "🧠 VibeThinker 思考过程",
                style = MaterialTheme.typography.labelSmall,
                modifier = Modifier.padding(8.dp),
                color = Color.Gray
            )

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 60.dp, max = 150.dp)
                    .background(Color(0xFFF5F5F5), shape = MaterialTheme.shapes.small)
                    .padding(8.dp)
            ) {
                Column(modifier = Modifier.verticalScroll(thinkingScrollState)) {
                    if (viewModel.reasoningLog.value.isEmpty()) {
                        Text(
                            text = "等待输入...",
                            style = MaterialTheme.typography.bodySmall,
                            color = Color.LightGray
                        )
                    } else {
                        Text(
                            text = viewModel.reasoningLog.value,
                            fontFamily = FontFamily.Monospace,
                            style = MaterialTheme.typography.bodySmall,
                            color = Color.DarkGray
                        )
                    }

                    if (viewModel.isLoading.value) {
                        Text(
                            text = "▌",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            // 3. 总结结果 (Model1 Summary)
            if (viewModel.isSummarizing.value || viewModel.summaryAnswer.value.isNotEmpty()) {
                Text(
                    text = "📊 最终答案 (Model1)",
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.padding(8.dp),
                    color = MaterialTheme.colorScheme.primary
                )

                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(4.dp)
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .verticalScroll(summaryScrollState)
                            .padding(12.dp)
                    ) {
                        if (viewModel.isSummarizing.value && viewModel.summaryAnswer.value.isEmpty()) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                                Spacer(modifier = Modifier.width(8.dp))
                                Text("正在总结...", style = MaterialTheme.typography.bodySmall, color = Color.Gray)
                            }
                        } else {
                            if (viewModel.summaryAnswer.value.isNotEmpty()) {
                                Text(
                                    text = viewModel.summaryAnswer.value,
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                            }
                        }
                    }
                }
            }
        }

        // 下半部分：输入区
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.surface)
        ) {
            Divider()
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = inputMessage,
                    onValueChange = {
                        inputMessage = it
                        viewModel.updateQuestion(it) // 同步回 ViewModel
                    },
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 56.dp, max = 120.dp),
                    label = { Text("输入数学问题...") },
                    maxLines = 3,
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value,
                    placeholder = { Text("例如: 证明根号2是无理数") }
                )

                Button(
                    onClick = {
                        if (inputMessage.isNotBlank()) {
                            viewModel.solveProblem(question = inputMessage)
                            // 注意：不立即清空 inputMessage，方便用户修改重发
                        }
                    },
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value && inputMessage.isNotBlank(),
                    modifier = Modifier.height(56.dp)
                ) {
                    if (viewModel.isLoading.value) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(20.dp),
                            color = MaterialTheme.colorScheme.onPrimary
                        )
                    } else {
                        Text("求解")
                    }
                }
            }
        }
    }
}
