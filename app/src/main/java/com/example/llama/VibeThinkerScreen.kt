package com.example.llama

import android.graphics.Bitmap
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll

import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.PhotoCamera
import androidx.compose.material.icons.filled.Collections
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import kotlinx.coroutines.launch

/**
 * ✅ VibeThinker 屏幕 - 添加了图片选择功能（修复版）
 *
 * 新增功能：
 * 1. 相机按钮 - 直接拍照
 * 2. 相册按钮 - 从相册选择图片
 * 3. GLM-4.1V 识别 - 自动识别图片中的问题
 * 4. 显示识别的图片预览
 */
@Composable
fun VibeThinkerScreen(viewModel: MainViewModel) {
    val context = LocalContext.current
    val listState = rememberLazyListState()
    val thinkingScrollState = rememberScrollState()
    val summaryScrollState = rememberScrollState()
    var inputMessage by remember { mutableStateOf("") }

    // 图片选择状态
    var selectedBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var isRecognizing by remember { mutableStateOf(false) }
    var recognitionError by remember { mutableStateOf("") }

    val scope = rememberCoroutineScope()

    // 相机启动器
    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bitmap ->
        if (bitmap != null) {
            selectedBitmap = bitmap
            isRecognizing = true
            recognitionError = ""

            // 在协程中调用识别
            scope.launch {
                viewModel.recognizeImageWithGLM(
                    bitmap = bitmap,
                    onProgress = { message ->
                        // 更新进度
                        println("Progress: $message")
                    },
                    onSuccess = { problem ->
                        inputMessage = problem
                        isRecognizing = false
                    },
                    onError = { error ->
                        recognitionError = error
                        isRecognizing = false
                    }
                )
            }
        }
    }

    // 相册启动器
    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            val bitmap = ImagePickerUtils.uriToBitmap(context, uri)
            if (bitmap != null) {
                selectedBitmap = bitmap
                isRecognizing = true
                recognitionError = ""

                // 在协程中调用识别
                scope.launch {
                    viewModel.recognizeImageWithGLM(
                        bitmap = bitmap,
                        onProgress = { message ->
                            println("Progress: $message")
                        },
                        onSuccess = { problem ->
                            inputMessage = problem
                            isRecognizing = false
                        },
                        onError = { error ->
                            recognitionError = error
                            isRecognizing = false
                        }
                    )
                }
            }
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
        // 上半部分：内容
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(8.dp)
        ) {
            // 图片预览
            if (selectedBitmap != null) {
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(4.dp)
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(8.dp)
                    ) {
                        Text(
                            text = "📸 已选择图片",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary
                        )

                        // 显示识别状态
                        if (isRecognizing) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(8.dp),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(16.dp),
                                    strokeWidth = 1.5.dp
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(
                                    text = "正在使用 GLM-4.1V 识别图片中的题目...",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = Color.Gray
                                )
                            }
                        }

                        // 显示错误
                        if (recognitionError.isNotEmpty()) {
                            Text(
                                text = "❌ 识别失败: $recognitionError",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.error,
                                modifier = Modifier.padding(8.dp)
                            )
                        }

                        // 清除图片按钮
                        Button(
                            onClick = {
                                selectedBitmap = null
                                recognitionError = ""
                            },
                            modifier = Modifier
                                .align(Alignment.End)
                                .height(32.dp),
                            contentPadding = PaddingValues(8.dp)
                        ) {
                            Text("清除图片", style = MaterialTheme.typography.labelSmall)
                        }
                    }
                }
                Spacer(modifier = Modifier.height(8.dp))
            }

            // 消息列表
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
                        msg.removePrefix("Assistant:")
                            .removePrefix("System:")
                            .trim()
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

            // 思考过程
            Text(
                text = "🧠 思考过程",
                style = MaterialTheme.typography.labelSmall,
                modifier = Modifier.padding(8.dp),
                color = Color.Gray
            )

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 60.dp, max = 120.dp)
                    .background(Color(0xFFF5F5F5), shape = MaterialTheme.shapes.small)
                    .padding(8.dp)
            ) {
                Column(modifier = Modifier.verticalScroll(thinkingScrollState)) {
                    if (viewModel.reasoningLog.value.isEmpty()) {
                        Text(
                            text = "生成中...",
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

            // 总结区域
            if (viewModel.isSummarizing.value || viewModel.summaryAnswer.value.isNotEmpty()) {
                Text(
                    text = "📊 总结结果",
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
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(16.dp),
                                    strokeWidth = 1.5.dp
                                )
                                Spacer(modifier = Modifier.width(8.dp))
                                Text(
                                    text = "正在总结中...",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = Color.Gray
                                )
                            }
                        } else {
                            if (viewModel.summarySteps.isNotEmpty()) {
                                Text(
                                    text = "关键步骤",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.primary
                                )

                                Spacer(modifier = Modifier.height(4.dp))
                                viewModel.summarySteps.forEachIndexed { index, step ->
                                    Text(
                                        text = "${index + 1}. $step",
                                        style = MaterialTheme.typography.bodySmall,
                                        modifier = Modifier.padding(8.dp)
                                    )
                                }

                                Spacer(modifier = Modifier.height(8.dp))
                                Divider()
                                Spacer(modifier = Modifier.height(8.dp))
                            }

                            if (viewModel.summaryAnswer.value.isNotEmpty()) {
                                Text(
                                    text = "最终答案",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.secondary
                                )

                                Text(
                                    text = viewModel.summaryAnswer.value,
                                    style = MaterialTheme.typography.bodyMedium,
                                    modifier = Modifier.padding(8.dp),
                                    color = MaterialTheme.colorScheme.onSurface
                                )

                                Spacer(modifier = Modifier.height(8.dp))
                            }

                            if (viewModel.summaryExplanation.value.isNotEmpty()) {
                                Text(
                                    text = "解决方案",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.tertiary
                                )

                                Text(
                                    text = viewModel.summaryExplanation.value,
                                    style = MaterialTheme.typography.bodySmall,
                                    modifier = Modifier.padding(8.dp),
                                    color = Color.DarkGray
                                )

                                Spacer(modifier = Modifier.height(8.dp))
                            }

                            // 统计
                            val stats = viewModel.tokenStats.value
                            if ((stats["reasoning_tokens"] ?: 0) > 0) {
                                Row(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .background(
                                            MaterialTheme.colorScheme.surfaceContainerLow,
                                            shape = MaterialTheme.shapes.small
                                        )
                                        .padding(8.dp),
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = "🧠 推理: ${stats["reasoning_tokens"] ?: 0} tokens",
                                        style = MaterialTheme.typography.labelSmall
                                    )

                                    Text(
                                        text = "✅ 已完成",
                                        style = MaterialTheme.typography.labelSmall
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // 下半部分：输入和按钮
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.surface)
        ) {
            Divider()

            // 图片选择按钮行
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(8.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                // 相机按钮
                IconButton(
                    onClick = { cameraLauncher.launch(null) },
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value && !isRecognizing,
                    modifier = Modifier
                        .size(40.dp)
                        .background(
                            MaterialTheme.colorScheme.surfaceVariant,
                            shape = MaterialTheme.shapes.small
                        )
                ) {
                    Icon(
                        imageVector = Icons.Default.PhotoCamera,
                        contentDescription = "拍照",
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(20.dp)
                    )
                }

                // 相册按钮
                IconButton(
                    onClick = { galleryLauncher.launch("image/*") },
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value && !isRecognizing,
                    modifier = Modifier
                        .size(40.dp)
                        .background(
                            MaterialTheme.colorScheme.surfaceVariant,
                            shape = MaterialTheme.shapes.small
                        )
                ) {
                    Icon(
                        imageVector = Icons.Default.Collections,
                        contentDescription = "相册",
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(20.dp)
                    )
                }

                // 提示文本
                Text(
                    text = "📸 点击拍照或选择相册",
                    style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier
                        .align(Alignment.CenterVertically)
                        .padding(8.dp),
                    color = Color.Gray
                )
            }

            Divider()

            // 输入框和求解按钮
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = inputMessage,
                    onValueChange = { inputMessage = it },
                    modifier = Modifier
                        .weight(1f)
                        .heightIn(min = 48.dp, max = 120.dp),
                    label = { Text("请输入问题...") },
                    maxLines = 3,
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value && !isRecognizing,
                    placeholder = { Text("例如: 2 + 2 等于几?") }
                )

                Button(
                    onClick = {
                        if (inputMessage.isNotBlank()) {
                            viewModel.solveProblem(question = inputMessage)
                            inputMessage = ""
                        }
                    },
                    enabled = !viewModel.isLoading.value && !viewModel.isSummarizing.value && !isRecognizing && inputMessage.isNotBlank(),
                    modifier = Modifier.height(56.dp)
                ) {
                    if (viewModel.isLoading.value || viewModel.isSummarizing.value) {
                        CircularProgressIndicator(
                            modifier = Modifier.size(20.dp),
                            strokeWidth = 2.dp,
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
