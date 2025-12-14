package com.example.llama

import android.net.Uri
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import com.example.llama.ui.theme.LlamaAndroidTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()
    private val TAG = "MainActivity"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // ✅ 保留你的文件检查代码 (GGUF模型)
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                Log.d(TAG, "📁 检查解题模型文件...")
                checkModelFile("model.gguf", "VibeThinker")
                checkModelFile("model1.gguf", "Model1")
            } catch (e: Exception) {
                Log.e(TAG, "❌ 文件检查错误: ${e.message}", e)
            }
        }

        setContent {
            LlamaAndroidTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    App(viewModel = viewModel)
                }
            }
        }
    }

    private fun checkModelFile(fileName: String, label: String) {
        val dir = getExternalFilesDir(null) ?: return
        val file = File(dir, fileName)
        if (file.exists()) {
            Log.d(TAG, "✅ 找到 $label: ${file.absolutePath}")
        } else {
            Log.w(TAG, "❌ $label 文件不存在")
        }
    }
}

@Composable
fun App(viewModel: MainViewModel) {
    // 默认显示解题界面
    var currentTab by remember { mutableStateOf("solver") }
    var selectedRecord: HistoryRecord? by remember { mutableStateOf(null) }

    // 如果 OCR 识别成功，自动切回 Solver 界面并把文字填入输入框
    val ocrResult by viewModel.ocrResult
    LaunchedEffect(ocrResult) {
        if (ocrResult.isNotEmpty()) {
            // OCR 有结果后，自动切回解题界面
            currentTab = "solver"
        }
    }

    Scaffold(
        bottomBar = {
            if (selectedRecord == null) {
                NavigationBar {
                    // 1. 解题 Tab
                    NavigationBarItem(
                        selected = currentTab == "solver",
                        onClick = { currentTab = "solver" },
                        icon = { Text("🧠") },
                        label = { Text("解题") }
                    )
                    // 2. 识图 Tab (新增)
                    NavigationBarItem(
                        selected = currentTab == "scanner",
                        onClick = { currentTab = "scanner" },
                        icon = { Text("📷") },
                        label = { Text("识图") }
                    )
                    // 3. 历史 Tab
                    NavigationBarItem(
                        selected = currentTab == "history",
                        onClick = { currentTab = "history" },
                        icon = { Text("📋") },
                        label = { Text("历史") }
                    )
                }
            }
        }
    ) { padding ->
        Box(modifier = Modifier.padding(padding)) {
            if (selectedRecord != null) {
                // 历史详情页 (假设你原来的代码有这个)
                HistoryDetailScreen(
                    record = selectedRecord!!,
                    onBackPress = { selectedRecord = null }
                )
            } else {
                when (currentTab) {
                    "solver" -> VibeThinkerScreen(viewModel) // 你原来的解题界面
                    "scanner" -> OCRScreen(viewModel)        // 新增的 OCR 界面
                    "history" -> HistoryScreen(              // 你原来的历史界面
                        viewModel = viewModel,
                        onRecordClick = { record -> selectedRecord = record }
                    )
                }
            }
        }
    }
}

// ==========================================
// 新增：OCR 扫描界面 (相机 + 相册)
// ==========================================
@Composable
fun OCRScreen(viewModel: MainViewModel) {
    val context = LocalContext.current
    val isRecognizing by viewModel.isRecognizing
    val progressInfo by viewModel.ocrProgress

    // 用于保存相机拍照的临时 URI
    var tempImageUri by remember { mutableStateOf<Uri?>(null) }
    // 显示在界面上的预览图
    var displayBitmap by remember { mutableStateOf<android.graphics.Bitmap?>(null) }

    // 相册选择器
    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            displayBitmap = ImagePickerUtils.uriToBitmap(context, it)
            viewModel.performOCR(it)
        }
    }

    // 相机启动器
    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture()
    ) { success ->
        if (success && tempImageUri != null) {
            displayBitmap = ImagePickerUtils.uriToBitmap(context, tempImageUri!!)
            viewModel.performOCR(tempImageUri!!)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("拍照或选图以识别题目", style = MaterialTheme.typography.titleLarge)
        Spacer(modifier = Modifier.height(20.dp))

        // 图片预览区域
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(300.dp)
                .background(Color.LightGray.copy(alpha = 0.3f)),
            contentAlignment = Alignment.Center
        ) {
            if (displayBitmap != null) {
                Image(
                    bitmap = displayBitmap!!.asImageBitmap(),
                    contentDescription = "Preview",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit
                )
            } else {
                Text("暂无图片", color = Color.Gray)
            }
        }

        if (isRecognizing) {
            Spacer(modifier = Modifier.height(10.dp))
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Text(progressInfo, modifier = Modifier.padding(top = 8.dp))
        }

        Spacer(modifier = Modifier.height(20.dp))

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
            // 按钮：打开相册
            Button(
                onClick = { galleryLauncher.launch("image/*") },
                enabled = !isRecognizing
            ) {
                Text("打开相册")
            }

            // 按钮：打开相机
            Button(
                onClick = {
                    // 创建临时文件用于存放拍照结果
                    val file = File(context.cacheDir, "temp_photo.jpg")
                    val uri = FileProvider.getUriForFile(
                        context,
                        "${context.packageName}.fileprovider", // ⚠️ 注意：需要在 AndroidManifest 配置 FileProvider
                        file
                    )
                    tempImageUri = uri
                    cameraLauncher.launch(uri)
                },
                enabled = !isRecognizing
            ) {
                Text("拍照")
            }
        }

        Spacer(modifier = Modifier.height(20.dp))
        Text(
            text = "识别成功后，题目会自动填入解题界面。",
            style = MaterialTheme.typography.bodyMedium,
            color = Color.Gray,
            textAlign = TextAlign.Center
        )
    }
}
