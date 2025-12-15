package com.example.llama

import android.graphics.Bitmap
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
    var currentTab by remember { mutableStateOf("solver") }
    var selectedRecord: HistoryRecord? by remember { mutableStateOf(null) }

    val ocrResult by viewModel.ocrResult

    LaunchedEffect(ocrResult) {
        if (ocrResult.isNotEmpty()) {
            currentTab = "solver"
        }
    }

    Scaffold(
        bottomBar = {
            if (selectedRecord == null) {
                NavigationBar {
                    NavigationBarItem(
                        selected = currentTab == "solver",
                        onClick = { currentTab = "solver" },
                        icon = { Text("🧠") },
                        label = { Text("解题") }
                    )

                    NavigationBarItem(
                        selected = currentTab == "scanner",
                        onClick = { currentTab = "scanner" },
                        icon = { Text("📷") },
                        label = { Text("识图") }
                    )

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
                HistoryDetailScreen(
                    record = selectedRecord!!,
                    onBackPress = { selectedRecord = null }
                )
            } else {
                when (currentTab) {
                    "solver" -> VibeThinkerScreen(viewModel)
                    "scanner" -> OCRScreen(viewModel)
                    "history" -> HistoryScreen(
                        viewModel = viewModel,
                        onRecordClick = { record -> selectedRecord = record }
                    )
                }
            }
        }
    }
}

@Composable
fun OCRScreen(viewModel: MainViewModel) {
    val context = LocalContext.current
    val isRecognizing by viewModel.isRecognizing
    val progressInfo by viewModel.ocrProgress

    // ✅ 关键修复：明确类型声明
    var displayBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var tempImageUri by remember { mutableStateOf<Uri?>(null) }
    var imageLoaded by remember { mutableStateOf(false) }

    // 相册选择器
    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let {
            Log.d("OCRScreen", "📸 Gallery selected: $it")
            displayBitmap = ImagePickerUtils.uriToBitmap(context, it)
            imageLoaded = true
            viewModel.loadImageForOCR(it)
        }
    }

    // 相机启动器
    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture()
    ) { success ->
        if (success && tempImageUri != null) {
            Log.d("OCRScreen", "📷 Camera captured: $tempImageUri")
            displayBitmap = ImagePickerUtils.uriToBitmap(context, tempImageUri!!)
            imageLoaded = true
            viewModel.loadImageForOCR(tempImageUri!!)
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

        // 进度条
        if (isRecognizing || progressInfo.isNotEmpty()) {
            Spacer(modifier = Modifier.height(10.dp))
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
            Text(
                text = progressInfo.ifEmpty { "处理中..." },
                modifier = Modifier.padding(top = 8.dp),
                style = MaterialTheme.typography.bodySmall
            )
        }

        Spacer(modifier = Modifier.height(20.dp))

        // ✅ 按钮区域：分为"加载"和"识别"两个阶段
        if (!imageLoaded) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly
            ) {
                Button(
                    onClick = { galleryLauncher.launch("image/*") },
                    enabled = !isRecognizing
                ) {
                    Text("打开相册")
                }

                Button(
                    onClick = {
                        val file = File(context.cacheDir, "temp_photo.jpg")
                        val uri = FileProvider.getUriForFile(
                            context,
                            "${context.packageName}.fileprovider",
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
        } else {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceEvenly
            ) {
                Button(
                    onClick = { viewModel.performOCR() },
                    enabled = !isRecognizing,
                    modifier = Modifier.weight(1f)
                ) {
                    Text("🔍 开始识别")
                }

                Spacer(modifier = Modifier.width(10.dp))

                Button(
                    onClick = {
                        displayBitmap = null
                        imageLoaded = false
                        viewModel.clearCachedImage()
                    },
                    enabled = !isRecognizing,
                    modifier = Modifier.weight(1f),
                    colors = ButtonDefaults.outlinedButtonColors()
                ) {
                    Text("重新选择")
                }
            }
        }

        Spacer(modifier = Modifier.height(20.dp))

        // 识别成功后显示结果预览
        val ocrResult by viewModel.ocrResult
        if (ocrResult.isNotEmpty()) {
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(8.dp)
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text(
                        "识别结果：",
                        style = MaterialTheme.typography.labelMedium,
                        color = Color.Gray
                    )
                    Text(
                        text = ocrResult,
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.padding(top = 8.dp)
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Text(
                text = "✅ 识别成功！结果已自动填入解题框。",
                style = MaterialTheme.typography.bodySmall,
                color = Color.Green,
                textAlign = TextAlign.Center
            )
        }

        Spacer(modifier = Modifier.height(20.dp))

        Text(
            text = "提示：拍照或选图后，系统会验证图片。如果显示警告，请检查是否选择了正确的文档图片。",
            style = MaterialTheme.typography.bodySmall,
            color = Color.Gray,
            textAlign = TextAlign.Center
        )
    }
}
