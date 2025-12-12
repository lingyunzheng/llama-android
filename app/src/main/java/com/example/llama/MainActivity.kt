package com.example.llama

import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.lifecycleScope
import com.example.llama.ui.theme.LlamaAndroidTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File

/**
 * ✅ MainActivity - 仅文件检查，不预加载模型
 *
 * 修复：
 * - 完全移除 loadModel 调用
 * - 保留原有 UI 结构（Scaffold + 导航栏）
 * - 懒加载：模型在 ViewModel 中按需加载
 */

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()
    private val TAG = "MainActivity"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // ✅ 仅检查文件，不加载模型
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                Log.d(TAG, "📁 检查模型文件...")
                checkModelFile("model.gguf", "VibeThinker")
                checkModelFile("model1.gguf", "Model1")
                Log.d(TAG, "⏳ 模型将在用户点击求解时动态加载")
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
            Log.d(TAG, "📦 大小: ${file.length() / 1024.0 / 1024.0} MB")
        } else {
            Log.w(TAG, "❌ $label 文件不存在: ${file.absolutePath}")
        }
    }
}

/**
 * ✅ App 组合函数 - 管理 UI 状态和导航
 */
@Composable
fun App(viewModel: MainViewModel) {
    var currentTab by remember { mutableStateOf("solver") }
    var selectedRecord: HistoryRecord? by remember { mutableStateOf(null) }

    Scaffold(
        bottomBar = {
            // 仅在未选择记录时显示导航栏
            if (selectedRecord == null) {
                NavigationBar {
                    NavigationBarItem(
                        selected = currentTab == "solver",
                        onClick = { currentTab = "solver" },
                        icon = { Text("🧠") },
                        label = { Text("Solve") }
                    )
                    NavigationBarItem(
                        selected = currentTab == "history",
                        onClick = { currentTab = "history" },
                        icon = { Text("📋") },
                        label = { Text("History") }
                    )
                }
            }
        }
    ) { padding ->
        Box(modifier = Modifier.padding(padding)) {
            // 如果选中了记录，显示详情页面
            if (selectedRecord != null) {
                HistoryDetailScreen(
                    record = selectedRecord!!,
                    onBackPress = { selectedRecord = null }
                )
            } else {
                // 根据选项卡显示不同的屏幕
                when (currentTab) {
                    "solver" -> VibeThinkerScreen(viewModel)
                    "history" -> HistoryScreen(
                        viewModel = viewModel,
                        onRecordClick = { record ->
                            selectedRecord = record
                        }
                    )
                    else -> {}
                }
            }
        }
    }
}
