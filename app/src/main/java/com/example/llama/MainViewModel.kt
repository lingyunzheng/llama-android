package com.example.llama

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.room.Room
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainViewModel(application: Application) : AndroidViewModel(application) {
    private val TAG = "MainViewModel"
    private val appContext = application

    // ==========================================
    // 1. 数据库 (保留原有)
    // ==========================================
    private val db by lazy {
        Room.databaseBuilder(appContext, AppDatabase::class.java, "vibethinker-db")
            .fallbackToDestructiveMigration()
            .build()
    }

    // ==========================================
    // 2. 原有解题状态 (保留原有 VibeThinker/Model1)
    // ==========================================
    val messages = mutableStateListOf<String>()
    val reasoningLog = mutableStateOf("")
    val answerLog = mutableStateOf("")
    val isLoading = mutableStateOf(false)
    val currentQuestion = mutableStateOf("")
    val historyRecords = mutableStateListOf<HistoryRecord>()

    val isSummarizing = mutableStateOf(false)
    val summarySteps = mutableStateListOf<String>()
    val summaryAnswer = mutableStateOf("")
    val summaryExplanation = mutableStateOf("")

    private var vibeThinkerInstance: LLamaAndroid? = null
    private var model1Instance: LLamaAndroid? = null
    private var model1Summarizer: Model1Summarizer? = null

    // ==========================================
    // 3. 新增 OCR 状态 (修复版本)
    // ==========================================
    private val mobileOCR by lazy { MobileOCR(appContext) }
    val isRecognizing = mutableStateOf(false)
    val ocrResult = mutableStateOf("")
    val ocrProgress = mutableStateOf("")

    // ✅ 关键修复：缓存最后一个加载的 Bitmap
    private var cachedBitmap: Bitmap? = null

    // ==========================================
    // 初始化与历史记录 (保留原有)
    // ==========================================
    init {
        loadHistory()
    }

    private fun findModelPath(fileName: String): String? {
        val file = File(appContext.getExternalFilesDir(null), fileName)
        return if (file.exists()) file.absolutePath else null
    }

    private fun copyAssetToCache(fileName: String): String {
        val file = File(appContext.cacheDir, fileName)
        if (!file.exists()) {
            try {
                appContext.assets.open(fileName).use { ins ->
                    file.outputStream().use { outs -> ins.copyTo(outs) }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Asset copy failed for $fileName", e)
                return ""
            }
        }
        return file.absolutePath
    }

    fun loadHistory() {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val list = db.historyDao().getAll()
                withContext(Dispatchers.Main) {
                    historyRecords.clear()
                    historyRecords.addAll(list)
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error loading history", e)
            }
        }
    }

    fun deleteRecordById(id: Int) {
        viewModelScope.launch(Dispatchers.IO) {
            db.historyDao().deleteById(id)
            loadHistory()
        }
    }

    fun clearHistory() {
        viewModelScope.launch(Dispatchers.IO) {
            db.historyDao().deleteAll()
            loadHistory()
        }
    }

    fun updateQuestion(q: String) {
        currentQuestion.value = q
    }

    // ==========================================
    // 4. 原有解题逻辑 (完全保留)
    // ==========================================
    fun solveProblem(question: String) {
        if (isLoading.value || question.isEmpty()) return
        isLoading.value = true
        messages.clear()
        messages.add("User: $question")
        reasoningLog.value = ""
        answerLog.value = ""

        viewModelScope.launch(Dispatchers.IO) {
            var finalAnswer = ""
            var finalExplanation = ""
            var finalSteps: List<String> = emptyList()
            var summaryTimeMs = 0L

            try {
                vibeThinkerInstance?.unload()
                model1Instance?.unload()
                LLamaAndroid.instance.unload()
                System.gc()

                withContext(Dispatchers.Main) { messages.add("System: Loading VibeThinker...") }

                val vibePath = findModelPath("model.gguf") ?: throw Exception("model.gguf not found")
                val vibeThinker = LLamaAndroid.instance
                if (!vibeThinker.load(vibePath, nCtx = 8192)) {
                    throw Exception("Failed to load VibeThinker")
                }

                vibeThinkerInstance = vibeThinker

                val solver = VibeThinkerSolver(vibeThinker)
                val result = solver.solveMathProblem(question) { _, content ->
                    reasoningLog.value += content
                }

                if (!result.isSuccess) throw Exception("VibeThinker inference failed")
                finalAnswer = result.finalAnswer

                vibeThinker.unload()
                vibeThinkerInstance = null
                System.gc()
                delay(1000)

                val model1Path = findModelPath("model1.gguf")
                if (model1Path != null) {
                    withContext(Dispatchers.Main) {
                        isSummarizing.value = true
                        messages.add("System: Loading Model1...")
                    }

                    try {
                        val model1 = LLamaAndroid.instance
                        if (!model1.load(model1Path, nCtx = 8192)) throw Exception("Failed to load Model1")
                        model1Instance = model1

                        model1Summarizer = Model1Summarizer(model1)
                        val summaryResult = model1Summarizer!!.summarizeVibeThinkerOutput(question, result.reasoning)
                        withContext(Dispatchers.Main) {
                            summarySteps.addAll(summaryResult.steps)
                            summaryAnswer.value = summaryResult.finalAnswer
                            summaryExplanation.value = summaryResult.briefExplanation
                            answerLog.value = summaryResult.finalAnswer
                        }

                        finalAnswer = summaryResult.finalAnswer
                        finalExplanation = summaryResult.briefExplanation
                        finalSteps = summaryResult.steps
                        summaryTimeMs = summaryResult.timeMsForSummary

                    } catch (e: Exception) {
                        Log.e(TAG, "Model1 failed", e)
                        withContext(Dispatchers.Main) {
                            messages.add("System: Model1 failed. Using raw result.")
                            answerLog.value = result.finalAnswer
                        }
                    } finally {
                        isSummarizing.value = false
                        model1Instance?.unload()
                        model1Instance = null
                    }

                } else {
                    withContext(Dispatchers.Main) { answerLog.value = result.finalAnswer }
                }

                val record = HistoryRecord(
                    timestamp = System.currentTimeMillis(),
                    question = question.take(500),
                    reasoningTrace = result.reasoning,
                    briefExplanation = finalExplanation,
                    finalAnswer = finalAnswer,
                    keySteps = finalSteps.take(5).joinToString("|"),
                    timeMs = result.timeMs,
                    summaryTimeMs = summaryTimeMs
                )

                db.historyDao().insert(record)
                loadHistory()

            } catch (e: Exception) {
                Log.e(TAG, "Process Failed", e)
                withContext(Dispatchers.Main) { messages.add("Error: ${e.message}") }
            } finally {
                vibeThinkerInstance?.unload()
                model1Instance?.unload()
                LLamaAndroid.instance.unload()
                isLoading.value = false
            }
        }
    }

    // ==========================================
    // 5. ✅ 修复版 OCR 功能逻辑
    // ==========================================

    /**
     * ✅ 两步式 OCR：
     * 第一步（主界面）：加载图片 URI → 获取 Bitmap → 缓存 → 显示预览
     * 第二步（后台）：使用缓存的 Bitmap → 进行识别
     */
    fun loadImageForOCR(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                Log.d(TAG, "📸 Loading image from URI for OCR preview...")

                // ✅ 直接在这里加载 Bitmap，确保只加载一次
                val bitmap = ImagePickerUtils.uriToBitmap(appContext, uri)

                if (bitmap == null) {
                    Log.e(TAG, "❌ Failed to load bitmap from URI")
                    withContext(Dispatchers.Main) {
                        ocrProgress.value = "❌ 图片加载失败"
                    }
                    return@launch
                }

                // ✅ 验证加载的图片
                Log.d(TAG, "✅ Image loaded: ${bitmap.width}x${bitmap.height}")
                val firstPixel = bitmap.getPixel(0, 0)
                Log.d(TAG, "   First pixel: 0x${String.format("%08X", firstPixel)}")

                // 计算白色像素
                var whiteCount = 0
                for (x in 0 until bitmap.width step 20) {
                    for (y in 0 until bitmap.height step 20) {
                        if (bitmap.getPixel(x, y) == 0xFFFFFFFF.toInt()) {
                            whiteCount++
                        }
                    }
                }
                val sampleSize = (bitmap.width / 20) * (bitmap.height / 20)
                val whitePercentage = if (sampleSize > 0) (whiteCount * 100) / sampleSize else 0
                Log.d(TAG, "   White pixel sample: $whitePercentage%")

                // ⚠️ 如果超过 90% 白色，警告用户
                if (whitePercentage > 90) {
                    Log.w(TAG, "⚠️ WARNING: Image is mostly white! This may not be a valid document image.")
                    withContext(Dispatchers.Main) {
                        ocrProgress.value = "⚠️ 警告：图片大多是白色。请确保选择了正确的图片。"
                    }
                    // 继续处理，但向用户提示
                }

                // ✅ 缓存 Bitmap
                cachedBitmap = bitmap

                withContext(Dispatchers.Main) {
                    ocrProgress.value = "✅ 图片已加载，点击识别开始处理"
                }

            } catch (e: Exception) {
                Log.e(TAG, "❌ Error loading image", e)
                withContext(Dispatchers.Main) {
                    ocrProgress.value = "❌ 图片加载出错: ${e.message}"
                }
            }
        }
    }

    /**
     * ✅ 开始 OCR 识别（使用已缓存的 Bitmap）
     */
    fun performOCR() {
        // 检查是否有缓存的 Bitmap
        val bitmap = cachedBitmap
        if (bitmap == null) {
            Log.e(TAG, "❌ No image loaded. Call loadImageForOCR() first!")
            ocrProgress.value = "❌ 请先加载图片"
            return
        }

        if (isRecognizing.value) return

        isRecognizing.value = true
        ocrProgress.value = "初始化引擎..."
        ocrResult.value = ""

        viewModelScope.launch(Dispatchers.IO) {
            try {
                Log.d(TAG, "🔍 Starting OCR with cached bitmap...")

                // 1. 卸载之前的解题模型，释放内存
                vibeThinkerInstance?.unload()
                vibeThinkerInstance = null
                model1Instance?.unload()
                model1Instance = null
                LLamaAndroid.instance.unload()
                System.gc()

                // 2. 加载 GOT-OCR GGUF Decoder
                val gotPath = findModelPath("got_decoder_q4_k_m.gguf")
                    ?: copyAssetToCache("got_decoder_q4_k_m.gguf")

                if (gotPath.isEmpty()) throw Exception("找不到 OCR 模型文件")

                val llama = LLamaAndroid.instance
                withContext(Dispatchers.Main) { ocrProgress.value = "加载 OCR 模型..." }

                if (!llama.load(gotPath, nCtx = 2048)) {
                    throw Exception("Failed to load GOT-OCR GGUF")
                }

                // 3. 开始识别
                withContext(Dispatchers.Main) { ocrProgress.value = "正在识别..." }

                val finalResult = mobileOCR.runOCR(bitmap) { word ->
                    viewModelScope.launch(Dispatchers.Main) {
                        ocrResult.value += word
                    }
                }

                withContext(Dispatchers.Main) {
                    ocrProgress.value = "✅ 识别完成"
                    currentQuestion.value = finalResult
                    Log.d(TAG, "🎉 OCR Result: $finalResult")
                }

            } catch (e: Exception) {
                Log.e(TAG, "❌ OCR Error", e)
                withContext(Dispatchers.Main) {
                    ocrProgress.value = "❌ 错误: ${e.message}"
                }
            } finally {
                withContext(Dispatchers.Main) {
                    isRecognizing.value = false
                }
            }
        }
    }

    /**
     * 清除缓存的图片
     */
    fun clearCachedImage() {
        cachedBitmap?.recycle()
        cachedBitmap = null
        ocrResult.value = ""
        ocrProgress.value = ""
    }
}
