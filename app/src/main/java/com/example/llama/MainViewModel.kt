package com.example.llama

import android.app.Application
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
    // UI States
    val messages = mutableStateListOf<String>()
    val reasoningLog = mutableStateOf("")
    val answerLog = mutableStateOf("")
    val isLoading = mutableStateOf(false) // 解题加载状态
    val currentQuestion = mutableStateOf("")
    val historyRecords = mutableStateListOf<HistoryRecord>()

    // Model1 Summary States
    val isSummarizing = mutableStateOf(false)
    val summarySteps = mutableStateListOf<String>()
    val summaryAnswer = mutableStateOf("")
    val summaryExplanation = mutableStateOf("")

    // LLM Instances
    private var vibeThinkerInstance: LLamaAndroid? = null
    private var model1Instance: LLamaAndroid? = null
    private var model1Summarizer: Model1Summarizer? = null

    // ==========================================
    // 3. 新增 OCR 状态 (Hybrid 架构新增)
    // ==========================================
    // OCR 引擎 (懒加载，Vision Encoder ONNX)
    private val mobileOCR by lazy { MobileOCR(appContext) }

    val isRecognizing = mutableStateOf(false) // OCR 识别中
    val ocrResult = mutableStateOf("")        // OCR 结果
    val ocrProgress = mutableStateOf("")      // OCR 进度提示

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

    // 辅助：从 Asset 拷贝到 Cache (如果 findModelPath 找不到)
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

    fun updateQuestion(q: String) { currentQuestion.value = q }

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
                // 1. 清理环境 (确保 OCR 模型也被释放)
                vibeThinkerInstance?.unload()
                model1Instance?.unload()
                LLamaAndroid.instance.unload() // 确保全局实例也清理
                System.gc()

                // 2. 加载 VibeThinker
                withContext(Dispatchers.Main) { messages.add("System: Loading VibeThinker...") }
                val vibePath = findModelPath("model.gguf") ?: throw Exception("model.gguf not found")
                val vibeThinker = LLamaAndroid.instance
                if (!vibeThinker.load(vibePath, nCtx = 8192)) {
                    throw Exception("Failed to load VibeThinker")
                }
                vibeThinkerInstance = vibeThinker

                // 3. 推理
                val solver = VibeThinkerSolver(vibeThinker)
                val result = solver.solveMathProblem(question) { _, content ->
                    reasoningLog.value += content
                }
                if (!result.isSuccess) throw Exception("VibeThinker inference failed")
                finalAnswer = result.finalAnswer

                // 4. 卸载 VibeThinker
                vibeThinker.unload()
                vibeThinkerInstance = null
                System.gc()
                delay(1000)

                // 5. 加载 Model1 总结 (如果有)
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

                // 6. 保存历史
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
    // 5. 新增 OCR 功能逻辑 (Hybrid 架构实现)
    // ==========================================
    fun performOCR(uri: Uri) {
        if (isRecognizing.value) return

        isRecognizing.value = true
        ocrProgress.value = "初始化引擎..."
        ocrResult.value = ""

        viewModelScope.launch(Dispatchers.IO) {
            try {
                // 1. ⚠️ 关键：卸载之前的解题模型，释放内存 (防止 OOM)
                vibeThinkerInstance?.unload()
                vibeThinkerInstance = null
                model1Instance?.unload()
                LLamaAndroid.instance.unload()
                System.gc()

                // 2. 加载 GOT-OCR GGUF Decoder
                // 优先从外部文件找，没有则从 Asset 拷贝
                val gotPath = findModelPath("got_decoder_q4_k_m.gguf")
                    ?: copyAssetToCache("got_decoder_q4_k_m.gguf")

                if (gotPath.isEmpty()) throw Exception("找不到 OCR 模型文件")

                val llama = LLamaAndroid.instance
                withContext(Dispatchers.Main) { ocrProgress.value = "加载 OCR 模型..." }

                // 上下文长度 2048 足够 OCR 使用
                if (!llama.load(gotPath, nCtx = 2048)) {
                    throw Exception("Failed to load GOT-OCR GGUF")
                }

                // 3. 开始识别
                val bitmap = ImagePickerUtils.uriToBitmap(appContext, uri)
                if (bitmap == null) throw Exception("图片加载失败")

                withContext(Dispatchers.Main) { ocrProgress.value = "正在识别..." }

                // 🔥 Hybrid OCR: ONNX Encoder -> JNI Injection -> GGUF Decoder
                val finalResult = mobileOCR.runOCR(bitmap) { word ->
                    // 流式更新 UI
                    viewModelScope.launch(Dispatchers.Main) {
                        ocrResult.value += word
                    }
                }

                withContext(Dispatchers.Main) {
                    ocrProgress.value = "识别完成"
                    // 将识别结果自动填入解题输入框，方便用户直接点击解题
                    currentQuestion.value = finalResult
                }

            } catch (e: Exception) {
                Log.e(TAG, "OCR Error", e)
                withContext(Dispatchers.Main) { ocrProgress.value = "错误: ${e.message}" }
            } finally {
                // 4. (可选) 识别完后卸载 OCR 模型
                // LLamaAndroid.instance.unload()
                withContext(Dispatchers.Main) { isRecognizing.value = false }
            }
        }
    }
}
