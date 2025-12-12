package com.example.llama

import android.app.Application
import android.graphics.Bitmap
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

    // Database
    private val db by lazy {
        Room.databaseBuilder(
            appContext,
            AppDatabase::class.java,
            "vibethinker-db"
        )
            .fallbackToDestructiveMigration()
            .build()
    }

    // UI States
    val messages = mutableStateListOf<String>()
    val reasoningLog = mutableStateOf("")
    val answerLog = mutableStateOf("")
    val isLoading = mutableStateOf(false)
    val currentQuestion = mutableStateOf("")
    val historyRecords = mutableStateListOf<HistoryRecord>()

    // Model1 Summary States
    val isSummarizing = mutableStateOf(false)
    val summarySteps = mutableStateListOf<String>()
    val summaryAnswer = mutableStateOf("")
    val summaryExplanation = mutableStateOf("")

    // 图片识别状态
    val isRecognizingImage = mutableStateOf(false)
    val recognizedProblem = mutableStateOf("")

    // Stats
    val tokenStats = mutableStateOf(mapOf(
        "reasoning_tokens" to 0,
        "answer_tokens" to 0,
        "reasoning_chars" to 0,
        "answer_chars" to 0
    ))

    // LLM Instances
    private var vibeThinkerInstance: LLamaAndroid? = null
    private var model1Instance: LLamaAndroid? = null
    private var model1Summarizer: Model1Summarizer? = null
    private var glmRecognizer: GLMImageRecognizer? = null

    init {
        loadHistory()
    }

    private fun findModelPath(fileName: String): String? {
        val file = File(appContext.getExternalFilesDir(null), fileName)
        return if (file.exists()) file.absolutePath else null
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

    // ✅ 新增：修复 Unresolved reference 'deleteRecordById' 错误
    fun deleteRecordById(id: Int) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                db.historyDao().deleteById(id)
                loadHistory() // 删除后刷新列表
            } catch (e: Exception) {
                Log.e(TAG, "Error deleting record", e)
            }
        }
    }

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
                // 1. 清理环境
                vibeThinkerInstance?.unload()
                model1Instance?.unload()
                System.gc()

                // 2. 加载 VibeThinker (主模型)
                withContext(Dispatchers.Main) { messages.add("System: Loading VibeThinker...") }

                val vibePath = findModelPath("model.gguf") ?: throw Exception("model.gguf not found")
                val vibeThinker = LLamaAndroid.instance

                // ✅ VibeThinker 上下文设为 8192 (建议值)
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
                Log.i(TAG, "Unloading VibeThinker...")
                vibeThinker.unload()
                vibeThinkerInstance = null

                // 等待内存回收
                System.gc()
                System.runFinalization()
                delay(1000)

                // 5. 加载 Model1 (总结模型)
                val model1Path = findModelPath("model1.gguf")
                if (model1Path != null) {
                    withContext(Dispatchers.Main) {
                        isSummarizing.value = true
                        messages.add("System: Loading Model1...")
                    }

                    try {
                        val model1 = LLamaAndroid.instance
                        // ✅ Model1 上下文设为 2048 (小模型，省内存)
                        if (!model1.load(model1Path, nCtx = 2048)) {
                            throw Exception("Failed to load Model1")
                        }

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
                // 最终清理
                vibeThinkerInstance?.unload()
                model1Instance?.unload()
                isLoading.value = false
            }
        }
    }

    fun clearHistory() {
        viewModelScope.launch(Dispatchers.IO) {
            db.historyDao().deleteAll()
            loadHistory()
        }
    }

    fun updateQuestion(q: String) { currentQuestion.value = q }

    fun recognizeImageWithGLM(
        bitmap: Bitmap,
        onProgress: (String) -> Unit = {},
        onSuccess: (String) -> Unit = {},
        onError: (String) -> Unit = {}
    ) {
        // Placeholder
    }
}
