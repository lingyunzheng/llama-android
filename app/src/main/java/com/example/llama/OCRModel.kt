package com.example.llama

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Collections
import kotlin.math.exp

class MobileOCR(private val context: Context) {

    private val TAG = "MobileOCR"

    // ONNX Runtime 环境
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var visionSession: OrtSession? = null
    private var embedSession: OrtSession? = null
    private var llmSession: OrtSession? = null

    // 词表
    private val vocab = ArrayList<String>()

    // 常量配置
    companion object {
        const val IMAGE_SIZE = 1024
        const val HIDDEN_SIZE = 1024 // 根据 config.json
        const val VOCAB_SIZE = 151860 // Qwen 词表大小

        // CLIP 标准归一化参数
        val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

        // 特殊 Token ID
        const val EOS_TOKEN_ID_1 = 151643
        const val EOS_TOKEN_ID_2 = 151645
    }

    init {
        try {
            Log.d(TAG, "正在初始化 ONNX Sessions...")
            val options = OrtSession.SessionOptions()

            // 1. 加载模型 (读取 Assets 中的字节流)
            visionSession = env.createSession(readAssetBytes("vision_encoder_int8.onnx"), options)
            embedSession = env.createSession(readAssetBytes("token_embed_int8.onnx"), options)
            llmSession = env.createSession(readAssetBytes("llm_decoder_int8.onnx"), options)

            // 2. 加载词表
            loadVocab()
            Log.d(TAG, "OCR 初始化完成")
        } catch (e: Exception) {
            Log.e(TAG, "OCR 初始化失败: ${e.message}", e)
        }
    }

    /**
     * 核心推理函数
     */
    fun runOCR(inputBitmap: Bitmap): String {
        if (visionSession == null || llmSession == null) return "Error: Models not loaded"

        try {
            Log.d(TAG, "Step 1: 图片预处理...")
            // 1. Resize & Normalize -> FloatBuffer [1, 3, 1024, 1024]
            val imageTensorBuffer = preprocessImage(inputBitmap)
            val imageShape = longArrayOf(1, 3, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            val imageTensor = OnnxTensor.createTensor(env, imageTensorBuffer, imageShape)

            Log.d(TAG, "Step 2: 运行视觉编码器...")
            // 2. Vision Encoder Inference
            val visionOutput = visionSession!!.run(Collections.singletonMap("image", imageTensor))
            // 输出形状: [1, 256, 1024]
            val imageEmbedsTensor = visionOutput.get(0) as OnnxTensor
            val imageEmbedsBuffer = imageEmbedsTensor.floatBuffer

            // 当前的上下文 Embedding Buffer (初始只有图片向量)
            // 注意: 我们需要将 FloatBuffer 转为 FloatArray 以便在 Kotlin 中拼接
            var currentEmbedsArray = FloatArray(imageEmbedsBuffer.remaining())
            imageEmbedsBuffer.get(currentEmbedsArray)

            // 记录当前序列长度 (Vision 输出 256 个 token)
            var currentSeqLen = 256
            val resultText = StringBuilder()

            Log.d(TAG, "Step 3: 进入生成循环...")
            // 3. 生成循环 (Max 500 tokens)
            for (i in 0 until 500) {
                // 3.1 准备 LLM 输入
                // 创建输入 Tensor [1, seq_len, 1024]
                val inputShape = longArrayOf(1, currentSeqLen.toLong(), HIDDEN_SIZE.toLong())
                val inputBuffer = FloatBuffer.wrap(currentEmbedsArray)
                val inputTensor = OnnxTensor.createTensor(env, inputBuffer, inputShape)

                // 3.2 运行 LLM
                val llmOutput = llmSession!!.run(Collections.singletonMap("inputs_embeds", inputTensor))

                // 3.3 获取 Logits [1, seq_len, vocab_size]
                // 我们只需要最后一个 Token 的 Logits
                val logitsTensor = llmOutput.get(0) as OnnxTensor
                val allLogits = logitsTensor.floatBuffer // 这是一个巨大的 Buffer

                // 计算偏移量，只读取最后 VOCAB_SIZE 个 float
                // Total elements = seq_len * vocab_size
                // We want the slice: [(seq_len-1)*vocab_size ... end]
                val startOffset = (currentSeqLen - 1) * VOCAB_SIZE

                // 3.4 Argmax (贪婪搜索)
                var maxLogit = -Float.MAX_VALUE
                var nextTokenId = 0

                // 手动遍历 Buffer 的最后一部分寻找最大值
                for (v in 0 until VOCAB_SIZE) {
                    val logit = allLogits.get(startOffset + v)
                    if (logit > maxLogit) {
                        maxLogit = logit
                        nextTokenId = v
                    }
                }

                inputTensor.close()
                llmOutput.close()

                // 3.5 检查结束符
                if (nextTokenId == EOS_TOKEN_ID_1 || nextTokenId == EOS_TOKEN_ID_2) {
                    Log.d(TAG, "生成结束 (EOS)")
                    break
                }

                // 3.6 解码 Token
                if (nextTokenId < vocab.size) {
                    val word = vocab[nextTokenId].replace("<\\n>", "\n")
                    resultText.append(word)
                    // Log.d(TAG, "Token: $word ($nextTokenId)") // 调试用，生产环境建议注释
                }

                // 3.7 获取新 Token 的 Embedding 并拼接
                // 输入 [1, 1]
                val tokenInputBuffer = LongBuffer.wrap(longArrayOf(nextTokenId.toLong()))
                val tokenInputTensor = OnnxTensor.createTensor(env, tokenInputBuffer, longArrayOf(1, 1))
                val embedOutput = embedSession!!.run(Collections.singletonMap("input_ids", tokenInputTensor))

                val nextEmbedTensor = embedOutput.get(0) as OnnxTensor
                val nextEmbedBuffer = nextEmbedTensor.floatBuffer
                val nextEmbedArray = FloatArray(HIDDEN_SIZE)
                nextEmbedBuffer.get(nextEmbedArray)

                // 拼接数组: Old + New
                currentEmbedsArray = currentEmbedsArray + nextEmbedArray
                currentSeqLen++ // 序列长度 +1

                tokenInputTensor.close()
                embedOutput.close()
            }

            imageTensor.close()
            visionOutput.close()

            return resultText.toString()

        } catch (e: Exception) {
            Log.e(TAG, "推理过程出错", e)
            return "Error: ${e.message}"
        }
    }

    /**
     * 图片预处理: Resize -> Normalize -> CHW Layout
     */
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        // 1. Resize
        val scaledBitmap = Bitmap.createScaledBitmap(bitmap, IMAGE_SIZE, IMAGE_SIZE, true)

        val buffer = FloatBuffer.allocate(1 * 3 * IMAGE_SIZE * IMAGE_SIZE)

        // 2. Extract Pixels
        val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)
        scaledBitmap.getPixels(pixels, 0, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE)

        // 3. Normalize & Reorder (HWC -> CHW)
        // Planar 格式: 先放所有 R，再放所有 G，再放所有 B
        for (c in 0 until 3) { // Channel
            for (i in pixels.indices) { // Pixel
                val pixel = pixels[i]
                val value = when (c) {
                    0 -> Color.red(pixel)
                    1 -> Color.green(pixel)
                    else -> Color.blue(pixel)
                }

                // 归一化: (value/255 - mean) / std
                val normalized = ((value / 255.0f) - MEAN[c]) / STD[c]
                buffer.put(normalized)
            }
        }
        buffer.rewind()

        if (scaledBitmap != bitmap) {
            scaledBitmap.recycle()
        }

        return buffer
    }

    private fun loadVocab() {
        vocab.clear()
        try {
            // vocab.txt 应该在 assets 根目录下
            context.assets.open("vocab.txt").use { inputStream ->
                BufferedReader(InputStreamReader(inputStream)).use { reader ->
                    var line = reader.readLine()
                    while (line != null) {
                        vocab.add(line)
                        line = reader.readLine()
                    }
                }
            }
            Log.d(TAG, "词表加载完成，大小: ${vocab.size}")
        } catch (e: Exception) {
            Log.e(TAG, "加载词表失败", e)
        }
    }

    private fun readAssetBytes(fileName: String): ByteArray {
        return context.assets.open(fileName).use { it.readBytes() }
    }

    // 释放资源
    fun close() {
        visionSession?.close()
        embedSession?.close()
        llmSession?.close()
        env.close()
    }
}
