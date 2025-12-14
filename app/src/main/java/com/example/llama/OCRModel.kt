package com.example.llama

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.util.Collections

class MobileOCR(private val context: Context) {

    private val TAG = "MobileOCR"
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var visionSession: OrtSession? = null

    companion object {
        const val IMAGE_SIZE = 1024
        // ✅ CLIP 标准参数，配合 NativeOrder 使用
        val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
    }

    init {
        try {
            val options = OrtSession.SessionOptions()
            options.setIntraOpNumThreads(4)
            // 确保文件名匹配
            val visionPath = copyAssetToFile("encoder_single.onnx")
            visionSession = env.createSession(visionPath, options)
            Log.d(TAG, "✅ Vision Encoder loaded")
        } catch (e: Exception) {
            Log.e(TAG, "Init failed", e)
        }
    }

    suspend fun runOCR(inputBitmap: Bitmap, onTokenGenerated: (String) -> Unit): String {
        if (visionSession == null) return "Error: Vision model not loaded"

        val llama = LLamaAndroid.instance

        try {
            Log.d(TAG, "Step 1: Processing Image...")

            val imageTensorBuffer = preprocessImage(inputBitmap)
            val imageTensor = OnnxTensor.createTensor(env, imageTensorBuffer, longArrayOf(1, 3, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong()))

            // ONNX 必须使用 'input' (你的模型就是这个名)
            val visionOutput = visionSession!!.run(Collections.singletonMap("input", imageTensor))

            val outputTensor = visionOutput.get(0) as OnnxTensor
            val floatBuffer = outputTensor.floatBuffer
            val embeddings = FloatArray(floatBuffer.remaining())
            floatBuffer.get(embeddings)

            visionOutput.close()
            imageTensor.close()

            Log.d(TAG, "Step 2: Injecting...")
            val success = llama.injectImageEmbeds(embeddings, nTokens = 256, hiddenSize = 1024)
            if (!success) return "Error: Failed to inject image embeddings"

            Log.d(TAG, "Step 3: Generating...")
            val sb = StringBuilder()

            // 🟢 最终 Prompt：简单直接，因为 BOS 问题已在 C++ 解决
            val prompt = "OCR: "

            llama.send(
                message = prompt,
                maxTokens = 1024,
                temperature = 0.1f, // 保持低温度
                topP = 0.1f,
                repeatPenalty = 1.2f
            ).collect { tokenEvent ->
                val text = tokenEvent.text
                sb.append(text)
                onTokenGenerated(text)
            }

            return sb.toString()

        } catch (e: Exception) {
            Log.e(TAG, "Run error", e)
            return "Error: ${e.message}"
        }
    }

    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        val targetSize = IMAGE_SIZE

        // 1. 创建白色底图
        val resultBitmap = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(resultBitmap)
        canvas.drawColor(Color.WHITE)

        val scale = targetSize.toFloat() / kotlin.math.max(bitmap.width, bitmap.height)
        val scaledWidth = (bitmap.width * scale).toInt()
        val scaledHeight = (bitmap.height * scale).toInt()
        val left = (targetSize - scaledWidth) / 2f
        val top = (targetSize - scaledHeight) / 2f

        val scaledSrc = Bitmap.createScaledBitmap(bitmap, scaledWidth, scaledHeight, true)
        canvas.drawBitmap(scaledSrc, left, top, null)

        // 可选：保存调试图片
        // saveDebugBitmap(resultBitmap)

        val pixels = IntArray(targetSize * targetSize)
        resultBitmap.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)

        // ✅ 关键：NativeOrder + Mean/Std
        val byteBuffer = java.nio.ByteBuffer.allocateDirect(1 * 3 * targetSize * targetSize * 4)
        byteBuffer.order(java.nio.ByteOrder.nativeOrder())
        val buffer = byteBuffer.asFloatBuffer()

        val meanR = MEAN[0]; val meanG = MEAN[1]; val meanB = MEAN[2]
        val stdR = STD[0]; val stdG = STD[1]; val stdB = STD[2]

        for (i in pixels.indices) {
            val r = ((pixels[i] shr 16) and 0xFF) / 255.0f
            buffer.put((r - meanR) / stdR)
        }
        for (i in pixels.indices) {
            val g = ((pixels[i] shr 8) and 0xFF) / 255.0f
            buffer.put((g - meanG) / stdG)
        }
        for (i in pixels.indices) {
            val b = (pixels[i] and 0xFF) / 255.0f
            buffer.put((b - meanB) / stdB)
        }

        buffer.rewind()
        return buffer
    }

    private fun copyAssetToFile(fileName: String): String {
        val file = File(context.cacheDir, fileName)
        if (file.exists()) return file.absolutePath
        context.assets.open(fileName).use { ins -> FileOutputStream(file).use { outs -> ins.copyTo(outs) } }
        return file.absolutePath
    }

    // 可选的 debug 函数
    private fun saveDebugBitmap(bitmap: Bitmap) { /* ... */ }
}
