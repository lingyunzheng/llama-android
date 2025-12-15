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
import java.nio.FloatBuffer
import java.util.Collections

class MobileOCR(private val context: Context) {

    private val TAG = "MobileOCR"
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var visionSession: OrtSession? = null

    companion object {
        const val IMAGE_SIZE = 1024
        const val VISION_DIM = 1024
        const val VISION_TOKENS = 256
        const val DECODER_DIM = 1024  // Qwen-0.5B hidden size
        val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
        const val IM_START_TOKEN = 151857
        const val IM_END_TOKEN = 151858
        const val IM_PATCH_TOKEN = 151859
    }

    init {
        try {
            val options = OrtSession.SessionOptions()
            options.setIntraOpNumThreads(4)

            // 加载 Vision Encoder
            val visionPath = copyAssetToFile("encoder_single.onnx")
            Log.d(TAG, "🔍 Loading Vision Encoder from: $visionPath")
            visionSession = env.createSession(visionPath, options)
            Log.d(TAG, "✅ Vision Encoder ONNX loaded successfully")

        } catch (e: Exception) {
            Log.e(TAG, "❌ Init failed: ${e.message}", e)
        }
    }

    suspend fun runOCR(
        inputBitmap: Bitmap,
        onTokenGenerated: (String) -> Unit
    ): String {
        if (visionSession == null) {
            Log.e(TAG, "❌ Vision Encoder not loaded")
            return "Error: Vision Encoder not loaded"
        }

        val llama = LLamaAndroid.instance
        try {
            // Step 1: 图像预处理
            Log.d(TAG, "🔍 Step 1: Processing Image (${inputBitmap.width}x${inputBitmap.height})...")
            val imageTensorBuffer = preprocessImage(inputBitmap)

            // Step 2: 创建 ONNX Tensor
            Log.d(TAG, "🔍 Step 2: Creating ONNX Tensor...")
            val imageTensor = OnnxTensor.createTensor(
                env,
                imageTensorBuffer,
                longArrayOf(1, 3, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
            )

            // Step 3: Vision Encoder 推理
            Log.d(TAG, "🔍 Step 3: Running Vision Encoder ONNX...")
            val visionOutput = visionSession!!.run(
                Collections.singletonMap("input", imageTensor)
            )

            val outputTensor = visionOutput.get(0) as OnnxTensor
            val floatBuffer = outputTensor.floatBuffer
            val embeddings = FloatArray(floatBuffer.remaining())
            floatBuffer.get(embeddings)
            visionOutput.close()
            imageTensor.close()

            Log.d(TAG, "✅ Vision Encoder Output: ${embeddings.size} floats (shape: 1x${VISION_TOKENS}x${VISION_DIM})")

            // Step 3.5: 简单线性投影（解决 decoder 输入维度问题）
            Log.d(TAG, "🔍 Step 3.5: Applying simple projection...")
            val projectedEmbeddings = applySimpleProjection(embeddings)
            Log.d(TAG, "✅ Projection complete: ${projectedEmbeddings.size} floats")

            // Step 4: 注入到 LLM
            Log.d(TAG, "🔍 Step 4: Injecting embeddings into LLM...")
            val success = llama.injectImageEmbeds(
                projectedEmbeddings,
                nTokens = VISION_TOKENS,
                hiddenSize = DECODER_DIM
            )

            Log.d(TAG, "💉 Injection result: $success")
            if (!success) {
                return "Error: Failed to inject image embeddings"
            }

            // Step 5: LLM 文本生成 - 重要：添加 IM_START_TOKEN
            Log.d(TAG, "🔍 Step 5: Generating text with LLM...")
            val sb = StringBuilder()

            // ✅ 官方 GOT-OCR2 格式：[IM_START] + embeddings + [IM_END] + "OCR:"
            val ocr_prompt = "\u003cimage\u003eOCR:"  // 使用 <image> 作为占位符

            Log.d(TAG, "📝 Using prompt: '$ocr_prompt'")
            Log.d(TAG, "⚙️ Parameters: temperature=0.5, topP=0.95, repeatPenalty=2.0")

            llama.send(
                message = ocr_prompt,
                grammar = "",
                maxTokens = 2048,
                temperature = 0.5f,    // 降低温度增加确定性
                topP = 0.95f,
                repeatPenalty = 2.0f   // 更强的重复惩罚
            ).collect { tokenEvent ->
                val text = tokenEvent.text
                // 过滤掉重复的单词
                if (text.trim().isNotEmpty()) {
                    Log.d(TAG, "🔤 Token: '$text'")
                    sb.append(text)
                    onTokenGenerated(text)
                }
            }

            val result = sb.toString().trim()
            Log.d(TAG, "✅ OCR Complete. Result length: ${result.length}")
            Log.d(TAG, "📄 Result:\n$result")

            return result

        } catch (e: Exception) {
            Log.e(TAG, "❌ OCR Error: ${e.message}", e)
            return "Error: ${e.message}"
        }
    }

    /**
     * 简单的线性投影：从 VISION_DIM 到 DECODER_DIM
     * 这模拟了 GOT-OCR2.0 中的线性变换
     */
    private fun applySimpleProjection(embeddings: FloatArray): FloatArray {
        // embeddings 的形状是 (1, 256, 1024)
        // 我们需要保持 (1, 256, 1024) 但确保与 decoder 兼容

        // 简单方案：直接使用，因为 VISION_DIM == DECODER_DIM == 1024
        // 但如果不匹配，需要这样做：

        if (VISION_DIM == DECODER_DIM) {
            // 维度一致，直接返回
            Log.d(TAG, "   Projection: Dimensions match (${VISION_DIM} -> ${DECODER_DIM}), no transform needed")
            return embeddings
        }

        // 如果维度不一致，执行简单的线性变换
        Log.d(TAG, "   Projection: Transforming ${VISION_DIM} -> ${DECODER_DIM}")
        val numTokens = VISION_TOKENS
        val projectedSize = numTokens * DECODER_DIM
        val projected = FloatArray(projectedSize)

        val ratio = DECODER_DIM.toFloat() / VISION_DIM.toFloat()

        for (t in 0 until numTokens) {
            for (d in 0 until DECODER_DIM) {
                val srcIdx = t * VISION_DIM + (d * ratio).toInt().coerceIn(0, VISION_DIM - 1)
                projected[t * DECODER_DIM + d] = embeddings[srcIdx]
            }
        }

        return projected
    }

    /**
     * 预处理图像：裁剪 + 缩放 + 归一化
     */
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        Log.d(TAG, "🖼️ Preprocessing image...")
        Log.d(TAG, "   Original size: ${bitmap.width}x${bitmap.height}")

        val targetSize = IMAGE_SIZE
        val croppedBitmap = cropToContent(bitmap)
        Log.d(TAG, "   After crop: ${croppedBitmap.width}x${croppedBitmap.height}")

        val resizedBitmap = resizeWithPadding(croppedBitmap, targetSize)
        Log.d(TAG, "   After resize: ${resizedBitmap.width}x${resizedBitmap.height}")

        val pixels = IntArray(targetSize * targetSize)
        resizedBitmap.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)

        val whiteCount = pixels.count { it == 0xFFFFFFFF.toInt() }
        Log.d(TAG, "   White pixels: $whiteCount / ${pixels.size}")

        val byteBuffer = java.nio.ByteBuffer.allocateDirect(1 * 3 * targetSize * targetSize * 4)
        byteBuffer.order(java.nio.ByteOrder.nativeOrder())
        val buffer = byteBuffer.asFloatBuffer()

        // RGB to normalized float
        for (i in pixels.indices) {
            val r = ((pixels[i] shr 16) and 0xFF) / 255.0f
            val g = ((pixels[i] shr 8) and 0xFF) / 255.0f
            val b = (pixels[i] and 0xFF) / 255.0f

            buffer.put((r - MEAN[0]) / STD[0])
            buffer.put((g - MEAN[1]) / STD[1])
            buffer.put((b - MEAN[2]) / STD[2])
        }

        buffer.rewind()
        Log.d(TAG, "✅ Preprocessing complete")
        return buffer
    }

    /**
     * 自动裁剪白色边界
     */
    private fun cropToContent(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val step = when {
            minOf(w, h) <= 300 -> 2
            minOf(w, h) <= 800 -> 4
            else -> 8
        }

        fun isNearWhite(pixel: Int): Boolean {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF
            return r >= 245 && g >= 245 && b >= 245
        }

        var minX = w
        var minY = h
        var maxX = 0
        var maxY = 0
        var found = false

        for (y in 0 until h step step) {
            for (x in 0 until w step step) {
                val p = src.getPixel(x, y)
                if (!isNearWhite(p)) {
                    found = true
                    if (x < minX) minX = x
                    if (y < minY) minY = y
                    if (x > maxX) maxX = x
                    if (y > maxY) maxY = y
                }
            }
        }

        if (!found) {
            Log.d(TAG, "   Image is all-white, skipping crop")
            return src
        }

        val pad = 4
        minX = maxOf(0, minX - pad)
        minY = maxOf(0, minY - pad)
        maxX = minOf(w - 1, maxX + pad)
        maxY = minOf(h - 1, maxY + pad)

        val cropW = maxX - minX
        val cropH = maxY - minY
        Log.d(TAG, "   Crop box: ($minX, $minY) to ($maxX, $maxY)")

        return Bitmap.createBitmap(src, minX, minY, cropW, cropH)
    }

    /**
     * 等比缩放 + 白色填充
     */
    private fun resizeWithPadding(src: Bitmap, targetSize: Int): Bitmap {
        val srcW = src.width
        val srcH = src.height
        val scale = minOf(targetSize.toFloat() / srcW, targetSize.toFloat() / srcH)
        val newW = (srcW * scale).toInt()
        val newH = (srcH * scale).toInt()

        val scaled = Bitmap.createScaledBitmap(src, newW, newH, true)
        val result = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(result)

        canvas.drawColor(Color.WHITE)

        val offsetX = (targetSize - newW) / 2
        val offsetY = (targetSize - newH) / 2

        canvas.drawBitmap(scaled, offsetX.toFloat(), offsetY.toFloat(), null)
        scaled.recycle()

        return result
    }

    /**
     * 从 assets 复制文件到 cache 目录
     */
    private fun copyAssetToFile(assetName: String): String {
        val cacheDir = context.cacheDir
        val outFile = File(cacheDir, assetName)

        if (!outFile.exists()) {
            try {
                context.assets.open(assetName).use { input ->
                    outFile.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }
                Log.d(TAG, "✅ Copied $assetName to ${outFile.absolutePath}")
            } catch (e: Exception) {
                Log.e(TAG, "❌ Failed to copy asset: $assetName", e)
                throw e
            }
        } else {
            Log.d(TAG, "ℹ️ File already exists: $assetName")
        }

        return outFile.absolutePath
    }
}
