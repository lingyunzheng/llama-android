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
        const val IMAGESIZE = 1024
        const val VISIONDIM = 1024
        const val VISIONTOKENS = 256
        const val DECODERDIM = 1024 // Qwen-0.5B hidden size

        val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

        // Qwen tokenizer special tokens
        const val IM_START_TOKEN = 151857  // <|im_start|>
        const val IM_END_TOKEN = 151858    // <|im_end|>
        const val IMAGE_TOKEN = 151859     // <image>
    }

    init {
        try {
            val options = OrtSession.SessionOptions()
            options.setIntraOpNumThreads(4)

            // Load Vision Encoder
            val visionPath = copyAssetToFile("encoder_single.onnx")
            Log.d(TAG, "Loading Vision Encoder from $visionPath")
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
            // ========== Step 1: Process Image ==========
            Log.d(TAG, "📷 Step 1: Processing Image (${inputBitmap.width}x${inputBitmap.height})...")
            val imageTensorBuffer = preprocessImage(inputBitmap)

            // ========== Step 2: Create ONNX Tensor ==========
            Log.d(TAG, "📊 Step 2: Creating ONNX Tensor...")
            val imageTensor = OnnxTensor.createTensor(
                env,
                imageTensorBuffer,
                longArrayOf(1, 3, IMAGESIZE.toLong(), IMAGESIZE.toLong())
            )

            // ========== Step 3: Run Vision Encoder ==========
            Log.d(TAG, "🔍 Step 3: Running Vision Encoder ONNX...")
            val visionOutput = visionSession!!.run(Collections.singletonMap("input", imageTensor))
            val outputTensor = visionOutput.get(0) as OnnxTensor
            val floatBuffer = outputTensor.floatBuffer
            val embeddings = FloatArray(floatBuffer.remaining())
            floatBuffer.get(embeddings)
            visionOutput.close()
            imageTensor.close()

            Log.d(TAG, "✅ Vision Encoder Output: ${embeddings.size} floats (shape: 1x${VISIONTOKENS}x${VISIONDIM})")

            // ========== Step 3.5: Apply Projection ==========
            Log.d(TAG, "🔄 Step 3.5: Applying projection...")
            val projectedEmbeddings = applySimpleProjection(embeddings)
            Log.d(TAG, "✅ Projection complete: ${projectedEmbeddings.size} floats")

            // ========== Step 4: Inject Embeddings into LLM ==========
            Log.d(TAG, "💉 Step 4: Injecting embeddings into LLM...")
            val success = llama.injectImageEmbeds(
                projectedEmbeddings,
                nTokens = VISIONTOKENS,
                hiddenSize = DECODERDIM
            )
            Log.d(TAG, "📌 Injection result: $success")
            if (!success) {
                return "Error: Failed to inject image embeddings"
            }

            // ========== Step 5: Generate Text with LLM ==========
            // ✅ 关键修复：使用 GOT 原项目的正确 prompt 格式
            // Step 5 - 改为两个独立的 prompt
            Log.d(TAG, "🚀 Step 5: Generating text with LLM...")
            val sb = StringBuilder()

// ✅ 新策略：不在 prompt 里写 <image>，直接用纯文本 prompt
            val systemPrompt = "<|im_start|>system\nYou are a helpful OCR assistant. Extract all visible text from the provided image accurately.<|im_end|>"

// 用户 prompt - 不包含 <image> 文本（因为 embeddings 已经注入了）
            val userPrompt = "<|im_start|>user\nPlease extract all text from this image.\n<|im_end|><|im_start|>assistant\n"

            val fullPrompt = systemPrompt + userPrompt

            Log.d(TAG, "📝 System Prompt: $systemPrompt")
            Log.d(TAG, "📝 User Prompt: $userPrompt")
            Log.d(TAG, "⚙️  Parameters: temperature=0.5, topP=0.9, repeatPenalty=2.0")

            llama.send(
                message = fullPrompt,
                grammar = "",
                maxTokens = 2048,
                temperature = 0.5f,
                topP = 0.9f,
                topK = 40,
                repeatPenalty = 2.0f,
                stopStrings = "<|im_end|>"
            ).collect { tokenEvent ->
                val text = tokenEvent.text
                if (text.trim().isNotEmpty()
                    && text != "<|im_end|>"
                    && text != "<|im_start|>") {
                    Log.d(TAG, "🔤 Token: $text")
                    sb.append(text)
                    onTokenGenerated(text)
                }
            }


            val result = sb.toString().trim()
            Log.d(TAG, "✅ OCR Complete. Result length: ${result.length}")
            Log.d(TAG, "📄 Result: $result")
            return result

        } catch (e: Exception) {
            Log.e(TAG, "❌ OCR Error: ${e.message}", e)
            return "Error: ${e.message}"
        }
    }

    /**
     * Apply projection to align vision embeddings with LLM's embedding space
     * GOT-OCR 2.0: 图像 embeddings (1024 dims) -> LLM (1024 dims)
     * 由于维度相同，直接返回无需变换
     */
    private fun applySimpleProjection(embeddings: FloatArray): FloatArray {
        // embeddings shape: 1, 256, 1024 -> 1, 256, 1024 (for decoder)
        // VISIONDIM = DECODERDIM = 1024，无需投影

        if (VISIONDIM == DECODERDIM) {
            Log.d(TAG, "✅ Projection: Dimensions match ($VISIONDIM -> $DECODERDIM), no transform needed")
            return embeddings
        }

        Log.d(TAG, "🔄 Projection: Transforming $VISIONDIM -> $DECODERDIM")
        val numTokens = VISIONTOKENS
        val projectedSize = numTokens * DECODERDIM
        val projected = FloatArray(projectedSize)
        val ratio = DECODERDIM.toFloat() / VISIONDIM.toFloat()

        for (t in 0 until numTokens) {
            for (d in 0 until DECODERDIM) {
                val srcIdx = (t * VISIONDIM + (d * ratio).toInt().coerceIn(0, VISIONDIM - 1))
                projected[t * DECODERDIM + d] = embeddings[srcIdx]
            }
        }

        return projected
    }

    /**
     * Preprocess image: normalize and convert to tensor format
     */
    private fun preprocessImage(bitmap: Bitmap): FloatBuffer {
        Log.d(TAG, "🖼️  Preprocessing image...")
        Log.d(TAG, "📐 Original size: ${bitmap.width}x${bitmap.height}")

        val targetSize = IMAGESIZE
        val croppedBitmap = cropToContent(bitmap)
        Log.d(TAG, "✂️  After crop: ${croppedBitmap.width}x${croppedBitmap.height}")

        val resizedBitmap = resizeWithPadding(croppedBitmap, targetSize)
        Log.d(TAG, "📏 After resize: ${resizedBitmap.width}x${resizedBitmap.height}")

        val pixels = IntArray(targetSize * targetSize)
        resizedBitmap.getPixels(pixels, 0, targetSize, 0, 0, targetSize, targetSize)

        val whiteCount = pixels.count { it == 0xFFFFFFFF.toInt() }
        Log.d(TAG, "⚪ White pixels: $whiteCount / ${pixels.size}")

        val byteBuffer = java.nio.ByteBuffer.allocateDirect(1 * 3 * targetSize * targetSize * 4)
        byteBuffer.order(java.nio.ByteOrder.nativeOrder())
        val buffer = byteBuffer.asFloatBuffer()

        // RGB to normalized float (按 MEAN/STD 归一化)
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
     * Crop to content: remove white borders
     */
    private fun cropToContent(src: Bitmap): Bitmap {
        val w = src.width
        val h = src.height
        val step = when {
            minOf(w, h) < 300 -> 2
            minOf(w, h) < 800 -> 4
            else -> 8
        }

        fun isNearWhite(pixel: Int): Boolean {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF
            return r > 245 && g > 245 && b > 245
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
            Log.d(TAG, "⚠️  Image is all-white, skipping crop")
            return src
        }

        val pad = 4
        minX = maxOf(0, minX - pad)
        minY = maxOf(0, minY - pad)
        maxX = minOf(w - 1, maxX + pad)
        maxY = minOf(h - 1, maxY + pad)

        val cropW = maxX - minX
        val cropH = maxY - minY

        Log.d(TAG, "✂️  Crop box: ($minX, $minY) to ($maxX, $maxY)...")
        return Bitmap.createBitmap(src, minX, minY, cropW, cropH)
    }

    /**
     * Resize with white padding
     */
    private fun resizeWithPadding(src: Bitmap, targetSize: Int): Bitmap {
        val srcW = src.width
        val srcH = src.height
        val scale = minOf(
            targetSize.toFloat() / srcW,
            targetSize.toFloat() / srcH
        )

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
     * Copy asset file to cache directory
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
                Log.d(TAG, "📋 Copied $assetName to ${outFile.absolutePath}")
            } catch (e: Exception) {
                Log.e(TAG, "❌ Failed to copy asset $assetName", e)
                throw e
            }
        } else {
            Log.d(TAG, "✅ File already exists: $assetName")
        }

        return outFile.absolutePath
    }
}
