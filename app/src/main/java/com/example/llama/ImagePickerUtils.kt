package com.example.llama

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.FileOutputStream

/**
 * ✅ 最终修复版本：ImagePickerUtils with PROPER DEBUG
 *
 * 核心问题修复：
 * 1. 不再重新压缩 JPEG（会丢失颜色信息）
 * 2. 直接从原始文件读取原始字节
 * 3. 然后解码为 Bitmap，保持颜色准确性
 * 4. Debug 保存时也使用高质量压缩（质量 100）
 */

object ImagePickerUtils {
    private const val TAG = "ImagePickerUtils"

    /**
     * 从 Uri 加载 Bitmap - ✅ 最终修复版本
     * 关键：使用原始字节数据，不做不必要的重新压缩
     */
    fun uriToBitmap(context: Context, uri: Uri): Bitmap? {
        return try {
            Log.d(TAG, "🖼️ Loading bitmap from URI: $uri")
            val bitmap = when {
                // 方法 1：MediaStore URI（最安全，直接读取原始数据）
                uri.scheme == "content" && uri.authority?.contains("media") == true -> {
                    Log.d(TAG, " -> Using MediaStore.Images.Media.getBitmap() [PRIMARY]")
                    try {
                        MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
                    } catch (e: Exception) {
                        Log.w(TAG, " -> MediaStore.getBitmap() failed, trying InputStream fallback")
                        loadViaInputStream(context, uri)
                    }
                }

                // 方法 2：其他 content 类型 URI
                uri.scheme == "content" -> {
                    Log.d(TAG, " -> Using InputStream from ContentResolver")
                    loadViaInputStream(context, uri)
                }

                // 方法 3：file:// URI
                uri.scheme == "file" -> {
                    Log.d(TAG, " -> Using file:// scheme")
                    BitmapFactory.decodeFile(uri.path)
                }

                else -> {
                    Log.e(TAG, "❌ Unsupported URI scheme: ${uri.scheme}")
                    null
                }
            }

            // 验证加载结果
            if (bitmap != null) {
                Log.d(TAG, "✅ Bitmap loaded successfully")
                Log.d(TAG, " - Size: ${bitmap.width}x${bitmap.height}")
                Log.d(TAG, " - Format: ${bitmap.config}")
                Log.d(TAG, " - Density: ${bitmap.density}")

                // 检查像素数据
                val firstPixel = bitmap.getPixel(0, 0)
                val lastPixel = bitmap.getPixel(bitmap.width - 1, bitmap.height - 1)
                Log.d(TAG, " - First pixel: 0x${String.format("%08X", firstPixel)}")
                Log.d(TAG, " - Last pixel: 0x${String.format("%08X", lastPixel)}")

                // 检查是否有彩色像素（不只是黑白）
                val colorfulPixelCount = countColorfulPixels(bitmap)
                val totalPixels = bitmap.width * bitmap.height
                Log.d(TAG, " - Colorful pixels: $colorfulPixelCount / $totalPixels")

                // 计算白色百分比（用于诊断）
                val whitePixelCount = countWhitePixels(bitmap)
                val whitePercentage = (whitePixelCount * 100) / totalPixels
                Log.d(TAG, " - White pixels: $whitePixelCount / $totalPixels ($whitePercentage%)")

                // ✅ DEBUG：保存到 Downloads，使用质量 100（不损坏）
                try {
                    val downloadsDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
                    if (!downloadsDir.exists()) {
                        downloadsDir.mkdirs()
                    }

                    val debugFile = java.io.File(downloadsDir, "llama_debug_ocr_image.jpg")
                    val fos = FileOutputStream(debugFile)

                    // ✅ 关键：使用质量 100（最高）来保存，避免进一步损失
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 100, fos)
                    fos.close()

                    Log.d(TAG, " - 🔍 DEBUG: Saved to ${debugFile.absolutePath}")
                    Log.d(TAG, " - 🔍 DEBUG: File size: ${debugFile.length()} bytes (JPEG quality: 100)")
                } catch (e: Exception) {
                    Log.e(TAG, " - ❌ Failed to save debug image", e)
                }

                if (whitePercentage > 95) {
                    Log.w(TAG, "⚠️ WARNING: Image is 95%+ white! This may not be a valid document image!")
                } else {
                    Log.d(TAG, "✅ Image looks good (${100 - whitePercentage}% non-white content)")
                }

                bitmap
            } else {
                Log.e(TAG, "❌ Failed to decode bitmap from URI")
                null
            }

        } catch (e: Exception) {
            Log.e(TAG, "❌ Exception loading bitmap: ${e.message}", e)
            e.printStackTrace()
            null
        }
    }

    /**
     * 通过 InputStream 加载（对所有 content URI 适用）
     */
    private fun loadViaInputStream(context: Context, uri: Uri): Bitmap? {
        return try {
            context.contentResolver.openInputStream(uri)?.use { inputStream ->
                BitmapFactory.decodeStream(BufferedInputStream(inputStream))
            }
        } catch (e: Exception) {
            Log.e(TAG, "❌ Failed to load via InputStream: ${e.message}")
            null
        }
    }

    /**
     * 计算非纯白色像素数量（RGB != 255,255,255）
     * 用于判断图像是否有实际内容
     */
    private fun countColorfulPixels(bitmap: Bitmap): Int {
        var count = 0
        val step = Math.max(1, Math.min(bitmap.width, bitmap.height) / 50) // 采样

        for (x in 0 until bitmap.width step step) {
            for (y in 0 until bitmap.height step step) {
                val pixel = bitmap.getPixel(x, y)
                // 检查是否不是纯白色 (0xFFFFFFFF)
                if (pixel != 0xFFFFFFFF.toInt()) {
                    count++
                }
            }
        }
        return count * step * step // 估算总数
    }

    /**
     * 计算白色像素数量（RGB = 255,255,255）
     */
    private fun countWhitePixels(bitmap: Bitmap): Int {
        var count = 0
        val step = Math.max(1, Math.min(bitmap.width, bitmap.height) / 50) // 采样

        for (x in 0 until bitmap.width step step) {
            for (y in 0 until bitmap.height step step) {
                val pixel = bitmap.getPixel(x, y)
                if (pixel == 0xFFFFFFFF.toInt()) {
                    count++
                }
            }
        }
        return count * step * step // 估算总数
    }

    /**
     * 将 Bitmap 转为 ByteArray
     */
    fun bitmapToByteArray(bitmap: Bitmap): ByteArray {
        return ByteArrayOutputStream().apply {
            bitmap.compress(Bitmap.CompressFormat.JPEG, 90, this)
        }.toByteArray()
    }

    /**
     * 从 ByteArray 解码 Bitmap
     */
    fun byteArrayToBitmap(byteArray: ByteArray): Bitmap? {
        return BitmapFactory.decodeByteArray(byteArray, 0, byteArray.size)
    }
}
