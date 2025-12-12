package com.example.llama

import android.app.DownloadManager
import android.net.Uri
import android.util.Log
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.core.database.getLongOrNull
import androidx.core.net.toUri
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.io.File

data class Downloadable(val name: String, val source: Uri, val destination: File) {
    companion object {
        @JvmStatic
        private val tag: String? = this::class.qualifiedName

        sealed interface State

        data object Ready : State

        data class Downloading(val id: Long) : State

        data class Downloaded(val downloadable: Downloadable) : State

        data class Error(val message: String) : State

        @JvmStatic
        @Composable
        fun Button(viewModel: MainViewModel, dm: DownloadManager, item: Downloadable) {
            var status: State by remember {
                mutableStateOf(
                    if (item.destination.exists()) Downloaded(item)
                    else Ready
                )
            }

            var progress by remember { mutableDoubleStateOf(0.0) }
            val coroutineScope = rememberCoroutineScope()

            suspend fun waitForDownload(result: Downloading, item: Downloadable): State {
                while (true) {
                    val cursor = dm.query(DownloadManager.Query().setFilterById(result.id))
                        ?: return Error("dm.query() returned null")

                    if (!cursor.moveToFirst() || cursor.count < 1) {
                        cursor.close()
                        return Ready
                    }

                    val pix = cursor.getColumnIndex(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR)
                    val tix = cursor.getColumnIndex(DownloadManager.COLUMN_TOTAL_SIZE_BYTES)

                    val sofar = cursor.getLongOrNull(pix) ?: 0
                    val total = cursor.getLongOrNull(tix) ?: 1

                    cursor.close()

                    if (sofar == total) {
                        return Downloaded(item)
                    }

                    progress = (sofar * 1.0) / total
                    delay(1000L)
                }
            }

            fun onClick() {
                when (val s = status) {
                    is Downloaded -> {
                        // ✅ 修复：现在模型由 solveProblem() 自动加载，不需要手动加载
                        // 只需提示用户模型已下载，让他们点击"求解"按钮
                        Log.d(tag, "✅ Model downloaded: ${item.destination.path}")
                        viewModel.messages.add("System: ✅ ${item.name} 已下载，点击求解开始使用")
                    }

                    is Downloading -> {
                        coroutineScope.launch {
                            status = waitForDownload(s, item)
                        }
                    }

                    else -> {
                        item.destination.delete()
                        val request = DownloadManager.Request(item.source).apply {
                            setTitle("Downloading model")
                            setDescription("Downloading model: ${item.name}")
                            setAllowedNetworkTypes(DownloadManager.Request.NETWORK_WIFI)
                            setDestinationUri(item.destination.toUri())
                        }

                        Log.d(tag, "Saving ${item.name} to ${item.destination.path}")
                        val id = dm.enqueue(request)
                        status = Downloading(id)
                        onClick() // 递归调用以检查下载进度
                    }
                }
            }

            // Material3 Button
            Button(
                onClick = { onClick() },
                enabled = status !is Downloading
            ) {
                when (status) {
                    is Downloading -> Text(text = "Downloading ${(progress * 100).toInt()}%")
                    is Downloaded -> Text(text = "Load ${item.name}")
                    is Ready -> Text(text = "Download ${item.name}")
                    is Error -> Text(text = "Error")
                }
            }
        }
    }
}
