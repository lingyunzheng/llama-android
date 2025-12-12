
package com.example.llama

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "history_records")
data class HistoryRecord(
    @PrimaryKey(autoGenerate = true)
    val id: Int = 0,

    val timestamp: Long,

    val question: String,

    // ✅ VibeThinker 输出
    val reasoningTrace: String,          // VibeThinker 生成的完整推理过程（<think>...</think>）

    // ✅ Model1 输出
    val briefExplanation: String = "",   // Model1 总结的清晰解释（新增）
    val finalAnswer: String,             // Model1 提取的最终答案
    val keySteps: String,                // Model1 提取的关键步骤（用 \n 分隔）

    // ✅ 耗时统计
    val timeMs: Long = 0L,               // VibeThinker 耗时（毫秒）
    val summaryTimeMs: Long = 0L,        // Model1 总结耗时（毫秒）（新增）

    // ✅ 兼容字段（保留旧代码兼容）
    val confidence: Float = 0f
)
