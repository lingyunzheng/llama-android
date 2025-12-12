package com.example.llama

import androidx.room.Dao
import androidx.room.Delete
import androidx.room.Insert
import androidx.room.Query

@Dao
interface HistoryDao {
    @Query("SELECT * FROM history_records ORDER BY timestamp DESC")
    fun getAll(): List<HistoryRecord>

    @Insert
    fun insert(record: HistoryRecord)

    @Delete
    fun delete(record: HistoryRecord)

    @Query("DELETE FROM history_records")
    fun deleteAll()

    // 新增：按 ID 删除
    @Query("DELETE FROM history_records WHERE id = :id")
    fun deleteById(id: Int)
}
