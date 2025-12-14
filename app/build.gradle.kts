

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")version "2.0.0"
    kotlin("kapt")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    // ✅ 改为 27（与 llama 一致！！！）
    ndkVersion = "27.0.12077973"

    namespace = "com.example.llama"
    compileSdk = 34

    defaultConfig {
        multiDexEnabled = true
        applicationId = "com.example.llama"
        minSdk = 33
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        vectorDrawables {
            useSupportLibrary = true
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        compose = true
    }

    // ✅ bundle 配置（必须平级于 buildFeatures）
    bundle {
        assetPacks.add(":assetpacks:install_time_assets")
    }
}

// ✅ dependencies 必须在 android 块外面！
dependencies {
    // Asset Delivery
    implementation("com.google.android.play:asset-delivery:2.2.2")

    // Room Database
    val roomVersion = "2.6.1"
    implementation("androidx.room:room-runtime:$roomVersion")
    implementation("androidx.room:room-ktx:$roomVersion")
    kapt("androidx.room:room-compiler:$roomVersion")

    // Core & Lifecycle
    val lifecycleVersion = "2.6.2"
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:$lifecycleVersion")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:$lifecycleVersion")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:$lifecycleVersion")

    // Compose
    implementation(platform("androidx.compose:compose-bom:2024.06.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")

    // Navigation
    val navVersion = "2.7.7"
    implementation("androidx.navigation:navigation-compose:$navVersion")
    implementation("androidx.activity:activity-compose:1.9.0")

    // Other
    implementation("com.mikepenz:multiplatform-markdown-renderer:0.13.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
    implementation("com.google.code.gson:gson:2.10.1")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")
    implementation("androidx.camera:camera-camera2:1.3.4")
    implementation("androidx.camera:camera-lifecycle:1.3.4")
    implementation("androidx.compose.material:material-icons-extended:1.7.6")

    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.17.0")


    // Project modules
    implementation(project(":llama"))

    // Testing
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
    androidTestImplementation(platform("androidx.compose:compose-bom:2024.06.00"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")

    // Debug
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}

tasks.create("pushModelsToDevice") {
    doLast {
        // 源路径：Asset Pack 中的模型
        val sourceDir = project.rootProject.file("assetpacks/install_time_assets/src/main/assets")
        val adb = System.getenv("ANDROID_HOME")?.let { "$it/platform-tools/adb" } ?: "adb"

        // 目标路径：应用外部存储目录
        val targetDir = "/storage/emulated/0/Android/data/com.example.llama/files/"

        if (sourceDir.exists()) {
            println("\n📁 源目录: ${sourceDir.absolutePath}")
            println("📍 目标目录: $targetDir")
            println("📤 正在推送模型文件...\n")

            // 列出所有 .gguf 文件
            val gguFiles = sourceDir.listFiles()?.filter { it.name.endsWith(".gguf") } ?: emptyList()

            if (gguFiles.isEmpty()) {
                println("⚠️  Asset Pack 目录中未找到 .gguf 文件")
                return@doLast
            }

            gguFiles.forEach { file ->
                val fileName = file.name
                val fileSize = file.length() / (1024.0 * 1024 * 1024)
                println("  📦 推送 $fileName (${String.format("%.1f", fileSize)} GB)...")

                try {
                    // 执行 adb push
                    val process = ProcessBuilder(
                        adb, "push",
                        file.absolutePath,
                        "$targetDir$fileName"
                    ).redirectOutput(ProcessBuilder.Redirect.INHERIT)
                        .redirectError(ProcessBuilder.Redirect.INHERIT)
                        .start()

                    val exitCode = process.waitFor()
                    if (exitCode == 0) {
                        println("     ✅ 完成\n")
                    } else {
                        println("     ❌ 失败 (退出码: $exitCode)")
                        println("     💡 请确保设备已连接: adb devices\n")
                    }
                } catch (e: Exception) {
                    println("     ❌ 异常: ${e.message}\n")
                }
            }

            println("✅ 模型文件推送完成！\n")
        } else {
            println("❌ Asset Pack 源目录不存在: ${sourceDir.absolutePath}\n")
        }
    }
}

// 在 assembleDebug 之后执行推送
 //afterEvaluate {
 // tasks.findByName("assembleDebug")?.finalizedBy("pushModelsToDevice")
 //tasks.findByName("installDebug")?.finalizedBy("pushModelsToDevice")
//}
