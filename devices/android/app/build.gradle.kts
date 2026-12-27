// SPDX-License-Identifier: AGPL-3.0-only
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// The Android app for phones and tablets. Framework widgets only (no AndroidX, no Play Services):
// the only dependency is :core, which brings OkHttp.
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.brahma.device"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "ai.brahma.device"
        minSdk = 29            // Android 10: PowerManager thermal status, SharedMemory, DayNight DeviceDefault
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        buildConfig = true
    }

    lint {
        abortOnError = true
        checkReleaseBuilds = false
    }

    packaging {
        resources.excludes += setOf("META-INF/versions/9/previous-compilation-data.bin")
    }

    // The full node's runtime and its JNI launcher, made by devices/android/node/build_runtime.py.
    // Without them the app builds as before and offers only the light host.
    sourceSets["main"].assets.srcDir("build/node-runtime/assets")
    sourceSets["main"].jniLibs.srcDir("build/node-runtime/jniLibs")
    androidResources { noCompress += "zip" }       // already deflated; read once, at first start
    // Brahma's engine for chat away from the computer (libbrahma_mobile.so + the JNI shim
    // libbrahma_chat.so), made by devices/android/engine/build_engine.sh.
    sourceSets["main"].jniLibs.srcDir("build/engine/jniLibs")
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    implementation(project(":core"))
}
