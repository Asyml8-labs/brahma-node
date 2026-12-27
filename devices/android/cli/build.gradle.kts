// SPDX-License-Identifier: AGPL-3.0-only
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// A JVM main that attaches this Mac to a parent with the same core as the phone app:
//   ./gradlew :cli:installDist && cli/build/install/cli/bin/cli '<link>' --budget-mb 512
plugins {
    id("org.jetbrains.kotlin.jvm")
    application
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    implementation(project(":core"))
}

application {
    mainClass.set("ai.brahma.attach.cli.MainKt")
    // Weights are direct buffers: allow well beyond the heap (this is a cap, not a reservation).
    applicationDefaultJvmArgs = listOf("-XX:MaxDirectMemorySize=64g", "-Xss512k")
}
