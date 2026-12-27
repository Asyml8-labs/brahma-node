// SPDX-License-Identifier: AGPL-3.0-only
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Pure Kotlin/JVM: no Android imports, so the same code runs in the app, the CLI and the tests.
plugins {
    id("org.jetbrains.kotlin.jvm")
    `java-library`
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions { jvmTarget.set(JvmTarget.JVM_17) }
}

dependencies {
    api("com.squareup.okhttp3:okhttp:4.12.0")
    testImplementation("junit:junit:4.13.2")
    testImplementation("com.google.code.gson:gson:2.11.0")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
}

tasks.test {
    // Golden vectors shared with every port (devices/fixtures/v1), read by relative path.
    systemProperty("brahma.fixtures", rootProject.file("../fixtures/v1").absolutePath)
    maxHeapSize = "1g"
    jvmArgs("-XX:MaxDirectMemorySize=2g")
    testLogging {
        events("passed", "skipped", "failed")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

// ./gradlew :core:bench  -- ms per row for a Granite-sized expert (H=1024, F=512).
tasks.register<JavaExec>("bench") {
    group = "verification"
    description = "Times the expert kernel on this JVM."
    dependsOn("testClasses")
    classpath = sourceSets["test"].runtimeClasspath
    mainClass.set("ai.brahma.attach.KernelBenchKt")
    jvmArgs("-Xmx1g", "-XX:MaxDirectMemorySize=4g")
}
