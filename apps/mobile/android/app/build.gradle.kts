import java.util.Properties

plugins { id("com.android.application") }

// The release signing key lives on the drive, never in git: .cache/android/signing/ (see apps/mobile/README.md).
// Lose it and phones can't update the app any more: keep a backup copy.
val signingFile = rootDir.resolve("../../../.cache/android/signing/signing.properties")
val signing = Properties().apply { if (signingFile.exists()) signingFile.inputStream().use { load(it) } }

android {
    namespace = "com.verbolive.listen"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.verbolive.listen"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
    }

    signingConfigs {
        if (signing.isNotEmpty()) {
            create("release") {
                storeFile = signingFile.parentFile.resolve(signing.getProperty("storeFile"))
                storePassword = signing.getProperty("storePassword")
                keyAlias = signing.getProperty("keyAlias")
                keyPassword = signing.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (signing.isNotEmpty()) signingConfig = signingConfigs.getByName("release")
        }
    }

    // start.html is shared with the iPhone app (apps/mobile/shared)
    sourceSets.getByName("main").assets.srcDirs("../../shared")

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("androidx.media3:media3-exoplayer:1.11.1")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    // QR scanner from Google Play services: no camera permission needed, free
    implementation("com.google.android.gms:play-services-code-scanner:16.1.0")
    implementation("androidx.core:core:1.17.0")
}
