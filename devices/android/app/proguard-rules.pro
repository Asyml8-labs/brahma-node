# OkHttp and Okio ship their own consumer rules. Nothing in :core uses reflection except the
# optional sun.misc.Unsafe cleaner lookup, which is JVM-only and fails safe on Android.
-dontwarn sun.misc.Unsafe
