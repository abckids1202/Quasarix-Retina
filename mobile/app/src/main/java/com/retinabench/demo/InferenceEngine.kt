package com.retinabench.demo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import org.json.JSONObject
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

internal fun sha256(bytes: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 255) }

internal fun AssetManager.json(name: String) = JSONObject(open(name).bufferedReader().use { it.readText() })

/** Owned by the activity's single inference executor. No network or external input. */
internal class InferenceEngine(private val assets: AssetManager) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private val meta = assets.json("model.json")

    private fun session(): OrtSession {
        session?.let { return it }
        check(meta.getBoolean("research_only") && !meta.getBoolean("test_evaluated"))
        val model = assets.open("d6.onnx").use { it.readBytes() }
        check(sha256(model) == meta.getString("onnx_sha256")) { "Model checksum mismatch" }
        val created = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            env.createSession(model, options)
        }
        session = created
        return created
    }

    data class Result(val score: Double, val milliseconds: Double)

    fun predict(bitmap: Bitmap, expectedTensorSha: String? = null): Result {
        require(bitmap.width == 384 && bitmap.height == 384) { "Expected a 384 × 384 prepared image" }
        val n = 384 * 384
        val pixels = IntArray(n)
        bitmap.getPixels(pixels, 0, 384, 0, 0, 384, 384)
        val input = FloatArray(3 * n)
        for (i in pixels.indices) {
            input[i] = Color.red(pixels[i]) / 127.5f - 1f
            input[i+n] = Color.green(pixels[i]) / 127.5f - 1f
            input[i+2*n] = Color.blue(pixels[i]) / 127.5f - 1f
        }
        if (expectedTensorSha != null) {
            val bytes=ByteBuffer.allocate(input.size*4).order(ByteOrder.LITTLE_ENDIAN)
            bytes.asFloatBuffer().put(input)
            check(sha256(bytes.array()) == expectedTensorSha) { "RGB tensor preprocessing mismatch" }
        }
        val runtime = session()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1,3,384,384)).use { tensor ->
            val start = SystemClock.elapsedRealtimeNanos()
            runtime.run(mapOf("image" to tensor)).use { output ->
                @Suppress("UNCHECKED_CAST")
                val score = (output[0].value as Array<FloatArray>)[0][0].toDouble()
                check(score.isFinite() && score in 0.0..1.0) { "Invalid model output" }
                return Result(score, (SystemClock.elapsedRealtimeNanos()-start)/1_000_000.0)
            }
        }
    }

    fun verifyCase(item: JSONObject): Bitmap {
        check(item.getString("checkpoint_sha256") == meta.getString("checkpoint_sha256")) { "Checkpoint mismatch" }
        check(item.getString("split") in setOf("train", "val", "open-illustration")) { "Unapproved case split" }
        val file = item.getString("file")
        check(Regex("[a-z0-9-]{1,40}\\.png").matches(file)) { "Invalid case file" }
        val bytes = assets.open("cases/$file").use { it.readBytes() }
        check(sha256(bytes) == item.getString("sha256")) { "Case checksum mismatch" }
        return android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size,
            android.graphics.BitmapFactory.Options().apply { inScaled = false })
            ?: error("Image could not be decoded")
    }

    fun checkParity(): String {
        val vectors = assets.json("parity.json")
        val invalid = Bitmap.createBitmap(8,8,Bitmap.Config.ARGB_8888)
        try {
            check(runCatching { predict(invalid) }.isFailure) { "Invalid image was accepted" }
        } finally { invalid.recycle() }
        var maxError = 0.0
        var totalMs = 0.0
        for (name in listOf("black", "white", "rgb-ramp")) {
            val pixels = IntArray(384*384) { i ->
                val x = i % 384
                val y = i / 384
                when (name) {
                    "black" -> Color.BLACK
                    "white" -> Color.WHITE
                    else -> Color.rgb(x%256, y%256, (x+y)%256)
                }
            }
            val bitmap = Bitmap.createBitmap(pixels,384,384,Bitmap.Config.ARGB_8888)
            val result = predict(bitmap,vectors.getJSONObject(name).getString("tensor_sha256"))
            bitmap.recycle()
            val expected = vectors.getJSONObject(name).getDouble("pytorch")
            val error = kotlin.math.abs(result.score-expected)
            check(error <= 1e-4 && (result.score >= .5) == (expected >= .5)) { "$name parity failed (error $error)" }
            maxError = maxOf(maxError,error)
            totalMs += result.milliseconds
        }
        return "3 RGB vectors passed · max |Δ| %.6f\nInvalid dimensions rejected\nMean ONNX run %.1f ms (this device, 3 runs)".format(maxError,totalMs/3)
    }

    override fun close() {
        session?.close()
        session = null
    }
}
