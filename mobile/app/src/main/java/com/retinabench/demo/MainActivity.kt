package com.retinabench.demo

import android.app.Activity
import android.app.Dialog
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Build
import android.view.Gravity
import android.view.View
import android.view.Window
import android.view.WindowInsets
import android.widget.*
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.Executors
import kotlin.math.abs

class MainActivity : Activity() {
    private val blue = Color.rgb(0,47,167)
    private val ink = Color.rgb(24,29,39)
    private val muted = Color.rgb(77,85,100)
    private val paper = Color.rgb(247,247,248)
    private val line = Color.rgb(218,221,227)
    private val white = Color.WHITE
    private val worker = Executors.newSingleThreadExecutor()
    private var engine: InferenceEngine? = null
    private var page = 0
    private var selected = 0
    private var busy = false
    private var result: InferenceEngine.Result? = null
    private var message: String? = null
    private var reveal = false
    private var cases = JSONArray()
    private lateinit var body: LinearLayout
    private lateinit var scroll: ScrollView
    private fun dp(n: Int) = (n * resources.displayMetrics.density + .5f).toInt()
    private fun column() = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    private fun text(s: String, size: Float, color: Int = ink, bold: Boolean = false) =
        TextView(this).apply {
            text = s; textSize = size; setTextColor(color)
            if (bold) typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
            includeFontPadding = true
        }
    private fun add(parent: LinearLayout, view: View, top: Int = 0, width: Int = -1, height: Int = -2) {
        parent.addView(view, LinearLayout.LayoutParams(width,height).apply { topMargin=dp(top) })
    }
    private fun rule(parent: LinearLayout, top: Int = 16) =
        add(parent, View(this).apply { setBackgroundColor(line) }, top, -1, dp(1))
    private fun box() = column().apply {
        setPadding(dp(16),dp(16),dp(16),dp(16))
        background = GradientDrawable().apply { setColor(white); cornerRadius=dp(12).toFloat(); setStroke(dp(1),line) }
    }
    private fun action(s: String, primary: Boolean = false, click: () -> Unit) =
        Button(this).apply {
            text=s; isAllCaps=false; textSize=15f; minHeight=dp(48)
            setTextColor(if(primary) white else blue)
            background=GradientDrawable().apply {
                setColor(if(primary) blue else white); cornerRadius=dp(8).toFloat()
                setStroke(dp(1),if(primary) blue else line)
            }
            setPadding(dp(12),dp(8),dp(12),dp(8))
            setOnClickListener { click() }
        }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor=white
        window.navigationBarColor=white
        window.decorView.systemUiVisibility=View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR or View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR
        if (Build.VERSION.SDK_INT >= 30) window.setDecorFitsSystemWindows(false)
        page=savedInstanceState?.getInt("page") ?: 0
        selected=savedInstanceState?.getInt("case") ?: 0
        cases=try { JSONArray(assets.open("cases/index.json").bufferedReader().use { it.readText() }) }
              catch (_: Exception) { JSONArray() }
        selected=selected.coerceIn(0,maxOf(0,cases.length()-1))
        render()
    }
    override fun onSaveInstanceState(out: Bundle) {
        super.onSaveInstanceState(out); out.putInt("page",page); out.putInt("case",selected)
    }
    private fun render(preserveScroll: Boolean = false) {
        if (isFinishing || isDestroyed) return
        val oldScroll=if(preserveScroll && ::scroll.isInitialized) scroll.scrollY else 0
        val root=column().apply { setBackgroundColor(paper) }
        if (Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener { v, insets ->
                val bars=insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                v.setPadding(bars.left,bars.top,bars.right,bars.bottom)
                insets
            }
        }
        val header=column().apply { setBackgroundColor(white); setPadding(dp(20),dp(12),dp(20),dp(8)) }
        add(root,header)
        add(header,text("RETINABENCH  /  RESEARCH",12f,blue,true))
        add(header,text("Retinal image lab",26f,ink,true),3)
        val nav=LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL }
        for ((i,name) in listOf("Gallery","Evidence","Checks").withIndex()) {
            val tab=text(name,15f,if(page==i) blue else muted,page==i).apply {
                gravity=Gravity.CENTER; minHeight=dp(48)
                setOnClickListener { if (!busy) { page=i; message=null; render() } }
                isSelected=page==i
            }
            val cell=column()
            cell.addView(tab,LinearLayout.LayoutParams(-1,dp(46)))
            cell.addView(View(this).apply { setBackgroundColor(if(page==i) blue else line) },
                LinearLayout.LayoutParams(-1,dp(2)))
            nav.addView(cell,LinearLayout.LayoutParams(0,-2,1f))
        }
        add(root,nav)
        scroll=ScrollView(this).apply { isFillViewport=true }
        body=column().apply { setPadding(dp(20),dp(18),dp(20),dp(28)) }
        scroll.addView(body)
        root.addView(scroll,LinearLayout.LayoutParams(-1,0,1f))
        setContentView(root)
        when(page) { 0 -> gallery(); 1 -> evidence(); else -> checks() }
        if(oldScroll>0) scroll.post { scroll.scrollTo(0,oldScroll) }
    }
    private fun notice() {
        add(body,text("Private offline research demo · Not for diagnosis or screening.",14f,muted))
    }
    private fun gallery() {
        notice()
        add(body,text("Case gallery",23f,ink,true),20)
        if(cases.length()==0) {
            add(body,text("No permission-cleared cases are bundled.",16f,muted),8); return
        }
        val item=cases.getJSONObject(selected)
        val controls=LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER_VERTICAL }
        val prev=action("Previous") { select(selected-1) }.apply { isEnabled=!busy && selected>0 }
        val next=action("Next") { select(selected+1) }.apply { isEnabled=!busy && selected<cases.length()-1 }
        controls.addView(prev,LinearLayout.LayoutParams(0,-2,1f))
        controls.addView(text("${selected+1} / ${cases.length()}",14f,muted,true).apply { gravity=Gravity.CENTER },
            LinearLayout.LayoutParams(0,-2,.8f))
        controls.addView(next,LinearLayout.LayoutParams(0,-2,1f))
        add(body,controls,8)
        val card=box()
        add(body,card,12)
        add(card,text("CASE %02d".format(selected+1),12f,blue,true))
        val bitmap=try {
            val file=item.getString("file")
            require(Regex("[a-z0-9-]{1,40}\\.png").matches(file))
            val bytes=assets.open("cases/$file").use { it.readBytes() }
            check(sha256(bytes)==item.getString("sha256"))
            android.graphics.BitmapFactory.decodeByteArray(bytes,0,bytes.size) ?: error("Decode failed")
        } catch (_: Exception) { null }
        if(bitmap==null) {
            add(card,text("Image unavailable or checksum invalid.",15f,muted),8); return
        }
        val image=ImageView(this).apply {
            setImageBitmap(bitmap); scaleType=ImageView.ScaleType.FIT_CENTER
            contentDescription="Prepared fundus illustration, ${item.getString("id")}"
            setBackgroundColor(Color.BLACK)
            setOnClickListener { zoom(bitmap) }
        }
        val side=minOf(resources.displayMetrics.widthPixels-dp(72),dp(440)).coerceAtLeast(dp(100))
        add(card,image,12,-1,side)
        add(card,action("Enlarge image") { zoom(bitmap) },10)
        add(card,text(item.optString("source"),14f,muted),10)
        val analyze=action(if(busy) "Analyzing…" else "Run local inference",true) { analyze(item) }
        analyze.isEnabled=!busy
        add(card,analyze,12)
        if(busy) add(card,ProgressBar(this),8)
        result?.let { r ->
            rule(card)
            add(card,text("Research output",18f,ink,true),12)
            add(card,text(if(r.score>=.5) "Higher grade group · 2–4" else "Lower grade group · 0–1",17f,blue,true),4)
            add(card,text("Model score  %.4f".format(r.score),22f,ink,true),8)
            val proximity=if(abs(r.score-.5)<=.1) "Near decision threshold" else "Away from decision threshold"
            add(card,text("$proximity · threshold 0.50\nScore is uncalibrated. Threshold proximity is a heuristic, not clinical uncertainty.",14f,muted),4)
            add(card,text("ONNX run %.1f ms · image parity passed".format(r.milliseconds),13f,muted),6)
            add(card,action(if(reveal) "Hide reference" else "Reveal reference") { reveal=!reveal; render(true) },10)
            if(reveal) {
                val grade=if(item.isNull("reference_grade")) "Not supplied by source" else item.getInt("reference_grade").toString()
                add(card,text("Reference grade: $grade\n${item.optString("reference_description")}",15f,ink),8)
            }
        }
        message?.let { add(card,text(it,15f,muted,true),10) }
        rule(card)
        add(card,text(item.optString("attribution"),14f,ink,true),10)
        add(card,text("${item.optString("license",item.optString("permission"))} · ${item.optString("changes")}",13f,muted),3)
        add(card,action("Attribution & license") {
            val details=listOf(item.optString("attribution"),item.optString("license",item.optString("permission")),
                item.optString("source_url"),item.optString("license_url"),item.optString("changes"))
                .filter { it.isNotBlank() }.joinToString("\n\n")
            android.app.AlertDialog.Builder(this).setTitle("Image attribution")
                .setMessage(details).setPositiveButton("Close",null).show()
        },8)
    }
    private fun select(index: Int) {
        if(busy || index !in 0 until cases.length()) return
        selected=index; result=null; message=null; reveal=false; render()
    }
    private fun getEngine(): InferenceEngine = engine ?: InferenceEngine(assets).also { engine=it }
    private fun analyze(item: JSONObject) {
        if(busy) return
        busy=true; result=null; message=null; render()
        worker.execute {
            val outcome=runCatching {
                val runtime=getEngine()
                val bitmap=runtime.verifyCase(item)
                val r=try { runtime.predict(bitmap,item.getString("tensor_sha256")) } finally { bitmap.recycle() }
                val expected=item.getDouble("pytorch_score")
                check(abs(r.score-expected)<=1e-4 && (r.score>=.5)==(expected>=.5)) { "Image parity failed" }
                r
            }
            runOnUiThread {
                busy=false; result=outcome.getOrNull()
                message=outcome.exceptionOrNull()?.let { "Inference unavailable. ${it.message ?: "Runtime error"}" }
                render()
            }
        }
    }
    private fun evidence() {
        notice()
        add(body,text("Evidence dashboard",23f,ink,true),18)
        val m=try { assets.json("evidence.json") } catch (_: Exception) {
            add(body,text("Evidence bundle unavailable.",16f,muted),10); return
        }
        add(body,text("D6 · Reused development split",16f,blue,true),5)
        val linked=m.optJSONObject("overlap_audit")?.optInt("linked_development_rows") ?: 0
        if(linked>0) add(body,text("Overlap warning · $linked MMRDR development rows have pixel-similar DDR training candidates. Metrics may be optimistic.",15f,blue,true),8)
        val metrics=box()
        add(body,metrics,12)
        fun percent(key: String) = "%.2f%%".format(100*m.getDouble(key))
        for ((name,key) in listOf("Accuracy" to "accuracy","Sensitivity" to "sensitivity","Specificity" to "specificity")) {
            add(metrics,text(name,14f,muted),8)
            add(metrics,text(percent(key),27f,ink,true),1)
            rule(metrics,8)
        }
        add(metrics,text("${m.getInt("n")} images · threshold 0.50 · grades 0–1 vs 2–4",14f,muted),8)
        val cm=m.getJSONObject("confusion")
        val matrix=box()
        add(body,matrix,12)
        add(matrix,text("Confusion matrix",19f,ink,true))
        add(matrix,text("Rows are reference · columns are prediction",13f,muted),4)
        for ((a,b) in listOf("Pred. lower" to "Pred. higher",
            "Ref. lower · TN ${cm.getInt("tn")}" to "Ref. lower · FP ${cm.getInt("fp")}",
            "Ref. higher · FN ${cm.getInt("fn")}" to "Ref. higher · TP ${cm.getInt("tp")}")) {
            val row=LinearLayout(this)
            for (v in listOf(a,b)) {
                row.addView(text(v,15f,ink,true).apply {
                    gravity=Gravity.CENTER; setPadding(dp(4),dp(12),dp(4),dp(12))
                    setBackgroundColor(paper)
                },LinearLayout.LayoutParams(0,-2,1f).apply { setMargins(dp(2),dp(2),dp(2),dp(2)) })
            }
            add(matrix,row,4)
        }
        val g1=m.getJSONObject("grade1")
        val g2=m.getJSONObject("grade2")
        add(body,text("Grade 2 recall %.2f%% (%d / %d). Grade 1 false positives %d / %d.".format(
            100.0*g2.getInt("tp")/g2.getInt("n"),g2.getInt("tp"),g2.getInt("n"),g1.getInt("fp"),g1.getInt("n")),15f,muted),12)
        add(body,text("Development data informed model selection. These results are not independent clinical validation. Patient grouping is incomplete.",14f,muted),8)
    }
    private fun checks() {
        notice()
        add(body,text("Offline checks",23f,ink,true),18)
        val card=box()
        add(body,card,12)
        add(card,text("D6 · EfficientNet-B0",19f,ink,true))
        add(card,text("Verify model checksum and compare three RGB inputs against pinned PyTorch outputs. Timing covers ONNX execution on this device.",15f,muted),6)
        add(card,action(if(busy) "Checking…" else "Run parity check",true) {
            if(!busy) {
                busy=true; message=null; render()
                worker.execute {
                    val outcome=runCatching { getEngine().checkParity() }
                    runOnUiThread {
                        busy=false
                        message=outcome.getOrElse { "Check failed: ${it.message ?: "Runtime error"}" }
                        render()
                    }
                }
            }
        }.apply { isEnabled=!busy },12)
        message?.let { add(card,text(it,15f,ink,true),10) }
        add(body,text("No camera, upload, network or clinical decision features are enabled.",15f,muted),12)
        add(body,text("D12 ordinal candidate remains unpromoted after its development comparison.",14f,muted),8)
    }
    private fun zoom(bitmap: Bitmap) {
        val dialog=Dialog(this)
        dialog.requestWindowFeature(Window.FEATURE_NO_TITLE)
        val layout=column().apply { setBackgroundColor(Color.BLACK); setPadding(dp(12),dp(12),dp(12),dp(12)) }
        val view=ZoomImageView(this).apply { setImageBitmap(bitmap); contentDescription="Zoomable research image" }
        layout.addView(view,LinearLayout.LayoutParams(-1,0,1f))
        val bar=LinearLayout(this)
        for ((name,fn) in listOf("−" to { view.zoomBy(.8f) }, "+" to { view.zoomBy(1.25f) },
            "Reset" to { view.reset() }, "Close" to { dialog.dismiss() })) {
            bar.addView(action(name,click=fn),LinearLayout.LayoutParams(0,-2,1f).apply { setMargins(dp(2),0,dp(2),0) })
        }
        add(layout,bar,8)
        dialog.setContentView(layout)
        dialog.window?.setLayout(-1,-1)
        dialog.show()
        dialog.window?.setLayout(-1,-1)
    }
    override fun onDestroy() {
        worker.execute { engine?.close(); engine=null }
        worker.shutdown()
        super.onDestroy()
    }
}
