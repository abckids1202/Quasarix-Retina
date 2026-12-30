package com.retinabench.demo

import android.content.Context
import android.graphics.Matrix
import android.graphics.RectF
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.widget.ImageView

/** Fit-to-view image with bounded pinch, double tap and drag. */
class ZoomImageView(context: Context) : ImageView(context) {
    private val transform = Matrix()
    private var zoom = 1f
    private val scale = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            zoomBy(detector.scaleFactor, detector.focusX, detector.focusY)
            return true
        }
    })
    private val tap = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDown(e: MotionEvent) = true
        override fun onSingleTapConfirmed(e: MotionEvent): Boolean = performClick()
        override fun onDoubleTap(e: MotionEvent): Boolean {
            if (zoom > 1f) reset() else zoomBy(2f,e.x,e.y)
            return true
        }
    })
    private var lastX=0f
    private var lastY=0f
    init { scaleType=ScaleType.MATRIX; setBackgroundColor(android.graphics.Color.BLACK) }
    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w,h,oldw,oldh)
        reset()
    }
    fun reset() {
        val d=drawable ?: return
        if(width<=0 || height<=0 || d.intrinsicWidth<=0 || d.intrinsicHeight<=0) return
        zoom=1f
        transform.setRectToRect(RectF(0f,0f,d.intrinsicWidth.toFloat(),d.intrinsicHeight.toFloat()),
            RectF(0f,0f,width.toFloat(),height.toFloat()),Matrix.ScaleToFit.CENTER)
        imageMatrix=transform
    }
    fun zoomBy(factor: Float, x: Float=width/2f, y: Float=height/2f) {
        val next=(zoom*factor).coerceIn(1f,4f)
        transform.postScale(next/zoom,next/zoom,x,y)
        zoom=next
        clamp()
    }
    private fun clamp() {
        val d=drawable ?: return
        val rect=RectF(0f,0f,d.intrinsicWidth.toFloat(),d.intrinsicHeight.toFloat())
        transform.mapRect(rect)
        val dx=if(rect.width()<=width) width/2f-rect.centerX()
               else if(rect.left>0) -rect.left else if(rect.right<width) width-rect.right else 0f
        val dy=if(rect.height()<=height) height/2f-rect.centerY()
               else if(rect.top>0) -rect.top else if(rect.bottom<height) height-rect.bottom else 0f
        transform.postTranslate(dx,dy)
        imageMatrix=transform
    }
    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
    override fun onTouchEvent(event: MotionEvent): Boolean {
        scale.onTouchEvent(event)
        tap.onTouchEvent(event)
        when(event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_POINTER_UP -> { lastX=event.x; lastY=event.y }
            MotionEvent.ACTION_MOVE -> {
                if(!scale.isInProgress && event.pointerCount==1 && zoom>1f) {
                    transform.postTranslate(event.x-lastX,event.y-lastY)
                    clamp()
                }
                lastX=event.x; lastY=event.y
            }
        }
        return true
    }
}
