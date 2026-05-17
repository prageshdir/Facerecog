import { useEffect, useRef, useCallback } from 'react'

/**
 * Canvas overlay component that draws bounding boxes with labels and confidence scores.
 * @param {Object} props
 * @param {Array} props.detections - Array of detection objects with bbox, label, confidence
 * @param {number} props.width - Canvas width
 * @param {number} props.height - Canvas height
 * @param {boolean} props.visible - Whether overlay is visible
 */
export function BoundingBoxOverlay({ detections = [], width = 640, height = 480, visible = true }) {
  const canvasRef = useRef(null)

  const drawBoxes = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    if (!visible || !detections.length) return

    detections.forEach((det) => {
      const { bbox, label, confidence, status } = det
      if (!bbox) return

      const [x, y, w, h] = Array.isArray(bbox)
        ? bbox
        : [bbox.x, bbox.y, bbox.width, bbox.height]

      // Determine color based on status/confidence
      let color = '#3b82f6' // default blue
      if (status === 'identified' || confidence >= 0.85) {
        color = '#22c55e' // green
      } else if (status === 'low_confidence' || (confidence >= 0.45 && confidence < 0.65)) {
        color = '#f97316' // orange
      } else if (status === 'unknown' || confidence < 0.45) {
        color = '#ef4444' // red
      } else if (confidence >= 0.65) {
        color = '#f59e0b' // yellow
      }

      const hexAlpha = '99' // ~60% opacity
      const glowColor = color + hexAlpha

      // Draw bounding box
      ctx.save()

      // Glow effect
      ctx.shadowColor = color
      ctx.shadowBlur = 8

      // Box stroke
      ctx.strokeStyle = color
      ctx.lineWidth = 2
      ctx.strokeRect(x, y, w, h)

      // Corner decorations
      const cornerLen = 12
      ctx.lineWidth = 3
      ctx.strokeStyle = color

      // Top-left corner
      ctx.beginPath()
      ctx.moveTo(x, y + cornerLen)
      ctx.lineTo(x, y)
      ctx.lineTo(x + cornerLen, y)
      ctx.stroke()

      // Top-right corner
      ctx.beginPath()
      ctx.moveTo(x + w - cornerLen, y)
      ctx.lineTo(x + w, y)
      ctx.lineTo(x + w, y + cornerLen)
      ctx.stroke()

      // Bottom-left corner
      ctx.beginPath()
      ctx.moveTo(x, y + h - cornerLen)
      ctx.lineTo(x, y + h)
      ctx.lineTo(x + cornerLen, y + h)
      ctx.stroke()

      // Bottom-right corner
      ctx.beginPath()
      ctx.moveTo(x + w - cornerLen, y + h)
      ctx.lineTo(x + w, y + h)
      ctx.lineTo(x + w, y + h - cornerLen)
      ctx.stroke()

      ctx.restore()

      // Label background
      const labelText = label || 'Unknown'
      const confText = confidence !== null && confidence !== undefined
        ? ` ${(confidence * 100).toFixed(1)}%`
        : ''
      const fullText = labelText + confText

      ctx.save()
      ctx.font = 'bold 12px Inter, system-ui, sans-serif'
      const textWidth = ctx.measureText(fullText).width
      const labelH = 20
      const labelY = y > labelH + 4 ? y - labelH - 2 : y + h + 2

      // Label box background
      ctx.fillStyle = color
      ctx.globalAlpha = 0.9
      ctx.beginPath()
      ctx.roundRect
        ? ctx.roundRect(x, labelY, textWidth + 10, labelH, 3)
        : (() => { ctx.rect(x, labelY, textWidth + 10, labelH) })()
      ctx.fill()
      ctx.globalAlpha = 1

      // Label text
      ctx.fillStyle = '#ffffff'
      ctx.fillText(fullText, x + 5, labelY + 14)
      ctx.restore()

      // Semi-transparent fill inside box
      ctx.save()
      ctx.fillStyle = glowColor
      ctx.globalAlpha = 0.05
      ctx.fillRect(x + 2, y + 2, w - 4, h - 4)
      ctx.restore()
    })
  }, [detections, visible])

  useEffect(() => {
    drawBoxes()
  }, [drawBoxes])

  useEffect(() => {
    const canvas = canvasRef.current
    if (canvas) {
      canvas.width = width
      canvas.height = height
      drawBoxes()
    }
  }, [width, height, drawBoxes])

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className="absolute inset-0 w-full h-full pointer-events-none"
      style={{ mixBlendMode: 'normal' }}
    />
  )
}

export default BoundingBoxOverlay
