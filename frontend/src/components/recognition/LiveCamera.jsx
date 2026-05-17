import { useRef, useCallback, useEffect, useState } from 'react'
import Webcam from 'react-webcam'
import { Camera, CameraOff, Settings, Maximize2, Activity, Download } from 'lucide-react'
import { clsx } from 'clsx'
import BoundingBoxOverlay from './BoundingBoxOverlay.jsx'
import { RESOLUTION_OPTIONS } from '../../utils/constants.js'

const DEFAULT_FPS = 15
const FRAME_INTERVAL_MS = Math.floor(1000 / DEFAULT_FPS)

export function LiveCamera({
  cameraId = 'CAM-001',
  onFrame,
  onSnapshot,
  detections = [],
  isRecording = false,
  showOverlay = true,
  className,
}) {
  const webcamRef = useRef(null)
  const canvasRef = useRef(null)
  const frameTimerRef = useRef(null)
  const fpsCounterRef = useRef([])

  const [isActive, setIsActive] = useState(false)
  const [hasPermission, setHasPermission] = useState(null)
  const [fps, setFps] = useState(0)
  const [selectedResolution, setSelectedResolution] = useState(RESOLUTION_OPTIONS[1]) // 720p
  const [showSettings, setShowSettings] = useState(false)
  const [targetFps, setTargetFps] = useState(DEFAULT_FPS)
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 })
  const [frameCount, setFrameCount] = useState(0)
  const [errorMsg, setErrorMsg] = useState(null)

  const videoConstraints = {
    width: selectedResolution.width,
    height: selectedResolution.height,
    facingMode: 'user',
    frameRate: { ideal: targetFps, max: 30 },
  }

  const captureAndSend = useCallback(() => {
    if (!webcamRef.current || !isActive) return
    const imageSrc = webcamRef.current.getScreenshot({
      width: selectedResolution.width,
      height: selectedResolution.height,
    })
    if (!imageSrc) return

    // Strip base64 header
    const base64 = imageSrc.replace(/^data:image\/\w+;base64,/, '')

    if (onFrame) {
      onFrame(base64, cameraId)
    }

    // Track FPS
    const now = Date.now()
    fpsCounterRef.current = [...fpsCounterRef.current, now].filter(
      (t) => now - t < 1000
    )
    setFps(fpsCounterRef.current.length)
    setFrameCount((c) => c + 1)
  }, [isActive, onFrame, cameraId, selectedResolution])

  // Start/stop frame capture loop
  useEffect(() => {
    if (isActive) {
      const interval = Math.floor(1000 / targetFps)
      frameTimerRef.current = setInterval(captureAndSend, interval)
    } else {
      if (frameTimerRef.current) {
        clearInterval(frameTimerRef.current)
        frameTimerRef.current = null
      }
      setFps(0)
    }
    return () => {
      if (frameTimerRef.current) clearInterval(frameTimerRef.current)
    }
  }, [isActive, captureAndSend, targetFps])

  const handleUserMedia = useCallback((stream) => {
    setHasPermission(true)
    setErrorMsg(null)
    const track = stream.getVideoTracks()[0]
    if (track) {
      const settings = track.getSettings()
      setDimensions({ width: settings.width || 1280, height: settings.height || 720 })
    }
  }, [])

  const handleUserMediaError = useCallback((error) => {
    setHasPermission(false)
    setErrorMsg(error.message || 'Camera access denied')
    setIsActive(false)
  }, [])

  const takeSnapshot = useCallback(() => {
    if (!webcamRef.current) return
    const imageSrc = webcamRef.current.getScreenshot()
    if (imageSrc && onSnapshot) {
      onSnapshot(imageSrc, cameraId)
    }
    // Download snapshot
    const link = document.createElement('a')
    link.href = imageSrc
    link.download = `snapshot-${cameraId}-${Date.now()}.jpg`
    link.click()
  }, [onSnapshot, cameraId])

  const toggleCamera = () => {
    setIsActive((prev) => !prev)
  }

  return (
    <div className={clsx('relative flex flex-col bg-slate-900 rounded-xl overflow-hidden', className)}>
      {/* Camera view */}
      <div className="relative flex-1 bg-black min-h-[300px]">
        {hasPermission === false ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-slate-500">
            <CameraOff size={40} />
            <p className="text-sm font-medium">Camera Access Denied</p>
            {errorMsg && <p className="text-xs text-slate-600 max-w-xs text-center">{errorMsg}</p>}
          </div>
        ) : (
          <>
            <Webcam
              ref={webcamRef}
              audio={false}
              screenshotFormat="image/jpeg"
              screenshotQuality={0.85}
              videoConstraints={videoConstraints}
              onUserMedia={handleUserMedia}
              onUserMediaError={handleUserMediaError}
              className="w-full h-full object-cover"
              mirrored={false}
            />

            {/* Bounding box overlay */}
            {showOverlay && isActive && (
              <BoundingBoxOverlay
                detections={detections}
                width={dimensions.width || selectedResolution.width}
                height={dimensions.height || selectedResolution.height}
                visible={showOverlay}
              />
            )}

            {/* Scanning grid overlay */}
            {isActive && (
              <div className="absolute inset-0 camera-grid-overlay pointer-events-none" />
            )}

            {/* Inactive overlay */}
            {!isActive && (
              <div className="absolute inset-0 bg-black/60 flex flex-col items-center justify-center gap-3">
                <div className="p-4 rounded-full bg-slate-800/80 border border-slate-700">
                  <Camera size={32} className="text-slate-400" />
                </div>
                <p className="text-sm text-slate-400 font-medium">Camera Paused</p>
                <button
                  onClick={toggleCamera}
                  className="px-4 py-2 text-sm font-medium bg-primary-600 hover:bg-primary-500 text-white rounded-lg transition-colors"
                >
                  Start Camera
                </button>
              </div>
            )}

            {/* Recording indicator */}
            {isRecording && isActive && (
              <div className="absolute top-3 left-3 flex items-center gap-1.5 bg-danger-600/90 backdrop-blur-sm px-2 py-1 rounded-lg">
                <div className="w-2 h-2 rounded-full bg-white live-indicator" />
                <span className="text-xs font-bold text-white">REC</span>
              </div>
            )}

            {/* LIVE badge */}
            {isActive && !isRecording && (
              <div className="absolute top-3 left-3 flex items-center gap-1.5 bg-primary-600/80 backdrop-blur-sm px-2 py-1 rounded-lg">
                <div className="w-1.5 h-1.5 rounded-full bg-white live-indicator" />
                <span className="text-2xs font-bold text-white uppercase tracking-wider">Live</span>
              </div>
            )}

            {/* FPS counter */}
            {isActive && (
              <div className="absolute top-3 right-3 bg-black/60 backdrop-blur-sm px-2 py-1 rounded-lg">
                <div className="flex items-center gap-1">
                  <Activity size={10} className="text-accent-400" />
                  <span className="text-2xs font-mono text-accent-400">{fps} fps</span>
                </div>
              </div>
            )}

            {/* Camera ID badge */}
            <div className="absolute bottom-3 left-3 bg-black/60 backdrop-blur-sm px-2 py-1 rounded-lg">
              <span className="text-2xs font-mono text-slate-300">{cameraId}</span>
            </div>

            {/* Resolution badge */}
            {isActive && (
              <div className="absolute bottom-3 right-3 bg-black/60 backdrop-blur-sm px-2 py-1 rounded-lg">
                <span className="text-2xs font-mono text-slate-400">
                  {dimensions.width || selectedResolution.width}×{dimensions.height || selectedResolution.height}
                </span>
              </div>
            )}
          </>
        )}
      </div>

      {/* Controls bar */}
      <div className="flex items-center justify-between px-4 py-3 bg-slate-800/80 border-t border-slate-700/50">
        {/* Left controls */}
        <div className="flex items-center gap-2">
          {/* Toggle camera */}
          <button
            onClick={toggleCamera}
            className={clsx(
              'flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg transition-all',
              isActive
                ? 'bg-danger-600/20 text-danger-400 hover:bg-danger-600/30 border border-danger-600/30'
                : 'bg-primary-600/20 text-primary-400 hover:bg-primary-600/30 border border-primary-600/30'
            )}
          >
            {isActive ? <CameraOff size={13} /> : <Camera size={13} />}
            {isActive ? 'Stop' : 'Start'}
          </button>

          {/* Snapshot */}
          {isActive && (
            <button
              onClick={takeSnapshot}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-700 text-slate-300 hover:bg-slate-600 hover:text-white border border-slate-600 transition-all"
            >
              <Download size={13} />
              Snapshot
            </button>
          )}
        </div>

        {/* Center - FPS */}
        {isActive && (
          <div className="flex items-center gap-3">
            <div className="text-xs text-slate-500">
              Frames: <span className="text-slate-300 font-mono">{frameCount.toLocaleString()}</span>
            </div>
          </div>
        )}

        {/* Right controls - Settings */}
        <div className="flex items-center gap-2">
          {/* Resolution selector */}
          <select
            value={selectedResolution.label}
            onChange={(e) => {
              const res = RESOLUTION_OPTIONS.find((r) => r.label === e.target.value)
              if (res) setSelectedResolution(res)
            }}
            className="text-xs bg-slate-700 border border-slate-600 text-slate-300 rounded px-2 py-1 focus:outline-none focus:border-primary-500"
          >
            {RESOLUTION_OPTIONS.map((r) => (
              <option key={r.label} value={r.label}>{r.label}</option>
            ))}
          </select>

          {/* FPS selector */}
          <select
            value={targetFps}
            onChange={(e) => setTargetFps(Number(e.target.value))}
            className="text-xs bg-slate-700 border border-slate-600 text-slate-300 rounded px-2 py-1 focus:outline-none focus:border-primary-500"
          >
            {[5, 10, 15, 20, 25, 30].map((f) => (
              <option key={f} value={f}>{f} FPS</option>
            ))}
          </select>

          <button
            onClick={toggleCamera}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-700 transition-colors"
          >
            <Maximize2 size={14} />
          </button>
        </div>
      </div>
    </div>
  )
}

export default LiveCamera
