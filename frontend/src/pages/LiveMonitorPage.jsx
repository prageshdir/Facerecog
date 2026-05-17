import { useState, useEffect, useCallback, useRef } from 'react'
import { Camera, Wifi, WifiOff, AlertTriangle, Activity, RefreshCw, User } from 'lucide-react'
import { LiveCamera } from '../components/recognition/LiveCamera'
import { Badge, StatusBadge, SeverityBadge } from '../components/ui/Badge'
import { formatRelativeTime, formatConfidence } from '../utils/formatters'
import { CAMERA_IDS } from '../utils/constants'
import useWebSocket from '../hooks/useWebSocket'
import useAlertStore from '../store/alertStore'

const MAX_RESULTS = 30
const MAX_ALERTS = 10

function RecognitionItem({ item }) {
  const isIdentified = !!(item.person_name || item.person_id)
  const confidence = item.fusion_confidence ?? item.face_confidence ?? item.gait_confidence ?? 0

  return (
    <div className="flex items-center gap-3 py-2.5 border-b border-slate-700/30 last:border-0 animate-fade-in">
      {/* Avatar */}
      <div className={`w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0 text-sm font-bold ${
        isIdentified ? 'bg-green-500/20 text-green-400' : 'bg-slate-700 text-slate-400'
      }`}>
        {isIdentified
          ? (item.person_name ? item.person_name.charAt(0).toUpperCase() : <User size={16} />)
          : '?'
        }
      </div>

      {/* Info */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-1.5">
          <span className="text-sm font-medium text-white truncate">
            {item.person_name || 'Unknown'}
          </span>
          <StatusBadge status={isIdentified ? 'identified' : 'unknown'} size="sm" />
        </div>
        <div className="flex items-center gap-2 mt-0.5">
          <span className="text-xs text-slate-500 font-mono">{item.camera_id || '—'}</span>
          <span className="text-slate-700">·</span>
          <span className="text-xs text-slate-500">{formatRelativeTime(item.timestamp)}</span>
        </div>
      </div>

      {/* Confidence */}
      <div className="text-right flex-shrink-0">
        <span className={`text-sm font-bold tabular-nums ${
          confidence >= 0.85 ? 'text-green-400' :
          confidence >= 0.65 ? 'text-amber-400' :
          'text-red-400'
        }`}>
          {formatConfidence(confidence)}
        </span>
        <p className="text-xs text-slate-600 capitalize">{item.recognition_type || 'fusion'}</p>
      </div>
    </div>
  )
}

function LiveAlertItem({ alert }) {
  const colors = {
    critical: 'border-red-500 bg-red-500/5',
    high: 'border-orange-500 bg-orange-500/5',
    medium: 'border-amber-500 bg-amber-500/5',
    low: 'border-cyan-500 bg-cyan-500/5',
  }
  return (
    <div className={`flex items-start gap-2.5 p-2.5 rounded-lg border-l-2 ${colors[alert.severity] || 'border-slate-600 bg-slate-800/40'} mb-2 animate-fade-in`}>
      <AlertTriangle size={13} className="text-orange-400 flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-semibold text-slate-200 truncate">
            {alert.alert_type_label || alert.alert_type || 'Alert'}
          </span>
          <SeverityBadge severity={alert.severity} size="sm" />
        </div>
        {alert.description && (
          <p className="text-xs text-slate-500 mt-0.5 line-clamp-1">{alert.description}</p>
        )}
      </div>
    </div>
  )
}

export default function LiveMonitorPage() {
  const [selectedCamera, setSelectedCamera] = useState('CAM-001')
  const [liveResults, setLiveResults] = useState([])
  const [liveAlerts, setLiveAlerts] = useState([])
  const [fps, setFps] = useState(0)
  const fpsRef = useRef([])
  const { isConnected, subscribe, sendFrame } = useWebSocket({ autoConnect: true })
  const addStoreAlert = useAlertStore((s) => s.addAlert)

  // Subscribe to recognition events
  useEffect(() => {
    const unsubRecognition = subscribe('recognition', (data) => {
      setLiveResults((prev) => {
        const next = [
          { ...data, timestamp: data.timestamp || new Date().toISOString() },
          ...prev,
        ].slice(0, MAX_RESULTS)
        return next
      })
      // Track FPS
      const now = Date.now()
      fpsRef.current = [...fpsRef.current, now].filter((t) => now - t < 1000)
      setFps(fpsRef.current.length)
    })

    const unsubAlert = subscribe('alert', (data) => {
      const alert = { ...data, timestamp: data.timestamp || new Date().toISOString() }
      setLiveAlerts((prev) => [alert, ...prev].slice(0, MAX_ALERTS))
      addStoreAlert(alert)
    })

    const unsubFrameResult = subscribe('frameResult', (data) => {
      if (data.recognition) {
        setLiveResults((prev) =>
          [{ ...data.recognition, timestamp: new Date().toISOString() }, ...prev].slice(0, MAX_RESULTS)
        )
      }
    })

    return () => {
      unsubRecognition?.()
      unsubAlert?.()
      unsubFrameResult?.()
    }
  }, [subscribe, addStoreAlert])

  const handleFrame = useCallback((base64, cameraId) => {
    sendFrame(base64, cameraId)
  }, [sendFrame])

  const clearResults = () => {
    setLiveResults([])
    setLiveAlerts([])
  }

  const cameraOptions = CAMERA_IDS.slice(0, 2)

  return (
    <div className="space-y-4">
      {/* Top bar */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          {/* Camera selector */}
          <div className="flex items-center gap-2 bg-slate-800/60 border border-slate-700/60 rounded-lg p-1">
            {cameraOptions.map((cam) => (
              <button
                key={cam}
                onClick={() => setSelectedCamera(cam)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-all ${
                  selectedCamera === cam
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-400 hover:text-white hover:bg-slate-700/60'
                }`}
              >
                {cam}
              </button>
            ))}
          </div>
          {/* FPS badge */}
          <div className="flex items-center gap-1.5 px-2.5 py-1.5 bg-slate-800/60 border border-slate-700/60 rounded-lg">
            <Activity size={12} className="text-cyan-400" />
            <span className="text-xs font-mono text-cyan-400">{fps} fps</span>
          </div>
        </div>

        {/* Connection status */}
        <div className="flex items-center gap-2">
          <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium ${
            isConnected
              ? 'bg-green-500/10 border-green-500/20 text-green-400'
              : 'bg-slate-700/50 border-slate-600/50 text-slate-400'
          }`}>
            {isConnected ? <Wifi size={13} /> : <WifiOff size={13} />}
            {isConnected ? 'Live' : 'Offline'}
          </div>
          <button
            onClick={clearResults}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700/60 text-xs text-slate-400 hover:text-white hover:bg-slate-700/50 transition-all"
          >
            <RefreshCw size={13} />
            Clear
          </button>
        </div>
      </div>

      {/* Main content */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Camera Feed - takes 2 cols */}
        <div className="xl:col-span-2">
          <LiveCamera
            cameraId={selectedCamera}
            onFrame={handleFrame}
            className="w-full min-h-[400px] xl:min-h-[500px]"
          />
        </div>

        {/* Right panel */}
        <div className="flex flex-col gap-4">
          {/* Live Recognitions */}
          <div className="flex-1 bg-slate-800/60 border border-slate-700/60 rounded-xl p-4 min-h-[300px]">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-white">Live Recognitions</h3>
              <span className="text-xs text-slate-500">{liveResults.length} results</span>
            </div>

            {!isConnected && (
              <div className="flex flex-col items-center justify-center py-6 text-slate-600">
                <WifiOff size={20} className="mb-2 opacity-40" />
                <p className="text-xs">WebSocket disconnected</p>
              </div>
            )}

            {isConnected && liveResults.length === 0 && (
              <div className="flex flex-col items-center justify-center py-6 text-slate-600">
                <div className="w-2 h-2 rounded-full bg-green-400 animate-pulse mb-2" />
                <p className="text-xs">Waiting for recognitions...</p>
              </div>
            )}

            <div className="max-h-[280px] overflow-y-auto space-y-0 pr-1">
              {liveResults.map((item, idx) => (
                <RecognitionItem key={`${item.id || idx}-${item.timestamp}`} item={item} />
              ))}
            </div>
          </div>

          {/* Live Alerts */}
          <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-white">Live Alerts</h3>
              {liveAlerts.length > 0 && (
                <span className="text-xs font-medium text-red-400">{liveAlerts.length} active</span>
              )}
            </div>

            {liveAlerts.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-4 text-slate-600">
                <div className="w-2 h-2 rounded-full bg-green-400 animate-pulse mb-2" />
                <p className="text-xs">No active alerts</p>
              </div>
            ) : (
              <div className="max-h-[180px] overflow-y-auto pr-1">
                {liveAlerts.map((alert, idx) => (
                  <LiveAlertItem key={`${alert.id || idx}`} alert={alert} />
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
