import { useState, useEffect, useCallback, useRef } from 'react'
import useWebSocket from './useWebSocket.js'

const MAX_RESULTS = 50

/**
 * Custom hook for managing real-time recognition results.
 */
export function useRecognition() {
  const [results, setResults] = useState([])
  const [latestResult, setLatestResult] = useState(null)
  const [isProcessing, setIsProcessing] = useState(false)
  const [fps, setFps] = useState(0)
  const frameTimestamps = useRef([])

  const { isConnected, subscribe, sendFrame } = useWebSocket({ autoConnect: true })

  useEffect(() => {
    const unsubscribe = subscribe('recognition', (data) => {
      const result = {
        id: data.id || `rec-${Date.now()}`,
        timestamp: data.timestamp || new Date().toISOString(),
        person_id: data.person_id,
        person_name: data.person_name || 'Unknown',
        face_confidence: data.face_confidence ?? null,
        gait_confidence: data.gait_confidence ?? null,
        fusion_confidence: data.fusion_confidence ?? null,
        status: data.status || (data.person_id ? 'identified' : 'unknown'),
        camera_id: data.camera_id || 'CAM-001',
        bounding_boxes: data.bounding_boxes || [],
        frame_image: data.frame_image || null,
        recognition_type: data.recognition_type || 'fusion',
      }

      setLatestResult(result)
      setResults((prev) => [result, ...prev].slice(0, MAX_RESULTS))
      setIsProcessing(false)

      // Track FPS
      const now = Date.now()
      frameTimestamps.current = [...frameTimestamps.current, now].filter(
        (t) => now - t < 1000
      )
      setFps(frameTimestamps.current.length)
    })

    return unsubscribe
  }, [subscribe])

  const submitFrame = useCallback(
    (base64Frame, cameraId = 'CAM-001') => {
      if (!isConnected) return false
      setIsProcessing(true)
      return sendFrame(base64Frame, cameraId)
    },
    [isConnected, sendFrame]
  )

  const clearResults = useCallback(() => {
    setResults([])
    setLatestResult(null)
  }, [])

  const getRecentResults = useCallback(
    (limit = 10) => results.slice(0, limit),
    [results]
  )

  return {
    results,
    latestResult,
    isProcessing,
    fps,
    isConnected,
    submitFrame,
    clearResults,
    getRecentResults,
  }
}

export default useRecognition
