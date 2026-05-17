import { useEffect, useRef, useState, useCallback } from 'react'
import wsService from '../services/websocket.js'
import useAuthStore from '../store/authStore.js'

/**
 * Custom hook for managing WebSocket connection with auto-reconnect.
 * @param {Object} options
 * @param {boolean} options.autoConnect - Whether to connect on mount
 * @param {string} options.url - WebSocket URL override
 */
export function useWebSocket(options = {}) {
  const { autoConnect = true, url } = options
  const { token } = useAuthStore()
  const [isConnected, setIsConnected] = useState(wsService.isConnected())
  const [connectionState, setConnectionState] = useState(wsService.getState())
  const [error, setError] = useState(null)
  const cleanupFns = useRef([])

  const connect = useCallback(() => {
    const wsUrl = url || `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/ws/recognition`
    wsService.connect(wsUrl, token)
  }, [url, token])

  const disconnect = useCallback(() => {
    wsService.disconnect()
  }, [])

  const send = useCallback((data) => {
    return wsService.send(data)
  }, [])

  const sendFrame = useCallback((base64, cameraId) => {
    return wsService.sendFrame(base64, cameraId)
  }, [])

  useEffect(() => {
    const unOpen = wsService.onOpen(() => {
      setIsConnected(true)
      setConnectionState('connected')
      setError(null)
    })

    const unClose = wsService.onClose(() => {
      setIsConnected(false)
      setConnectionState('closed')
    })

    const unError = wsService.onError((err) => {
      setError(err)
      setConnectionState('error')
    })

    cleanupFns.current.push(unOpen, unClose, unError)

    if (autoConnect && !wsService.isConnected()) {
      connect()
    }

    // Update initial state
    setIsConnected(wsService.isConnected())
    setConnectionState(wsService.getState())

    return () => {
      cleanupFns.current.forEach((fn) => fn && fn())
      cleanupFns.current = []
    }
  }, [autoConnect, connect])

  const subscribe = useCallback((event, handler) => {
    const methodMap = {
      message: 'onMessage',
      alert: 'onAlert',
      recognition: 'onRecognition',
      frameResult: 'onFrameResult',
      trainingProgress: 'onTrainingProgress',
      trainingLog: 'onTrainingLog',
      systemStatus: 'onSystemStatus',
    }

    const method = methodMap[event]
    if (!method || !wsService[method]) return () => {}

    const unsubscribe = wsService[method](handler)
    return unsubscribe || (() => wsService.off(event, handler))
  }, [])

  return {
    isConnected,
    connectionState,
    error,
    connect,
    disconnect,
    send,
    sendFrame,
    subscribe,
  }
}

export default useWebSocket
