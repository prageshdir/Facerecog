import { WS_MESSAGE_TYPES } from '../utils/constants.js'

class WebSocketService {
  constructor() {
    this.socket = null
    this.url = null
    this.token = null
    this.handlers = {
      message: [],
      alert: [],
      recognition: [],
      trainingProgress: [],
      trainingLog: [],
      systemStatus: [],
      frameResult: [],
      open: [],
      close: [],
      error: [],
    }
    this.reconnectAttempts = 0
    this.maxReconnectAttempts = 10
    this.reconnectDelay = 1000
    this.maxReconnectDelay = 30000
    this.reconnectTimer = null
    this.pingInterval = null
    this.isManualClose = false
    this.connected = false
  }

  connect(url, token) {
    this.url = url
    this.token = token
    this.isManualClose = false
    this._createConnection()
  }

  _createConnection() {
    if (this.socket) {
      this.socket.close()
    }

    const wsUrl = this.token
      ? `${this.url}?token=${encodeURIComponent(this.token)}`
      : this.url

    try {
      this.socket = new WebSocket(wsUrl)

      this.socket.onopen = (event) => {
        this.connected = true
        this.reconnectAttempts = 0
        this.reconnectDelay = 1000
        this._startPing()
        this._emit('open', event)
      }

      this.socket.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data)
          this._emit('message', data)
          this._routeMessage(data)
        } catch {
          // Not JSON, emit raw
          this._emit('message', event.data)
        }
      }

      this.socket.onclose = (event) => {
        this.connected = false
        this._stopPing()
        this._emit('close', event)

        if (!this.isManualClose) {
          this._scheduleReconnect()
        }
      }

      this.socket.onerror = (error) => {
        this._emit('error', error)
      }
    } catch (error) {
      this._emit('error', error)
      if (!this.isManualClose) {
        this._scheduleReconnect()
      }
    }
  }

  _routeMessage(data) {
    if (!data || !data.type) return

    switch (data.type) {
      case WS_MESSAGE_TYPES.RECOGNITION:
      case WS_MESSAGE_TYPES.FRAME_RESULT:
        this._emit('recognition', data.payload || data)
        this._emit('frameResult', data.payload || data)
        break
      case WS_MESSAGE_TYPES.ALERT:
        this._emit('alert', data.payload || data)
        break
      case WS_MESSAGE_TYPES.TRAINING_PROGRESS:
        this._emit('trainingProgress', data.payload || data)
        break
      case WS_MESSAGE_TYPES.TRAINING_LOG:
        this._emit('trainingLog', data.payload || data)
        break
      case WS_MESSAGE_TYPES.SYSTEM_STATUS:
        this._emit('systemStatus', data.payload || data)
        break
      case WS_MESSAGE_TYPES.PONG:
        // ping-pong keepalive, no action needed
        break
      default:
        break
    }
  }

  _scheduleReconnect() {
    if (this.reconnectAttempts >= this.maxReconnectAttempts) {
      console.warn('[WebSocket] Max reconnect attempts reached')
      return
    }

    clearTimeout(this.reconnectTimer)
    const delay = Math.min(
      this.reconnectDelay * Math.pow(2, this.reconnectAttempts),
      this.maxReconnectDelay
    )

    this.reconnectTimer = setTimeout(() => {
      this.reconnectAttempts++
      this._createConnection()
    }, delay)
  }

  _startPing() {
    this._stopPing()
    this.pingInterval = setInterval(() => {
      if (this.isConnected()) {
        this.send({ type: WS_MESSAGE_TYPES.PING, timestamp: Date.now() })
      }
    }, 30000)
  }

  _stopPing() {
    if (this.pingInterval) {
      clearInterval(this.pingInterval)
      this.pingInterval = null
    }
  }

  disconnect() {
    this.isManualClose = true
    this._stopPing()
    clearTimeout(this.reconnectTimer)

    if (this.socket) {
      this.socket.close(1000, 'Client disconnect')
      this.socket = null
    }
    this.connected = false
  }

  send(data) {
    if (!this.isConnected()) {
      console.warn('[WebSocket] Cannot send: not connected')
      return false
    }

    try {
      const message = typeof data === 'string' ? data : JSON.stringify(data)
      this.socket.send(message)
      return true
    } catch (error) {
      console.error('[WebSocket] Send error:', error)
      return false
    }
  }

  sendFrame(base64Frame, cameraId = 'CAM-001') {
    return this.send({
      type: 'frame',
      camera_id: cameraId,
      frame: base64Frame,
      timestamp: Date.now(),
    })
  }

  isConnected() {
    return this.socket?.readyState === WebSocket.OPEN
  }

  getState() {
    if (!this.socket) return 'disconnected'
    const states = ['connecting', 'connected', 'closing', 'closed']
    return states[this.socket.readyState] || 'unknown'
  }

  // ─── Event Handlers ──────────────────────────────────────────────────

  _emit(event, data) {
    const handlers = this.handlers[event] || []
    handlers.forEach((handler) => {
      try {
        handler(data)
      } catch (err) {
        console.error(`[WebSocket] Handler error for "${event}":`, err)
      }
    })
  }

  _addHandler(event, handler) {
    if (!this.handlers[event]) {
      this.handlers[event] = []
    }
    this.handlers[event].push(handler)
    return () => this._removeHandler(event, handler)
  }

  _removeHandler(event, handler) {
    if (this.handlers[event]) {
      this.handlers[event] = this.handlers[event].filter((h) => h !== handler)
    }
  }

  onMessage(handler)         { return this._addHandler('message', handler) }
  onAlert(handler)           { return this._addHandler('alert', handler) }
  onRecognition(handler)     { return this._addHandler('recognition', handler) }
  onFrameResult(handler)     { return this._addHandler('frameResult', handler) }
  onTrainingProgress(handler){ return this._addHandler('trainingProgress', handler) }
  onTrainingLog(handler)     { return this._addHandler('trainingLog', handler) }
  onSystemStatus(handler)    { return this._addHandler('systemStatus', handler) }
  onOpen(handler)            { return this._addHandler('open', handler) }
  onClose(handler)           { return this._addHandler('close', handler) }
  onError(handler)           { return this._addHandler('error', handler) }

  off(event, handler) {
    this._removeHandler(event, handler)
  }

  removeAllListeners(event) {
    if (event) {
      this.handlers[event] = []
    } else {
      Object.keys(this.handlers).forEach((key) => {
        this.handlers[key] = []
      })
    }
  }
}

// Singleton instance
const wsService = new WebSocketService()
export default wsService
