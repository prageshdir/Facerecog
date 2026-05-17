import axios from 'axios'

const apiClient = axios.create({
  baseURL: '/api',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor: attach JWT token
apiClient.interceptors.request.use(
  (config) => {
    try {
      const stored = localStorage.getItem('facegait-auth')
      if (stored) {
        const parsed = JSON.parse(stored)
        const token = parsed?.state?.token
        if (token) {
          config.headers.Authorization = `Bearer ${token}`
        }
      }
    } catch {
      // ignore parse errors
    }
    return config
  },
  (error) => Promise.reject(error)
)

// Response interceptor: handle 401 -> logout
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401) {
      localStorage.removeItem('facegait-auth')
      if (!window.location.pathname.includes('/login')) {
        window.location.href = '/login'
      }
    }
    return Promise.reject(error)
  }
)

// ─── Auth ──────────────────────────────────────────────────────────────
export const login = (username, password) =>
  apiClient.post('/auth/login', { username, password })

export const register = (userData) =>
  apiClient.post('/auth/register', userData)

export const refreshToken = () =>
  apiClient.post('/auth/refresh')

export const getMe = () =>
  apiClient.get('/auth/me')

// ─── Persons ────────────────────────────────────────────────────────────
export const getPersons = (page = 1, limit = 25, search = '', department = '') =>
  apiClient.get('/persons', { params: { page, limit, search, department } })

export const getPerson = (id) =>
  apiClient.get(`/persons/${id}`)

export const addPerson = (formData) =>
  apiClient.post('/persons', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })

export const updatePerson = (id, data) => {
  if (data instanceof FormData) {
    return apiClient.put(`/persons/${id}`, data, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
  }
  return apiClient.put(`/persons/${id}`, data)
}

export const deletePerson = (id) =>
  apiClient.delete(`/persons/${id}`)

export const getPersonPhoto = (id) =>
  `${apiClient.defaults.baseURL}/persons/${id}/photo`

// ─── Recognition History ────────────────────────────────────────────────
export const getRecognitionHistory = (filters = {}) =>
  apiClient.get('/recognition/history', { params: filters })

export const getRecognitionDetail = (id) =>
  apiClient.get(`/recognition/history/${id}`)

export const exportCSV = (filters = {}) =>
  apiClient.get('/recognition/export', {
    params: filters,
    responseType: 'blob',
  })

// ─── Alerts ─────────────────────────────────────────────────────────────
export const getAlerts = (filters = {}) =>
  apiClient.get('/alerts', { params: filters })

export const getAlert = (id) =>
  apiClient.get(`/alerts/${id}`)

export const resolveAlert = (id, note = '') =>
  apiClient.post(`/alerts/${id}/resolve`, { note })

export const resolveAlertsBulk = (ids) =>
  apiClient.post('/alerts/bulk-resolve', { ids })

export const acknowledgeAlert = (id) =>
  apiClient.post(`/alerts/${id}/acknowledge`)

// ─── Analytics ──────────────────────────────────────────────────────────
export const getAnalyticsOverview = () =>
  apiClient.get('/analytics/overview')

export const getAnalyticsDaily = (days = 30) =>
  apiClient.get('/analytics/daily', { params: { days } })

export const getAnalyticsHourly = (date) =>
  apiClient.get('/analytics/hourly', { params: { date } })

export const getAnalyticsCameraPerf = () =>
  apiClient.get('/analytics/camera-performance')

export const getTopPersons = (limit = 10) =>
  apiClient.get('/analytics/top-persons', { params: { limit } })

export const getConfidenceDistribution = () =>
  apiClient.get('/analytics/confidence-distribution')

export const getCameraStats = () =>
  apiClient.get('/analytics/camera-stats')

// ─── Training ───────────────────────────────────────────────────────────
export const triggerFaceTraining = (params = {}) =>
  apiClient.post('/training/face/start', params)

export const triggerGaitTraining = (params = {}) =>
  apiClient.post('/training/gait/start', params)

export const stopTraining = (jobId) =>
  apiClient.post(`/training/${jobId}/stop`)

export const getTrainingStatus = (jobId) =>
  jobId
    ? apiClient.get(`/training/${jobId}/status`)
    : apiClient.get('/training/status')

export const getTrainingHistory = () =>
  apiClient.get('/training/history')

export const getModelVersions = () =>
  apiClient.get('/training/models')

export const activateModel = (modelId) =>
  apiClient.post(`/training/models/${modelId}/activate`)

export const uploadDataset = (formData, onUploadProgress) =>
  apiClient.post('/training/dataset/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress,
  })

export const getDatasetStats = () =>
  apiClient.get('/training/dataset/stats')

// ─── Settings ───────────────────────────────────────────────────────────
export const getSettings = () =>
  apiClient.get('/settings')

export const updateSettings = (settings) =>
  apiClient.put('/settings', settings)

export const getThresholds = () =>
  apiClient.get('/settings/thresholds')

export const updateThresholds = (thresholds) =>
  apiClient.put('/settings/thresholds', thresholds)

export const getCameras = () =>
  apiClient.get('/settings/cameras')

export const updateCamera = (id, data) =>
  apiClient.put(`/settings/cameras/${id}`, data)

export const getUsers = () =>
  apiClient.get('/settings/users')

export const updateUser = (id, data) =>
  apiClient.put(`/settings/users/${id}`, data)

export const deleteUser = (id) =>
  apiClient.delete(`/settings/users/${id}`)

export const getSystemInfo = () =>
  apiClient.get('/system/info')

export const getSystemStatus = () =>
  apiClient.get('/system/status')

export default apiClient
