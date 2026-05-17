export const API_BASE_URL = '/api'
export const WS_URL = '/ws'

export const RECOGNITION_TYPES = {
  FACE: 'face',
  GAIT: 'gait',
  FUSION: 'fusion',
}

export const RECOGNITION_TYPE_LABELS = {
  face: 'Face',
  gait: 'Gait',
  fusion: 'Fusion',
}

export const ALERT_TYPES = {
  UNKNOWN_PERSON: 'unknown_person',
  LOW_CONFIDENCE: 'low_confidence',
  REPEATED_REJECTION: 'repeated_rejection',
  SYSTEM_ERROR: 'system_error',
  INTRUSION: 'intrusion',
  CAMERA_OFFLINE: 'camera_offline',
  MODEL_DRIFT: 'model_drift',
}

export const ALERT_TYPE_LABELS = {
  unknown_person: 'Unknown Person',
  low_confidence: 'Low Confidence',
  repeated_rejection: 'Repeated Rejection',
  system_error: 'System Error',
  intrusion: 'Intrusion Detected',
  camera_offline: 'Camera Offline',
  model_drift: 'Model Drift',
}

export const SEVERITY_LEVELS = {
  CRITICAL: 'critical',
  HIGH: 'high',
  MEDIUM: 'medium',
  LOW: 'low',
  INFO: 'info',
}

export const SEVERITY_LABELS = {
  critical: 'Critical',
  high: 'High',
  medium: 'Medium',
  low: 'Low',
  info: 'Info',
}

export const ALERT_STATUS = {
  ACTIVE: 'active',
  RESOLVED: 'resolved',
  ACKNOWLEDGED: 'acknowledged',
}

export const CAMERA_IDS = ['CAM-001', 'CAM-002', 'CAM-003', 'CAM-004']

export const RECOGNITION_STATUS = {
  IDENTIFIED: 'identified',
  UNKNOWN: 'unknown',
  LOW_CONFIDENCE: 'low_confidence',
}

export const RESOLUTION_OPTIONS = [
  { label: '480p', width: 640, height: 480 },
  { label: '720p', width: 1280, height: 720 },
  { label: '1080p', width: 1920, height: 1080 },
]

export const DEFAULT_THRESHOLDS = {
  face: 0.65,
  gait: 0.60,
  fusion: 0.70,
  faceWeight: 0.6,
  gaitWeight: 0.4,
}

export const TRAINING_STATUS = {
  IDLE: 'idle',
  RUNNING: 'running',
  COMPLETED: 'completed',
  FAILED: 'failed',
}

export const DEPARTMENTS = [
  'Engineering',
  'Security',
  'Administration',
  'HR',
  'Finance',
  'Operations',
  'IT',
  'Research',
  'Marketing',
  'Legal',
]

export const ROLES = [
  'Employee',
  'Manager',
  'Director',
  'Security Personnel',
  'Contractor',
  'Visitor',
  'Admin',
]

export const PAGE_SIZE_OPTIONS = [10, 25, 50, 100]
export const DEFAULT_PAGE_SIZE = 25

export const CHART_COLORS = {
  primary: '#3b82f6',
  accent: '#06b6d4',
  success: '#22c55e',
  warning: '#f59e0b',
  danger: '#ef4444',
  purple: '#a855f7',
  pink: '#ec4899',
  orange: '#f97316',
}

export const CONFIDENCE_THRESHOLDS = {
  HIGH: 0.85,
  MEDIUM: 0.65,
  LOW: 0.45,
}

export const WS_MESSAGE_TYPES = {
  RECOGNITION: 'recognition',
  ALERT: 'alert',
  TRAINING_PROGRESS: 'training_progress',
  TRAINING_LOG: 'training_log',
  SYSTEM_STATUS: 'system_status',
  FRAME_RESULT: 'frame_result',
  PING: 'ping',
  PONG: 'pong',
}
