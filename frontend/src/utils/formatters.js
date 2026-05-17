import { format, formatDistanceToNow, parseISO, isValid } from 'date-fns'

/**
 * Format a confidence score (0-1) to a percentage string
 * @param {number} score - Score between 0 and 1
 * @param {number} decimals - Number of decimal places
 * @returns {string} e.g. "87.3%"
 */
export function formatConfidence(score, decimals = 1) {
  if (score === null || score === undefined || isNaN(score)) return 'N/A'
  const pct = Math.min(100, Math.max(0, score * 100))
  return `${pct.toFixed(decimals)}%`
}

/**
 * Format a timestamp to human-readable string
 * @param {string|Date|number} ts - Timestamp
 * @param {string} fmt - Optional format string
 * @returns {string}
 */
export function formatTimestamp(ts, fmt = 'MMM d, yyyy HH:mm:ss') {
  if (!ts) return '—'
  try {
    const date = typeof ts === 'string' ? parseISO(ts) : new Date(ts)
    if (!isValid(date)) return '—'
    return format(date, fmt)
  } catch {
    return '—'
  }
}

/**
 * Format timestamp as relative time
 * @param {string|Date|number} ts
 * @returns {string} e.g. "2 minutes ago"
 */
export function formatRelativeTime(ts) {
  if (!ts) return '—'
  try {
    const date = typeof ts === 'string' ? parseISO(ts) : new Date(ts)
    if (!isValid(date)) return '—'
    return formatDistanceToNow(date, { addSuffix: true })
  } catch {
    return '—'
  }
}

/**
 * Format duration in milliseconds to human-readable string
 * @param {number} ms - Duration in milliseconds
 * @returns {string} e.g. "1.23s" or "2m 30s"
 */
export function formatDuration(ms) {
  if (ms === null || ms === undefined || isNaN(ms)) return '—'
  if (ms < 1000) return `${ms.toFixed(0)}ms`
  if (ms < 60000) return `${(ms / 1000).toFixed(2)}s`
  const mins = Math.floor(ms / 60000)
  const secs = Math.floor((ms % 60000) / 1000)
  return `${mins}m ${secs}s`
}

/**
 * Convert confidence score to a CSS color string
 * @param {number} score - Score between 0 and 1
 * @returns {string} CSS color
 */
export function confidenceToColor(score) {
  if (score === null || score === undefined || isNaN(score)) return '#64748b'
  if (score >= 0.85) return '#22c55e'  // success green
  if (score >= 0.65) return '#f59e0b'  // warning amber
  if (score >= 0.45) return '#f97316'  // orange
  return '#ef4444'                      // danger red
}

/**
 * Convert confidence score to Tailwind color class
 * @param {number} score
 * @returns {string} Tailwind class
 */
export function confidenceToTailwindColor(score) {
  if (score === null || score === undefined || isNaN(score)) return 'text-slate-400'
  if (score >= 0.85) return 'text-success-500'
  if (score >= 0.65) return 'text-warning-500'
  if (score >= 0.45) return 'text-orange-500'
  return 'text-danger-500'
}

/**
 * Convert severity string to CSS color
 * @param {string} severity
 * @returns {string} CSS color
 */
export function severityToColor(severity) {
  const map = {
    critical: '#ef4444',
    high: '#f97316',
    medium: '#f59e0b',
    low: '#06b6d4',
    info: '#3b82f6',
  }
  return map[severity?.toLowerCase()] || '#64748b'
}

/**
 * Convert severity to Tailwind bg + text classes
 * @param {string} severity
 * @returns {{ bg: string, text: string, border: string }}
 */
export function severityToTailwind(severity) {
  const map = {
    critical: { bg: 'bg-danger-500/20', text: 'text-danger-400', border: 'border-danger-500/50' },
    high:     { bg: 'bg-orange-500/20', text: 'text-orange-400', border: 'border-orange-500/50' },
    medium:   { bg: 'bg-warning-500/20', text: 'text-warning-400', border: 'border-warning-500/50' },
    low:      { bg: 'bg-accent-500/20', text: 'text-accent-400', border: 'border-accent-500/50' },
    info:     { bg: 'bg-primary-500/20', text: 'text-primary-400', border: 'border-primary-500/50' },
  }
  return map[severity?.toLowerCase()] || { bg: 'bg-slate-500/20', text: 'text-slate-400', border: 'border-slate-500/50' }
}

/**
 * Format file size in bytes to human-readable string
 * @param {number} bytes
 * @returns {string} e.g. "1.23 MB"
 */
export function formatFileSize(bytes) {
  if (!bytes || bytes === 0) return '0 B'
  const k = 1024
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB']
  const i = Math.floor(Math.log(bytes) / Math.log(k))
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(2))} ${sizes[i]}`
}

/**
 * Format a number with thousand separators
 * @param {number} num
 * @returns {string}
 */
export function formatNumber(num) {
  if (num === null || num === undefined) return '—'
  return new Intl.NumberFormat().format(num)
}

/**
 * Format uptime in seconds to human-readable string
 * @param {number} seconds
 * @returns {string} e.g. "2d 5h 30m"
 */
export function formatUptime(seconds) {
  if (!seconds) return '—'
  const days = Math.floor(seconds / 86400)
  const hours = Math.floor((seconds % 86400) / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)

  if (days > 0) return `${days}d ${hours}h ${minutes}m`
  if (hours > 0) return `${hours}h ${minutes}m`
  return `${minutes}m`
}

/**
 * Truncate a string with ellipsis
 * @param {string} str
 * @param {number} maxLen
 * @returns {string}
 */
export function truncate(str, maxLen = 30) {
  if (!str) return ''
  if (str.length <= maxLen) return str
  return str.substring(0, maxLen - 3) + '...'
}

/**
 * Format a percentage change with sign and arrow direction
 * @param {number} change - Percentage change (can be negative)
 * @returns {{ text: string, isPositive: boolean }}
 */
export function formatChange(change) {
  if (change === null || change === undefined || isNaN(change)) {
    return { text: '—', isPositive: null }
  }
  const abs = Math.abs(change)
  const text = `${change >= 0 ? '+' : '-'}${abs.toFixed(1)}%`
  return { text, isPositive: change >= 0 }
}

/**
 * Get initials from a name string
 * @param {string} name
 * @returns {string} e.g. "JD" from "John Doe"
 */
export function getInitials(name) {
  if (!name) return '?'
  return name
    .split(' ')
    .map(n => n[0])
    .join('')
    .toUpperCase()
    .substring(0, 2)
}
