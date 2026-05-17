import { clsx } from 'clsx'

const VARIANT_STYLES = {
  success: 'bg-success-500/20 text-success-400 border-success-500/30',
  warning: 'bg-warning-500/20 text-warning-400 border-warning-500/30',
  danger:  'bg-danger-500/20 text-danger-400 border-danger-500/30',
  info:    'bg-primary-500/20 text-primary-400 border-primary-500/30',
  accent:  'bg-accent-500/20 text-accent-400 border-accent-500/30',
  unknown: 'bg-slate-500/20 text-slate-400 border-slate-500/30',
  critical:'bg-red-600/30 text-red-300 border-red-500/50',
  high:    'bg-orange-500/20 text-orange-400 border-orange-500/30',
  medium:  'bg-yellow-500/20 text-yellow-400 border-yellow-500/30',
  low:     'bg-cyan-500/20 text-cyan-400 border-cyan-500/30',
  active:  'bg-success-500/20 text-success-400 border-success-500/30',
  resolved:'bg-slate-500/20 text-slate-400 border-slate-500/30',
  identified: 'bg-success-500/20 text-success-400 border-success-500/30',
  face:    'bg-blue-500/20 text-blue-400 border-blue-500/30',
  gait:    'bg-purple-500/20 text-purple-400 border-purple-500/30',
  fusion:  'bg-cyan-500/20 text-cyan-400 border-cyan-500/30',
  running: 'bg-primary-500/20 text-primary-400 border-primary-500/30',
  idle:    'bg-slate-500/20 text-slate-400 border-slate-500/30',
  completed:'bg-success-500/20 text-success-400 border-success-500/30',
  failed:  'bg-danger-500/20 text-danger-400 border-danger-500/30',
  online:  'bg-success-500/20 text-success-400 border-success-500/30',
  offline: 'bg-danger-500/20 text-danger-400 border-danger-500/30',
}

const SIZE_STYLES = {
  sm: 'text-2xs px-1.5 py-0.5',
  md: 'text-xs px-2 py-1',
  lg: 'text-sm px-3 py-1',
}

export function Badge({
  children,
  variant = 'info',
  size = 'md',
  dot = false,
  className,
  ...props
}) {
  const variantClass = VARIANT_STYLES[variant] || VARIANT_STYLES.unknown
  const sizeClass = SIZE_STYLES[size] || SIZE_STYLES.md

  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 font-medium rounded-full border',
        variantClass,
        sizeClass,
        className
      )}
      {...props}
    >
      {dot && (
        <span
          className={clsx(
            'inline-block w-1.5 h-1.5 rounded-full',
            variant === 'success' || variant === 'active' || variant === 'identified' || variant === 'online'
              ? 'bg-success-400'
              : variant === 'warning' || variant === 'medium'
              ? 'bg-warning-400'
              : variant === 'danger' || variant === 'critical' || variant === 'failed' || variant === 'offline'
              ? 'bg-danger-400'
              : 'bg-current'
          )}
        />
      )}
      {children}
    </span>
  )
}

export function StatusBadge({ status, ...props }) {
  const variantMap = {
    identified: 'identified',
    unknown: 'unknown',
    low_confidence: 'warning',
    active: 'active',
    resolved: 'resolved',
    acknowledged: 'info',
    online: 'online',
    offline: 'offline',
    running: 'running',
    idle: 'idle',
    completed: 'completed',
    failed: 'failed',
  }

  const labelMap = {
    identified: 'Identified',
    unknown: 'Unknown',
    low_confidence: 'Low Conf.',
    active: 'Active',
    resolved: 'Resolved',
    acknowledged: 'Acknowledged',
    online: 'Online',
    offline: 'Offline',
    running: 'Running',
    idle: 'Idle',
    completed: 'Completed',
    failed: 'Failed',
  }

  return (
    <Badge variant={variantMap[status] || 'unknown'} dot {...props}>
      {labelMap[status] || status}
    </Badge>
  )
}

export function SeverityBadge({ severity, ...props }) {
  return (
    <Badge variant={severity} dot {...props}>
      {severity?.charAt(0).toUpperCase() + severity?.slice(1) || 'Unknown'}
    </Badge>
  )
}

export default Badge
