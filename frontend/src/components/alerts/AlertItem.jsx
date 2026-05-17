import { AlertTriangle, AlertCircle, Info, Zap, Camera, CheckCircle, Clock, Shield } from 'lucide-react'
import { clsx } from 'clsx'
import { Badge, SeverityBadge } from '../ui/Badge.jsx'
import { formatRelativeTime, formatTimestamp } from '../../utils/formatters.js'
import { ALERT_TYPE_LABELS } from '../../utils/constants.js'

function getSeverityIcon(severity, size = 16) {
  const props = { size }
  switch (severity) {
    case 'critical': return <AlertCircle {...props} className="text-danger-400" />
    case 'high':     return <AlertTriangle {...props} className="text-orange-400" />
    case 'medium':   return <Zap {...props} className="text-warning-400" />
    case 'low':      return <Info {...props} className="text-accent-400" />
    default:         return <Info {...props} className="text-slate-400" />
  }
}

function getAlertTypeIcon(type, size = 14) {
  const props = { size }
  switch (type) {
    case 'camera_offline': return <Camera {...props} />
    case 'intrusion':      return <Shield {...props} />
    case 'system_error':   return <AlertCircle {...props} />
    default:               return <AlertTriangle {...props} />
  }
}

export function AlertItem({ alert, onResolve, compact = false }) {
  const {
    id,
    severity = 'medium',
    alert_type,
    alert_type_label,
    description,
    camera_id,
    timestamp,
    status = 'active',
    person_name,
    confidence,
  } = alert

  const isResolved = status === 'resolved'
  const typeLabel = alert_type_label || ALERT_TYPE_LABELS[alert_type] || alert_type

  const severityBorderMap = {
    critical: 'border-l-danger-500 bg-danger-500/5',
    high:     'border-l-orange-500 bg-orange-500/5',
    medium:   'border-l-warning-500 bg-warning-500/5',
    low:      'border-l-accent-500 bg-accent-500/5',
    info:     'border-l-primary-500 bg-primary-500/5',
  }

  if (compact) {
    return (
      <div className={clsx(
        'flex items-start gap-3 p-3 rounded-lg border-l-2 transition-all duration-150',
        isResolved ? 'opacity-50 border-l-slate-600 bg-slate-800/30' : severityBorderMap[severity] || severityBorderMap.medium
      )}>
        <div className="flex-shrink-0 mt-0.5">
          {getSeverityIcon(severity, 14)}
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-semibold text-slate-200">{typeLabel}</span>
            <SeverityBadge severity={severity} size="sm" />
          </div>
          {description && (
            <p className="text-xs text-slate-400 mt-0.5 line-clamp-1">{description}</p>
          )}
          <div className="flex items-center gap-3 mt-1">
            {camera_id && (
              <span className="text-2xs text-slate-500 flex items-center gap-0.5">
                <Camera size={9} /> {camera_id}
              </span>
            )}
            <span className="text-2xs text-slate-500 flex items-center gap-0.5">
              <Clock size={9} /> {formatRelativeTime(timestamp)}
            </span>
          </div>
        </div>
        {!isResolved && onResolve && (
          <button
            onClick={() => onResolve(id)}
            className="flex-shrink-0 p-1 rounded text-slate-500 hover:text-success-400 hover:bg-success-500/10 transition-colors"
            title="Resolve alert"
          >
            <CheckCircle size={14} />
          </button>
        )}
      </div>
    )
  }

  return (
    <div className={clsx(
      'bg-slate-800/60 border rounded-xl overflow-hidden transition-all duration-200',
      isResolved
        ? 'opacity-60 border-slate-700/40'
        : 'border-slate-700/60 hover:border-slate-600/80',
      !isResolved && 'border-l-4',
      !isResolved && (severity === 'critical' ? 'border-l-danger-500' :
                      severity === 'high' ? 'border-l-orange-500' :
                      severity === 'medium' ? 'border-l-warning-500' :
                      'border-l-accent-500')
    )}>
      <div className="p-4">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 mb-3">
          <div className="flex items-start gap-3">
            <div className={clsx(
              'p-2 rounded-lg flex-shrink-0 mt-0.5',
              severity === 'critical' ? 'bg-danger-500/15' :
              severity === 'high' ? 'bg-orange-500/15' :
              severity === 'medium' ? 'bg-warning-500/15' : 'bg-accent-500/15'
            )}>
              {getSeverityIcon(severity, 18)}
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-sm font-semibold text-white">{typeLabel}</span>
                <SeverityBadge severity={severity} size="sm" />
                {isResolved && (
                  <Badge variant="resolved" size="sm" dot>Resolved</Badge>
                )}
              </div>
              {description && (
                <p className="text-sm text-slate-400 mt-1 leading-relaxed">{description}</p>
              )}
              {person_name && (
                <p className="text-xs text-slate-500 mt-1">Person: <span className="text-slate-300">{person_name}</span></p>
              )}
              {confidence !== null && confidence !== undefined && (
                <p className="text-xs text-slate-500 mt-0.5">Confidence: <span className="text-slate-300">{(confidence * 100).toFixed(1)}%</span></p>
              )}
            </div>
          </div>

          {!isResolved && onResolve && (
            <button
              onClick={() => onResolve(id)}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-success-500/10 text-success-400 hover:bg-success-500/20 border border-success-500/20 transition-all flex-shrink-0"
            >
              <CheckCircle size={12} />
              Resolve
            </button>
          )}
        </div>

        {/* Footer metadata */}
        <div className="flex items-center gap-4 pt-3 border-t border-slate-700/50">
          {camera_id && (
            <div className="flex items-center gap-1.5 text-xs text-slate-500">
              <Camera size={11} />
              <span>{camera_id}</span>
            </div>
          )}
          <div className="flex items-center gap-1.5 text-xs text-slate-500">
            <Clock size={11} />
            <span title={formatTimestamp(timestamp)}>{formatRelativeTime(timestamp)}</span>
          </div>
          {alert_type && (
            <div className="flex items-center gap-1 text-xs text-slate-500 ml-auto">
              {getAlertTypeIcon(alert_type, 11)}
              <span className="font-mono">{alert_type}</span>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

export default AlertItem
