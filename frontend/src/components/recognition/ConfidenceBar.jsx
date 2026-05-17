import { clsx } from 'clsx'
import { formatConfidence } from '../../utils/formatters.js'

function getBarColor(score) {
  if (score === null || score === undefined) return 'bg-slate-600'
  if (score >= 0.85) return 'bg-success-500'
  if (score >= 0.65) return 'bg-warning-500'
  if (score >= 0.45) return 'bg-orange-500'
  return 'bg-danger-500'
}

function getTextColor(score) {
  if (score === null || score === undefined) return 'text-slate-400'
  if (score >= 0.85) return 'text-success-400'
  if (score >= 0.65) return 'text-warning-400'
  if (score >= 0.45) return 'text-orange-400'
  return 'text-danger-400'
}

export function ConfidenceBar({
  score,
  label,
  showLabel = true,
  showValue = true,
  animated = true,
  height = 'sm',
  className,
}) {
  const percentage = score !== null && score !== undefined ? Math.min(100, Math.max(0, score * 100)) : 0
  const barColor = getBarColor(score)
  const textColor = getTextColor(score)

  const heightMap = {
    xs: 'h-1',
    sm: 'h-1.5',
    md: 'h-2',
    lg: 'h-3',
  }

  const heightClass = heightMap[height] || heightMap.sm

  return (
    <div className={clsx('w-full', className)}>
      {(showLabel || showValue) && (
        <div className="flex items-center justify-between mb-1.5">
          {showLabel && label && (
            <span className="text-xs text-slate-400 font-medium">{label}</span>
          )}
          {showValue && (
            <span className={clsx('text-xs font-semibold tabular-nums', textColor)}>
              {score !== null && score !== undefined ? formatConfidence(score) : 'N/A'}
            </span>
          )}
        </div>
      )}
      <div className={clsx('w-full bg-slate-700 rounded-full overflow-hidden', heightClass)}>
        <div
          className={clsx(
            'h-full rounded-full transition-all duration-700 ease-out',
            barColor,
            animated && 'progress-fill'
          )}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  )
}

export function ConfidenceIndicator({ score, size = 'md' }) {
  const color = getTextColor(score)
  const sizeMap = {
    sm: 'text-sm',
    md: 'text-base',
    lg: 'text-lg',
  }

  return (
    <span className={clsx('font-bold tabular-nums', color, sizeMap[size])}>
      {score !== null && score !== undefined ? formatConfidence(score) : 'N/A'}
    </span>
  )
}

export default ConfidenceBar
