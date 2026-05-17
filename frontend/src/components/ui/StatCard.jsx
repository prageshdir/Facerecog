import { clsx } from 'clsx'
import { TrendingUp, TrendingDown, Minus } from 'lucide-react'

export function StatCard({
  icon: Icon,
  label,
  value,
  change,
  changeLabel,
  subtext,
  color = 'blue',
  loading = false,
  className,
}) {
  const colorMap = {
    blue:   { bg: 'bg-primary-500/15', icon: 'text-primary-400', border: 'border-primary-500/20' },
    cyan:   { bg: 'bg-accent-500/15',  icon: 'text-accent-400',  border: 'border-accent-500/20' },
    green:  { bg: 'bg-success-500/15', icon: 'text-success-400', border: 'border-success-500/20' },
    yellow: { bg: 'bg-warning-500/15', icon: 'text-warning-400', border: 'border-warning-500/20' },
    red:    { bg: 'bg-danger-500/15',  icon: 'text-danger-400',  border: 'border-danger-500/20' },
    purple: { bg: 'bg-purple-500/15',  icon: 'text-purple-400',  border: 'border-purple-500/20' },
    orange: { bg: 'bg-orange-500/15',  icon: 'text-orange-400',  border: 'border-orange-500/20' },
  }

  const colors = colorMap[color] || colorMap.blue

  const renderChange = () => {
    if (change === null || change === undefined) return null

    const isPositive = change > 0
    const isNeutral = change === 0
    const absChange = Math.abs(change)

    return (
      <div className={clsx(
        'flex items-center gap-1 text-xs font-medium',
        isNeutral ? 'text-slate-400' : isPositive ? 'text-success-400' : 'text-danger-400'
      )}>
        {isNeutral ? (
          <Minus size={12} />
        ) : isPositive ? (
          <TrendingUp size={12} />
        ) : (
          <TrendingDown size={12} />
        )}
        <span>
          {isPositive ? '+' : ''}{absChange.toFixed(1)}%
          {changeLabel && <span className="text-slate-500 ml-1">{changeLabel}</span>}
        </span>
      </div>
    )
  }

  if (loading) {
    return (
      <div className={clsx(
        'bg-slate-800/60 border border-slate-700/60 rounded-xl p-5 animate-pulse',
        className
      )}>
        <div className="flex items-center justify-between mb-4">
          <div className="w-24 h-3 bg-slate-700 rounded" />
          <div className="w-10 h-10 bg-slate-700 rounded-lg" />
        </div>
        <div className="w-20 h-8 bg-slate-700 rounded mb-2" />
        <div className="w-16 h-3 bg-slate-700 rounded" />
      </div>
    )
  }

  return (
    <div
      className={clsx(
        'bg-slate-800/60 border border-slate-700/60 rounded-xl p-5',
        'hover:bg-slate-800/80 hover:border-slate-600/80 transition-all duration-200',
        className
      )}
    >
      <div className="flex items-center justify-between mb-4">
        <p className="text-sm font-medium text-slate-400">{label}</p>
        {Icon && (
          <div className={clsx('p-2.5 rounded-lg border', colors.bg, colors.border)}>
            <Icon size={20} className={colors.icon} />
          </div>
        )}
      </div>

      <div className="space-y-1">
        <p className="text-3xl font-bold text-white tracking-tight">{value ?? '—'}</p>
        <div className="flex items-center gap-2">
          {renderChange()}
          {subtext && (
            <span className="text-xs text-slate-500">{subtext}</span>
          )}
        </div>
      </div>
    </div>
  )
}

export default StatCard
