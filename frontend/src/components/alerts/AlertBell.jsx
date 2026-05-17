import { Bell } from 'lucide-react'
import { clsx } from 'clsx'
import useAlertStore from '../../store/alertStore.js'

export function AlertBell({ onClick, className }) {
  const unreadCount = useAlertStore((s) => s.unreadCount)
  const hasCritical = useAlertStore((s) =>
    s.alerts.some((a) => a.severity === 'critical' && a.status !== 'resolved' && !a.read)
  )

  return (
    <button
      onClick={onClick}
      className={clsx(
        'relative p-2 rounded-lg transition-all duration-150',
        'text-slate-400 hover:text-white hover:bg-slate-700/60',
        'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-1 focus:ring-offset-slate-900',
        hasCritical && 'animate-bounce-subtle',
        className
      )}
      aria-label={`Alerts${unreadCount > 0 ? ` (${unreadCount} unread)` : ''}`}
    >
      <Bell
        size={20}
        className={clsx(
          'transition-colors',
          hasCritical && 'text-danger-400'
        )}
      />

      {unreadCount > 0 && (
        <span
          className={clsx(
            'absolute -top-0.5 -right-0.5 flex items-center justify-center',
            'min-w-[18px] h-[18px] px-1 rounded-full text-white font-bold',
            'text-[10px] leading-none border-2 border-slate-900',
            hasCritical ? 'bg-danger-500' : 'bg-primary-600'
          )}
        >
          {unreadCount > 99 ? '99+' : unreadCount}
        </span>
      )}
    </button>
  )
}

export default AlertBell
