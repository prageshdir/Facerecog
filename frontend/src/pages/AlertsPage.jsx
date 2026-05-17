import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Bell, AlertTriangle, ShieldAlert, CheckCircle, Filter, RefreshCw } from 'lucide-react'
import toast from 'react-hot-toast'
import * as api from '../services/api'
import { formatRelativeTime } from '../utils/formatters'

const SEVERITY_CONFIG = {
  critical: { color: 'red', bg: 'bg-red-500/10 border-red-500/30', text: 'text-red-400', icon: <ShieldAlert size={14} className="text-red-400" /> },
  high: { color: 'orange', bg: 'bg-orange-500/10 border-orange-500/30', text: 'text-orange-400', icon: <AlertTriangle size={14} className="text-orange-400" /> },
  medium: { color: 'amber', bg: 'bg-amber-500/10 border-amber-500/30', text: 'text-amber-400', icon: <AlertTriangle size={14} className="text-amber-400" /> },
  low: { color: 'blue', bg: 'bg-blue-500/10 border-blue-500/30', text: 'text-blue-400', icon: <Bell size={14} className="text-blue-400" /> },
}

const TYPE_LABELS = {
  unknown_person: 'Unknown Person',
  intrusion: 'Intrusion Detected',
  suspicious_activity: 'Suspicious Activity',
  system_error: 'System Error',
  low_confidence: 'Low Confidence',
}

function AlertCard({ alert, onResolve, resolving }) {
  const cfg = SEVERITY_CONFIG[alert.severity] || SEVERITY_CONFIG.low
  return (
    <div className={`border rounded-xl p-4 ${cfg.bg}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-3 flex-1 min-w-0">
          <div className="mt-0.5 flex-shrink-0">{cfg.icon}</div>
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <span className={`text-sm font-semibold ${cfg.text}`}>
                {TYPE_LABELS[alert.alert_type] || alert.alert_type}
              </span>
              <span className={`text-xs px-2 py-0.5 rounded-full font-medium uppercase tracking-wide ${cfg.bg} ${cfg.text} border ${cfg.bg.split(' ')[1]}`}>
                {alert.severity}
              </span>
              {alert.is_resolved && (
                <span className="text-xs px-2 py-0.5 rounded-full bg-green-500/10 text-green-400 border border-green-500/30">
                  Resolved
                </span>
              )}
            </div>
            <p className="text-sm text-slate-300 mt-1">{alert.description}</p>
            <div className="flex items-center gap-3 mt-2 text-xs text-slate-500">
              {alert.camera_id && <span>📷 {alert.camera_id}</span>}
              <span>🕐 {formatRelativeTime(alert.created_at)}</span>
            </div>
          </div>
        </div>
        {!alert.is_resolved && (
          <button
            onClick={() => onResolve(alert.id)}
            disabled={resolving === alert.id}
            className="flex-shrink-0 flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-green-400 bg-green-500/10 border border-green-500/30 rounded-lg hover:bg-green-500/20 transition-colors disabled:opacity-50"
          >
            <CheckCircle size={12} />
            {resolving === alert.id ? 'Resolving…' : 'Resolve'}
          </button>
        )}
      </div>
    </div>
  )
}

export default function AlertsPage() {
  const queryClient = useQueryClient()
  const [filter, setFilter] = useState({ severity: '', type: '', status: 'active' })
  const [resolving, setResolving] = useState(null)

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['alerts', filter],
    queryFn: () => api.getAlerts(filter).then(r => r.data),
    refetchInterval: 30_000,
  })

  const resolveMutation = useMutation({
    mutationFn: (id) => api.resolveAlert(id),
    onSuccess: () => {
      queryClient.invalidateQueries(['alerts'])
      toast.success('Alert resolved')
      setResolving(null)
    },
    onError: () => { toast.error('Failed to resolve alert'); setResolving(null) },
  })

  const alerts = data?.items || data?.results || data || []
  const active = alerts.filter(a => !a.is_resolved)
  const critical = active.filter(a => a.severity === 'critical').length
  const high = active.filter(a => a.severity === 'high').length

  const handleResolve = (id) => { setResolving(id); resolveMutation.mutate(id) }

  const handleResolveAll = async () => {
    const activeIds = active.map(a => a.id)
    for (const id of activeIds) await api.resolveAlert(id)
    queryClient.invalidateQueries(['alerts'])
    toast.success(`Resolved ${activeIds.length} alerts`)
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Alerts</h1>
          <p className="text-sm text-slate-400 mt-0.5">Monitor and manage system alerts</p>
        </div>
        <div className="flex gap-2">
          <button onClick={() => refetch()} className="p-2 text-slate-400 hover:text-white bg-slate-800 border border-slate-700 rounded-lg transition-colors">
            <RefreshCw size={15} />
          </button>
          {active.length > 0 && (
            <button onClick={handleResolveAll} className="px-3 py-2 text-sm font-medium text-green-400 bg-green-500/10 border border-green-500/30 rounded-lg hover:bg-green-500/20 transition-colors">
              Resolve All ({active.length})
            </button>
          )}
        </div>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        {[
          { label: 'Active', value: active.length, color: 'text-white' },
          { label: 'Critical', value: critical, color: 'text-red-400' },
          { label: 'High', value: high, color: 'text-orange-400' },
          { label: 'Total', value: alerts.length, color: 'text-slate-300' },
        ].map(({ label, value, color }) => (
          <div key={label} className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-4 text-center">
            <p className={`text-2xl font-bold ${color}`}>{value}</p>
            <p className="text-xs text-slate-500 mt-1">{label}</p>
          </div>
        ))}
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3">
        <select value={filter.status} onChange={e => setFilter(f => ({ ...f, status: e.target.value }))}
          className="px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-slate-300 rounded-lg focus:outline-none focus:border-blue-500">
          <option value="">All Status</option>
          <option value="active">Active</option>
          <option value="resolved">Resolved</option>
        </select>
        <select value={filter.severity} onChange={e => setFilter(f => ({ ...f, severity: e.target.value }))}
          className="px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-slate-300 rounded-lg focus:outline-none focus:border-blue-500">
          <option value="">All Severity</option>
          <option value="critical">Critical</option>
          <option value="high">High</option>
          <option value="medium">Medium</option>
          <option value="low">Low</option>
        </select>
        <select value={filter.type} onChange={e => setFilter(f => ({ ...f, type: e.target.value }))}
          className="px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-slate-300 rounded-lg focus:outline-none focus:border-blue-500">
          <option value="">All Types</option>
          <option value="unknown_person">Unknown Person</option>
          <option value="intrusion">Intrusion</option>
          <option value="suspicious_activity">Suspicious Activity</option>
          <option value="low_confidence">Low Confidence</option>
        </select>
      </div>

      {/* Alerts list */}
      {isLoading ? (
        <div className="space-y-3">
          {[...Array(5)].map((_, i) => <div key={i} className="h-24 bg-slate-800/60 rounded-xl animate-pulse" />)}
        </div>
      ) : alerts.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-20 text-slate-600">
          <CheckCircle size={40} className="mb-3 opacity-30" />
          <p className="text-lg font-medium">No alerts found</p>
          <p className="text-sm mt-1">System is operating normally</p>
        </div>
      ) : (
        <div className="space-y-3">
          {alerts.map(alert => (
            <AlertCard key={alert.id} alert={alert} onResolve={handleResolve} resolving={resolving} />
          ))}
        </div>
      )}
    </div>
  )
}
