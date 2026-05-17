import { useQuery } from '@tanstack/react-query'
import { Users, Camera, Bell, Target, Activity, Cpu, Clock, Wifi } from 'lucide-react'
import { StatCard } from '../components/ui/StatCard'
import { RecognitionLineChart } from '../components/charts/RecognitionLineChart'
import { Badge, StatusBadge } from '../components/ui/Badge'
import { formatRelativeTime, formatTimestamp, formatConfidence, formatUptime } from '../utils/formatters'
import * as api from '../services/api'

function RecognitionFeedItem({ item }) {
  const isIdentified = item.status === 'identified' || item.person_name
  return (
    <div className="flex items-center gap-3 py-2.5 border-b border-slate-700/40 last:border-0">
      {/* Avatar */}
      <div className="w-8 h-8 rounded-full bg-slate-700 flex items-center justify-center flex-shrink-0 overflow-hidden">
        {item.person_id ? (
          <img
            src={api.getPersonPhoto(item.person_id)}
            alt={item.person_name || 'Person'}
            className="w-full h-full object-cover"
            onError={(e) => { e.target.style.display = 'none' }}
          />
        ) : (
          <Camera size={14} className="text-slate-500" />
        )}
      </div>
      {/* Info */}
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-white truncate">
            {item.person_name || 'Unknown Person'}
          </span>
          <StatusBadge status={isIdentified ? 'identified' : 'unknown'} size="sm" />
        </div>
        <div className="flex items-center gap-2 mt-0.5">
          <span className="text-xs text-slate-500">{item.camera_id || '—'}</span>
          <span className="text-slate-700">·</span>
          <span className="text-xs text-slate-500">{formatRelativeTime(item.timestamp)}</span>
        </div>
      </div>
      {/* Confidence */}
      <div className="text-right flex-shrink-0">
        <span className={`text-sm font-bold tabular-nums ${
          (item.fusion_confidence || item.face_confidence || 0) >= 0.85 ? 'text-green-400' :
          (item.fusion_confidence || item.face_confidence || 0) >= 0.65 ? 'text-amber-400' :
          'text-red-400'
        }`}>
          {formatConfidence(item.fusion_confidence || item.face_confidence)}
        </span>
        <p className="text-xs text-slate-600 capitalize">{item.recognition_type || 'fusion'}</p>
      </div>
    </div>
  )
}

function AlertFeedItem({ alert }) {
  const severityColor = {
    critical: 'border-l-red-500 bg-red-500/5',
    high: 'border-l-orange-500 bg-orange-500/5',
    medium: 'border-l-amber-500 bg-amber-500/5',
    low: 'border-l-cyan-500 bg-cyan-500/5',
  }
  return (
    <div className={`flex items-start gap-3 p-3 border-l-2 rounded-r-lg mb-2 ${severityColor[alert.severity] || 'border-l-slate-500 bg-slate-500/5'}`}>
      <Bell size={14} className="text-slate-400 mt-0.5 flex-shrink-0" />
      <div className="flex-1 min-w-0">
        <p className="text-xs font-semibold text-slate-200 truncate">
          {alert.alert_type_label || alert.alert_type || 'Alert'}
        </p>
        {alert.description && (
          <p className="text-xs text-slate-500 mt-0.5 line-clamp-1">{alert.description}</p>
        )}
        <p className="text-xs text-slate-600 mt-0.5">{formatRelativeTime(alert.timestamp)}</p>
      </div>
      <Badge variant={alert.severity || 'info'} size="sm">{alert.severity}</Badge>
    </div>
  )
}

export default function DashboardPage() {
  const { data: overviewData, isLoading: overviewLoading } = useQuery({
    queryKey: ['analytics-overview'],
    queryFn: () => api.getAnalyticsOverview().then((r) => r.data),
    refetchInterval: 30000,
  })

  const { data: historyData, isLoading: historyLoading } = useQuery({
    queryKey: ['recognition-history-dashboard'],
    queryFn: () => api.getRecognitionHistory({ limit: 10, page: 1 }).then((r) => r.data),
    refetchInterval: 15000,
  })

  const { data: alertsData, isLoading: alertsLoading } = useQuery({
    queryKey: ['alerts-dashboard'],
    queryFn: () => api.getAlerts({ status: 'active', limit: 5 }).then((r) => r.data),
    refetchInterval: 15000,
  })

  const { data: hourlyData } = useQuery({
    queryKey: ['analytics-hourly-dashboard'],
    queryFn: () => api.getAnalyticsHourly().then((r) => r.data),
    refetchInterval: 60000,
  })

  const { data: systemStatus } = useQuery({
    queryKey: ['system-status-dashboard'],
    queryFn: () => api.getSystemStatus().then((r) => r.data),
    refetchInterval: 10000,
  })

  const overview = overviewData || {}
  const recognitions = historyData?.items || historyData?.results || []
  const alerts = alertsData?.items || alertsData?.results || []
  const chartData = hourlyData?.data || hourlyData || []

  return (
    <div className="space-y-6">
      {/* Stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          icon={Users}
          label="Total Persons"
          value={overviewLoading ? '—' : (overview.total_persons ?? '—')}
          color="blue"
          loading={overviewLoading}
          subtext="registered"
        />
        <StatCard
          icon={Camera}
          label="Today's Recognitions"
          value={overviewLoading ? '—' : (overview.today_recognitions ?? overview.total_recognitions ?? '—')}
          color="cyan"
          loading={overviewLoading}
          change={overview.recognition_change}
          changeLabel="vs yesterday"
        />
        <StatCard
          icon={Bell}
          label="Active Alerts"
          value={overviewLoading ? '—' : (overview.active_alerts ?? '—')}
          color="red"
          loading={overviewLoading}
          subtext="unresolved"
        />
        <StatCard
          icon={Target}
          label="System Accuracy"
          value={overviewLoading ? '—' : (overview.accuracy != null ? `${(overview.accuracy * 100).toFixed(1)}%` : '—')}
          color="green"
          loading={overviewLoading}
          subtext="fusion model"
        />
      </div>

      {/* Main content grid */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Recognition Line Chart */}
        <div className="xl:col-span-2 bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-sm font-semibold text-white">24-Hour Activity</h3>
              <p className="text-xs text-slate-500 mt-0.5">Recognition events per hour</p>
            </div>
            <Badge variant="info" size="sm" dot>Live</Badge>
          </div>
          <RecognitionLineChart data={chartData} height={220} />
        </div>

        {/* Recent Alerts */}
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-white">Recent Alerts</h3>
            <a href="/alerts" className="text-xs text-blue-400 hover:text-blue-300 transition-colors">View all</a>
          </div>
          {alertsLoading ? (
            <div className="space-y-2">
              {[...Array(5)].map((_, i) => (
                <div key={i} className="h-14 bg-slate-700/40 rounded-lg animate-pulse" />
              ))}
            </div>
          ) : alerts.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-8 text-slate-600">
              <Bell size={24} className="mb-2 opacity-40" />
              <p className="text-sm">No active alerts</p>
            </div>
          ) : (
            <div className="space-y-1">
              {alerts.map((alert) => (
                <AlertFeedItem key={alert.id} alert={alert} />
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Bottom row */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Live Recognition Feed */}
        <div className="xl:col-span-2 bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-semibold text-white">Live Recognition Feed</h3>
            <a href="/recognition" className="text-xs text-blue-400 hover:text-blue-300 transition-colors">View history</a>
          </div>
          {historyLoading ? (
            <div className="space-y-3">
              {[...Array(6)].map((_, i) => (
                <div key={i} className="h-12 bg-slate-700/40 rounded animate-pulse" />
              ))}
            </div>
          ) : recognitions.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-8 text-slate-600">
              <Camera size={24} className="mb-2 opacity-40" />
              <p className="text-sm">No recent recognitions</p>
            </div>
          ) : (
            <div>
              {recognitions.map((item) => (
                <RecognitionFeedItem key={item.id} item={item} />
              ))}
            </div>
          )}
        </div>

        {/* System Status */}
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">System Status</h3>
          <div className="space-y-4">
            {/* FPS */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-slate-400">
                <Activity size={14} />
                <span className="text-xs">Processing FPS</span>
              </div>
              <span className="text-sm font-bold text-white tabular-nums">
                {systemStatus?.fps ?? '—'}
              </span>
            </div>
            {/* Face Model */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-slate-400">
                <Target size={14} />
                <span className="text-xs">Face Model</span>
              </div>
              <Badge
                variant={systemStatus?.face_model_status === 'loaded' ? 'active' : 'offline'}
                size="sm"
                dot
              >
                {systemStatus?.face_model_status || 'unknown'}
              </Badge>
            </div>
            {/* Gait Model */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-slate-400">
                <Cpu size={14} />
                <span className="text-xs">Gait Model</span>
              </div>
              <Badge
                variant={systemStatus?.gait_model_status === 'loaded' ? 'active' : 'offline'}
                size="sm"
                dot
              >
                {systemStatus?.gait_model_status || 'unknown'}
              </Badge>
            </div>
            {/* Uptime */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-slate-400">
                <Clock size={14} />
                <span className="text-xs">Uptime</span>
              </div>
              <span className="text-sm font-mono text-slate-300">
                {systemStatus?.uptime ? formatUptime(systemStatus.uptime) : '—'}
              </span>
            </div>
            {/* WebSocket */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-slate-400">
                <Wifi size={14} />
                <span className="text-xs">WebSocket</span>
              </div>
              <Badge
                variant={systemStatus?.ws_connected ? 'active' : 'offline'}
                size="sm"
                dot
              >
                {systemStatus?.ws_connected ? 'Connected' : 'Offline'}
              </Badge>
            </div>

            {/* Divider */}
            <div className="border-t border-slate-700/60 pt-4">
              <p className="text-xs text-slate-500 mb-2">Camera Status</p>
              {(systemStatus?.cameras || [{ id: 'CAM-001', status: 'online' }, { id: 'CAM-002', status: 'online' }]).map((cam) => (
                <div key={cam.id} className="flex items-center justify-between py-1">
                  <span className="text-xs text-slate-400 font-mono">{cam.id || cam.camera_id}</span>
                  <Badge
                    variant={cam.status === 'online' ? 'online' : 'offline'}
                    size="sm"
                    dot
                  >
                    {cam.status}
                  </Badge>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
