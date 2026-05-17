import { useQuery } from '@tanstack/react-query'
import { Download, TrendingUp } from 'lucide-react'
import toast from 'react-hot-toast'
import * as api from '../services/api'
import { RecognitionLineChart } from '../components/charts/RecognitionLineChart'
import { AccuracyGauge } from '../components/charts/AccuracyGauge'
import { ConfidenceDistribution } from '../components/charts/ConfidenceDistribution'
import { AlertsPieChart } from '../components/charts/AlertsPieChart'
import { formatNumber, formatConfidence } from '../utils/formatters'

function MetricCard({ label, value, description, color = 'text-white' }) {
  return (
    <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
      <p className="text-xs text-slate-500 uppercase tracking-wide mb-2">{label}</p>
      <p className={`text-3xl font-bold tabular-nums ${color}`}>{value}</p>
      {description && <p className="text-xs text-slate-600 mt-1.5">{description}</p>}
    </div>
  )
}

export default function AnalyticsPage() {
  const { data: overview } = useQuery({
    queryKey: ['analytics-overview'],
    queryFn: () => api.getAnalyticsOverview().then(r => r.data),
    refetchInterval: 60_000,
  })

  const { data: hourly } = useQuery({
    queryKey: ['analytics-hourly'],
    queryFn: () => api.getAnalyticsHourly().then(r => r.data),
  })

  const { data: topPersons } = useQuery({
    queryKey: ['analytics-top-persons'],
    queryFn: () => api.getTopPersons().then(r => r.data),
  })

  const { data: cameraStats } = useQuery({
    queryKey: ['analytics-camera-stats'],
    queryFn: () => api.getCameraStats().then(r => r.data),
  })

  const ov = overview || {}
  const accuracy = typeof ov.accuracy === 'number' ? ov.accuracy : 0
  const far = typeof ov.far === 'number' ? ov.far : 0
  const frr = typeof ov.frr === 'number' ? ov.frr : 0

  const handleExport = async () => {
    try {
      const res = await api.exportCSV()
      const blob = new Blob([res.data], { type: 'text/csv' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `facerecog_${new Date().toISOString().slice(0, 10)}.csv`
      a.click()
      URL.revokeObjectURL(url)
      toast.success('CSV exported')
    } catch {
      toast.error('Export failed')
    }
  }

  const lineData = (hourly?.data || hourly || []).map(h => ({
    label: `${String(h.hour).padStart(2, '0')}:00`,
    count: h.count,
  }))

  const top = topPersons?.items || topPersons || []
  const cameras = cameraStats?.items || cameraStats || []

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Analytics</h1>
          <p className="text-sm text-slate-400 mt-0.5">System performance and recognition metrics</p>
        </div>
        <button onClick={handleExport}
          className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-blue-400 bg-blue-500/10 border border-blue-500/30 rounded-lg hover:bg-blue-500/20 transition-colors">
          <Download size={14} /> Export CSV
        </button>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard label="System Accuracy" value={`${(accuracy * 100).toFixed(1)}%`} description="Fusion model" color="text-green-400" />
        <MetricCard label="FAR" value={`${far.toFixed(2)}%`} description="False Acceptance Rate" color="text-amber-400" />
        <MetricCard label="FRR" value={`${frr.toFixed(2)}%`} description="False Rejection Rate" color="text-orange-400" />
        <MetricCard label="Total Recognitions" value={formatNumber(ov.total_recognitions || 0)} color="text-blue-400" />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">24-Hour Activity</h3>
          <RecognitionLineChart data={lineData} height={220} />
        </div>
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Accuracy Gauge</h3>
          <AccuracyGauge value={accuracy * 100} />
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Confidence Distribution</h3>
          <ConfidenceDistribution />
        </div>
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Alert Types</h3>
          <AlertsPieChart />
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Top Recognized Persons</h3>
          {top.length === 0 ? (
            <p className="text-sm text-slate-600 text-center py-8">No data yet</p>
          ) : (
            <table className="w-full text-sm">
              <thead><tr className="text-xs text-slate-500 border-b border-slate-700/60">
                <th className="text-left py-2 font-medium">#</th>
                <th className="text-left py-2 font-medium">Person</th>
                <th className="text-right py-2 font-medium">Count</th>
                <th className="text-right py-2 font-medium">Avg Conf.</th>
              </tr></thead>
              <tbody className="divide-y divide-slate-700/40">
                {top.map((p, i) => (
                  <tr key={p.person_id} className="text-slate-300 hover:bg-slate-700/30">
                    <td className="py-2.5 text-slate-500">{i + 1}</td>
                    <td className="py-2.5 font-medium text-white">{p.name}</td>
                    <td className="py-2.5 text-right tabular-nums">{formatNumber(p.recognition_count)}</td>
                    <td className="py-2.5 text-right tabular-nums text-green-400">{formatConfidence(p.avg_confidence)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Camera Performance</h3>
          {cameras.length === 0 ? (
            <p className="text-sm text-slate-600 text-center py-8">No camera data</p>
          ) : (
            <table className="w-full text-sm">
              <thead><tr className="text-xs text-slate-500 border-b border-slate-700/60">
                <th className="text-left py-2 font-medium">Camera</th>
                <th className="text-right py-2 font-medium">Total</th>
                <th className="text-right py-2 font-medium">Accuracy</th>
                <th className="text-right py-2 font-medium">Avg ms</th>
              </tr></thead>
              <tbody className="divide-y divide-slate-700/40">
                {cameras.map(cam => (
                  <tr key={cam.camera_id} className="text-slate-300 hover:bg-slate-700/30">
                    <td className="py-2.5 font-mono text-blue-400">{cam.camera_id}</td>
                    <td className="py-2.5 text-right">{formatNumber(cam.total)}</td>
                    <td className="py-2.5 text-right text-green-400">{cam.accuracy?.toFixed(1)}%</td>
                    <td className="py-2.5 text-right text-slate-400">{cam.avg_processing_ms?.toFixed(0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  )
}
