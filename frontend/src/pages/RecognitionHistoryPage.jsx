import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Download, Search, ChevronDown, ChevronUp } from 'lucide-react'
import toast from 'react-hot-toast'
import * as api from '../services/api'
import { formatTimestamp, formatConfidence, formatDuration } from '../utils/formatters'

function ConfidenceCell({ value }) {
  if (value === null || value === undefined) return <span className="text-slate-600">—</span>
  const pct = (value * 100).toFixed(1)
  const color = value >= 0.85 ? 'text-green-400' : value >= 0.65 ? 'text-amber-400' : 'text-red-400'
  return <span className={`font-mono tabular-nums font-medium ${color}`}>{pct}%</span>
}

function ExpandedRow({ item }) {
  return (
    <tr className="bg-slate-900/60">
      <td colSpan={8} className="px-6 py-4">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
          {[
            { label: 'Recognition ID', value: item.id?.slice(0, 8) + '…' },
            { label: 'Person ID', value: item.person_id ? item.person_id.slice(0, 8) + '…' : '—' },
            { label: 'Processing Time', value: formatDuration(item.processing_time_ms) },
            { label: 'Bounding Box', value: item.bounding_box ? JSON.stringify(item.bounding_box) : '—' },
          ].map(({ label, value }) => (
            <div key={label}>
              <p className="text-slate-600 mb-0.5">{label}</p>
              <p className="text-slate-300 font-mono">{value}</p>
            </div>
          ))}
        </div>
      </td>
    </tr>
  )
}

export default function RecognitionHistoryPage() {
  const [page, setPage] = useState(1)
  const [expanded, setExpanded] = useState(null)
  const [filters, setFilters] = useState({
    type: '', camera: '', identified: '', search: ''
  })

  const { data, isLoading } = useQuery({
    queryKey: ['recognition-history', page, filters],
    queryFn: () => api.getRecognitionHistory({ page, limit: 20, ...filters }).then(r => r.data),
    keepPreviousData: true,
  })

  const items = data?.items || data?.results || (Array.isArray(data) ? data : [])
  const total = data?.total || items.length

  const handleExport = async () => {
    try {
      const res = await api.exportCSV()
      const blob = new Blob([res.data], { type: 'text/csv' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `recognition_history_${new Date().toISOString().slice(0, 10)}.csv`
      a.click()
      URL.revokeObjectURL(url)
      toast.success('Exported successfully')
    } catch {
      toast.error('Export failed')
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Recognition History</h1>
          <p className="text-sm text-slate-400 mt-0.5">{total} total recognition events</p>
        </div>
        <button onClick={handleExport}
          className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-blue-400 bg-blue-500/10 border border-blue-500/30 rounded-lg hover:bg-blue-500/20 transition-colors">
          <Download size={14} /> Export CSV
        </button>
      </div>

      {/* Filters */}
      <div className="flex flex-wrap gap-3">
        <div className="relative">
          <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
          <input value={filters.search}
            onChange={e => setFilters(f => ({ ...f, search: e.target.value }))}
            placeholder="Search person…"
            className="pl-8 pr-3 py-2 text-sm bg-slate-800 border border-slate-700 text-white rounded-lg focus:outline-none focus:border-blue-500 placeholder-slate-600 w-44" />
        </div>
        {[
          { key: 'type', opts: [['', 'All Types'], ['face', 'Face'], ['gait', 'Gait'], ['fusion', 'Fusion']] },
          { key: 'camera', opts: [['', 'All Cameras'], ['cam_01', 'CAM-01'], ['cam_02', 'CAM-02']] },
          { key: 'identified', opts: [['', 'All Results'], ['true', 'Identified'], ['false', 'Unknown']] },
        ].map(({ key, opts }) => (
          <select key={key} value={filters[key]}
            onChange={e => { setFilters(f => ({ ...f, [key]: e.target.value })); setPage(1) }}
            className="px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-slate-300 rounded-lg focus:outline-none focus:border-blue-500">
            {opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
        ))}
      </div>

      {/* Table */}
      <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-xs text-slate-500 border-b border-slate-700/60 bg-slate-900/40">
                {['Timestamp', 'Person', 'Type', 'Face%', 'Gait%', 'Fusion%', 'Camera', 'Time(ms)', ''].map(h => (
                  <th key={h} className={`px-4 py-3 font-medium ${h === 'Timestamp' || h === 'Person' ? 'text-left' : 'text-right'}`}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700/30">
              {isLoading ? (
                [...Array(10)].map((_, i) => (
                  <tr key={i}><td colSpan={9} className="px-4 py-3"><div className="h-4 bg-slate-700/40 rounded animate-pulse" /></td></tr>
                ))
              ) : items.length === 0 ? (
                <tr><td colSpan={9} className="text-center py-12 text-slate-600">No recognition events found</td></tr>
              ) : (
                items.flatMap(item => [
                  <tr key={item.id}
                    onClick={() => setExpanded(expanded === item.id ? null : item.id)}
                    className="hover:bg-slate-700/20 cursor-pointer transition-colors">
                    <td className="px-4 py-3 text-slate-400 whitespace-nowrap text-xs">{formatTimestamp(item.timestamp)}</td>
                    <td className="px-4 py-3">
                      {item.person_name ? (
                        <span className="text-white font-medium">{item.person_name}</span>
                      ) : (
                        <span className="text-amber-400 italic">Unknown</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <span className="text-xs px-2 py-0.5 rounded-full bg-slate-700/60 text-slate-400 capitalize">{item.recognition_type}</span>
                    </td>
                    <td className="px-4 py-3 text-right"><ConfidenceCell value={item.face_confidence} /></td>
                    <td className="px-4 py-3 text-right"><ConfidenceCell value={item.gait_confidence} /></td>
                    <td className="px-4 py-3 text-right"><ConfidenceCell value={item.fusion_confidence} /></td>
                    <td className="px-4 py-3 text-right font-mono text-slate-500 text-xs">{item.camera_id}</td>
                    <td className="px-4 py-3 text-right text-slate-500 tabular-nums">{item.processing_time_ms ?? '—'}</td>
                    <td className="px-4 py-3 text-right">
                      {expanded === item.id ? <ChevronUp size={14} className="text-slate-500" /> : <ChevronDown size={14} className="text-slate-600" />}
                    </td>
                  </tr>,
                  expanded === item.id && <ExpandedRow key={`${item.id}-expanded`} item={item} />
                ])
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Pagination */}
      {total > 20 && (
        <div className="flex items-center justify-center gap-3">
          <button disabled={page === 1} onClick={() => setPage(p => p - 1)}
            className="px-3 py-1.5 text-sm text-slate-400 border border-slate-700 rounded-lg disabled:opacity-40 hover:bg-slate-800 transition-colors">
            Previous
          </button>
          <span className="text-sm text-slate-500">Page {page} of {Math.ceil(total / 20)}</span>
          <button disabled={items.length < 20} onClick={() => setPage(p => p + 1)}
            className="px-3 py-1.5 text-sm text-slate-400 border border-slate-700 rounded-lg disabled:opacity-40 hover:bg-slate-800 transition-colors">
            Next
          </button>
        </div>
      )}
    </div>
  )
}
