import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Save, Info } from 'lucide-react'
import toast from 'react-hot-toast'
import * as api from '../services/api'
import useAuthStore from '../store/authStore'

function Section({ title, description, children }) {
  return (
    <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
      <div className="mb-5">
        <h3 className="text-sm font-semibold text-white">{title}</h3>
        {description && <p className="text-xs text-slate-500 mt-1">{description}</p>}
      </div>
      {children}
    </div>
  )
}

function SliderField({ label, description, value, min, max, step, onChange }) {
  return (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <label className="text-sm text-slate-300">{label}</label>
        <span className="text-sm font-mono font-medium text-blue-400">{value}</span>
      </div>
      {description && <p className="text-xs text-slate-600 mb-2">{description}</p>}
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 bg-slate-700 rounded-full appearance-none cursor-pointer accent-blue-500" />
      <div className="flex justify-between text-xs text-slate-600 mt-1">
        <span>{min}</span><span>{max}</span>
      </div>
    </div>
  )
}

export default function SettingsPage() {
  const { user } = useAuthStore()
  const [thresholds, setThresholds] = useState({
    face: 0.60, gait: 0.70, fusion: 0.50,
    fusion_weight_face: 0.60, fusion_weight_gait: 0.40,
  })
  const [saving, setSaving] = useState(false)

  const { data: systemInfo } = useQuery({
    queryKey: ['system-status'],
    queryFn: () => api.getSystemStatus().then(r => r.data),
    refetchInterval: 30_000,
  })

  const handleSave = async () => {
    setSaving(true)
    try {
      // Save via API — endpoint configures the running backend
      await api.updateSettings(thresholds)
      toast.success('Settings saved successfully')
    } catch {
      toast.error('Failed to save settings')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="space-y-6 max-w-3xl">
      <div>
        <h1 className="text-xl font-bold text-white">Settings</h1>
        <p className="text-sm text-slate-400 mt-0.5">System configuration and thresholds</p>
      </div>

      {/* Recognition Thresholds */}
      <Section title="Recognition Thresholds"
        description="Adjust confidence thresholds for face, gait, and fusion recognition.">
        <div className="space-y-6">
          <SliderField label="Face Recognition Threshold"
            description="Minimum confidence to identify via face"
            value={thresholds.face} min={0.1} max={1.0} step={0.05}
            onChange={v => setThresholds(t => ({ ...t, face: v }))} />
          <SliderField label="Gait Recognition Threshold"
            description="Minimum confidence to identify via gait"
            value={thresholds.gait} min={0.1} max={1.0} step={0.05}
            onChange={v => setThresholds(t => ({ ...t, gait: v }))} />
          <SliderField label="Fusion Decision Threshold"
            description="Minimum fused confidence to mark as identified"
            value={thresholds.fusion} min={0.1} max={1.0} step={0.05}
            onChange={v => setThresholds(t => ({ ...t, fusion: v }))} />
        </div>
      </Section>

      {/* Fusion Weights */}
      <Section title="Fusion Weights"
        description="Control how face and gait scores are combined. Must sum to 1.0.">
        <div className="space-y-6">
          <SliderField label="Face Weight"
            value={thresholds.fusion_weight_face} min={0.0} max={1.0} step={0.05}
            onChange={v => setThresholds(t => ({ ...t, fusion_weight_face: parseFloat(v.toFixed(2)), fusion_weight_gait: parseFloat((1 - v).toFixed(2)) }))} />
          <SliderField label="Gait Weight"
            value={thresholds.fusion_weight_gait} min={0.0} max={1.0} step={0.05}
            onChange={v => setThresholds(t => ({ ...t, fusion_weight_gait: parseFloat(v.toFixed(2)), fusion_weight_face: parseFloat((1 - v).toFixed(2)) }))} />
          <div className="flex items-center gap-2 p-3 bg-blue-500/5 border border-blue-500/20 rounded-lg">
            <Info size={13} className="text-blue-400 flex-shrink-0" />
            <p className="text-xs text-blue-400">
              Weights sum: {(thresholds.fusion_weight_face + thresholds.fusion_weight_gait).toFixed(2)}
            </p>
          </div>
        </div>
      </Section>

      {/* System Info */}
      <Section title="System Information">
        <div className="grid grid-cols-2 gap-4 text-sm">
          {[
            { label: 'Backend Version', value: systemInfo?.version || '1.0.0' },
            { label: 'Face Model', value: systemInfo?.face_model_status || 'Unknown' },
            { label: 'Gait Model', value: systemInfo?.gait_model_status || 'Unknown' },
            { label: 'Active Cameras', value: systemInfo?.cameras?.length ?? 0 },
            { label: 'WebSocket Connections', value: systemInfo?.ws_connections ?? 0 },
            { label: 'Current User', value: `${user?.username} (${user?.role})` },
          ].map(({ label, value }) => (
            <div key={label} className="flex items-center justify-between py-2 border-b border-slate-700/40 last:border-0">
              <span className="text-slate-500">{label}</span>
              <span className="text-white font-mono text-xs">{value}</span>
            </div>
          ))}
        </div>
      </Section>

      <div className="flex justify-end">
        <button onClick={handleSave} disabled={saving}
          className="flex items-center gap-2 px-6 py-2.5 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50 transition-colors">
          <Save size={14} />
          {saving ? 'Saving…' : 'Save Settings'}
        </button>
      </div>
    </div>
  )
}
