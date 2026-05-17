import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts'
import { format, parseISO } from 'date-fns'
import { CHART_COLORS } from '../../utils/constants.js'

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-slate-800 border border-slate-600 rounded-lg p-3 shadow-xl">
      <p className="text-xs text-slate-400 mb-2 font-medium">{label}</p>
      {payload.map((entry) => (
        <div key={entry.dataKey} className="flex items-center gap-2 text-xs">
          <div className="w-2 h-2 rounded-full" style={{ backgroundColor: entry.color }} />
          <span className="text-slate-300 capitalize">{entry.name}:</span>
          <span className="font-bold text-white">{entry.value}</span>
        </div>
      ))}
    </div>
  )
}

export function RecognitionLineChart({ data = [], height = 260, showGait = true, showFusion = true }) {
  const formatXAxis = (value) => {
    try {
      if (value && value.includes('T')) {
        return format(parseISO(value), 'HH:mm')
      }
      return value
    } catch {
      return value
    }
  }

  // Generate dummy data if empty
  const chartData = data.length > 0 ? data : Array.from({ length: 24 }, (_, i) => ({
    timestamp: `${String(i).padStart(2, '0')}:00`,
    face: Math.floor(Math.random() * 40 + 10),
    gait: Math.floor(Math.random() * 30 + 5),
    fusion: Math.floor(Math.random() * 50 + 15),
  }))

  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={chartData} margin={{ top: 5, right: 20, left: -10, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="timestamp"
          tickFormatter={formatXAxis}
          stroke="#334155"
          tick={{ fill: '#64748b', fontSize: 11 }}
          axisLine={{ stroke: '#334155' }}
          tickLine={false}
        />
        <YAxis
          stroke="#334155"
          tick={{ fill: '#64748b', fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip content={<CustomTooltip />} />
        <Legend
          wrapperStyle={{ fontSize: '12px', paddingTop: '12px' }}
          formatter={(value) => (
            <span style={{ color: '#94a3b8', textTransform: 'capitalize' }}>{value}</span>
          )}
        />
        <Line
          type="monotone"
          dataKey="face"
          stroke={CHART_COLORS.primary}
          strokeWidth={2}
          dot={false}
          activeDot={{ r: 4, fill: CHART_COLORS.primary }}
          name="Face"
        />
        {showGait && (
          <Line
            type="monotone"
            dataKey="gait"
            stroke={CHART_COLORS.purple}
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4, fill: CHART_COLORS.purple }}
            name="Gait"
          />
        )}
        {showFusion && (
          <Line
            type="monotone"
            dataKey="fusion"
            stroke={CHART_COLORS.accent}
            strokeWidth={2.5}
            dot={false}
            activeDot={{ r: 5, fill: CHART_COLORS.accent }}
            name="Fusion"
            strokeDasharray="none"
          />
        )}
      </LineChart>
    </ResponsiveContainer>
  )
}

export default RecognitionLineChart
