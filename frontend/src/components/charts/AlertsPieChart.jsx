import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'
import { CHART_COLORS, ALERT_TYPE_LABELS } from '../../utils/constants.js'

const COLORS = [
  CHART_COLORS.danger,
  CHART_COLORS.warning,
  CHART_COLORS.orange,
  CHART_COLORS.primary,
  CHART_COLORS.accent,
  CHART_COLORS.purple,
  CHART_COLORS.pink,
]

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  const item = payload[0]
  return (
    <div className="bg-slate-800 border border-slate-600 rounded-lg p-3 shadow-xl">
      <p className="text-xs font-semibold text-white">{item.name}</p>
      <p className="text-xs text-slate-400 mt-1">
        Count: <span className="text-white font-bold">{item.value}</span>
      </p>
      <p className="text-xs text-slate-400">
        Share: <span className="text-white font-bold">{(item.payload.percent * 100).toFixed(1)}%</span>
      </p>
    </div>
  )
}

const renderCustomLabel = ({ cx, cy, midAngle, innerRadius, outerRadius, percent }) => {
  if (percent < 0.05) return null
  const RADIAN = Math.PI / 180
  const radius = innerRadius + (outerRadius - innerRadius) * 0.5
  const x = cx + radius * Math.cos(-midAngle * RADIAN)
  const y = cy + radius * Math.sin(-midAngle * RADIAN)
  return (
    <text x={x} y={y} fill="white" textAnchor="middle" dominantBaseline="central" fontSize={11} fontWeight="bold">
      {`${(percent * 100).toFixed(0)}%`}
    </text>
  )
}

export function AlertsPieChart({ data = null, height = 260 }) {
  const defaultData = Object.entries(ALERT_TYPE_LABELS).map(([key, label], i) => ({
    name: label,
    value: Math.floor(Math.random() * 20 + 1),
    type: key,
  }))

  const chartData = data && data.length > 0
    ? data.map((d) => ({
        name: ALERT_TYPE_LABELS[d.type] || d.type || d.name,
        value: d.count || d.value,
        type: d.type,
      }))
    : defaultData

  return (
    <ResponsiveContainer width="100%" height={height}>
      <PieChart>
        <Pie
          data={chartData}
          cx="50%"
          cy="45%"
          innerRadius={55}
          outerRadius={90}
          paddingAngle={2}
          dataKey="value"
          labelLine={false}
          label={renderCustomLabel}
        >
          {chartData.map((entry, index) => (
            <Cell
              key={entry.type || index}
              fill={COLORS[index % COLORS.length]}
              stroke="transparent"
            />
          ))}
        </Pie>
        <Tooltip content={<CustomTooltip />} />
        <Legend
          iconType="circle"
          iconSize={8}
          wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }}
          formatter={(value) => (
            <span style={{ color: '#94a3b8' }}>{value}</span>
          )}
        />
      </PieChart>
    </ResponsiveContainer>
  )
}

export default AlertsPieChart
