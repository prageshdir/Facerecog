import {
  RadialBarChart,
  RadialBar,
  ResponsiveContainer,
  PolarAngleAxis,
} from 'recharts'
import { clsx } from 'clsx'

function getColor(value) {
  if (value >= 90) return '#22c55e'
  if (value >= 75) return '#f59e0b'
  if (value >= 60) return '#f97316'
  return '#ef4444'
}

export function AccuracyGauge({ value = 0, label = 'Accuracy', size = 180, showValue = true }) {
  const clampedValue = Math.min(100, Math.max(0, value))
  const color = getColor(clampedValue)

  const data = [
    { value: clampedValue, fill: color },
  ]

  return (
    <div className="flex flex-col items-center">
      <div className="relative" style={{ width: size, height: size }}>
        <ResponsiveContainer width="100%" height="100%">
          <RadialBarChart
            cx="50%"
            cy="50%"
            innerRadius="65%"
            outerRadius="90%"
            startAngle={225}
            endAngle={-45}
            barSize={12}
            data={data}
          >
            <PolarAngleAxis
              type="number"
              domain={[0, 100]}
              angleAxisId={0}
              tick={false}
            />
            {/* Background track */}
            <RadialBar
              background={{ fill: '#1e293b' }}
              dataKey="value"
              cornerRadius={6}
              angleAxisId={0}
            />
          </RadialBarChart>
        </ResponsiveContainer>

        {/* Center text */}
        {showValue && (
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span
              className="text-2xl font-bold tabular-nums"
              style={{ color }}
            >
              {clampedValue.toFixed(1)}%
            </span>
            <span className="text-xs text-slate-500 mt-0.5">{label}</span>
          </div>
        )}
      </div>

      {/* Tick marks */}
      <div className="flex items-center justify-between w-full mt-1 px-4">
        <span className="text-xs text-slate-600">0%</span>
        <span className="text-xs text-slate-600">50%</span>
        <span className="text-xs text-slate-600">100%</span>
      </div>
    </div>
  )
}

export function MultiGauge({ metrics = [] }) {
  return (
    <div className="flex items-center justify-around gap-4 flex-wrap">
      {metrics.map((metric) => (
        <AccuracyGauge
          key={metric.label}
          value={metric.value}
          label={metric.label}
          size={140}
        />
      ))}
    </div>
  )
}

export default AccuracyGauge
