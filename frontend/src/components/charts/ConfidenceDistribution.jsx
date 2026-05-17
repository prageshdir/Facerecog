import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts'

const BINS = [
  { range: '0-10%',  min: 0,   max: 0.1  },
  { range: '10-20%', min: 0.1, max: 0.2  },
  { range: '20-30%', min: 0.2, max: 0.3  },
  { range: '30-40%', min: 0.3, max: 0.4  },
  { range: '40-50%', min: 0.4, max: 0.5  },
  { range: '50-60%', min: 0.5, max: 0.6  },
  { range: '60-70%', min: 0.6, max: 0.7  },
  { range: '70-80%', min: 0.7, max: 0.8  },
  { range: '80-90%', min: 0.8, max: 0.9  },
  { range: '90-100%',min: 0.9, max: 1.0  },
]

function getBinColor(min) {
  if (min >= 0.85) return '#22c55e'
  if (min >= 0.65) return '#f59e0b'
  if (min >= 0.45) return '#f97316'
  return '#ef4444'
}

const CustomTooltip = ({ active, payload }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-slate-800 border border-slate-600 rounded-lg p-3 shadow-xl">
      <p className="text-xs text-slate-300 font-semibold">{payload[0].payload.range}</p>
      <p className="text-xs text-slate-400 mt-1">
        Count: <span className="text-white font-bold">{payload[0].value}</span>
      </p>
    </div>
  )
}

export function ConfidenceDistribution({ data = null, height = 220 }) {
  // If data is raw scores array, bin them
  let chartData
  if (Array.isArray(data) && data.length > 0 && typeof data[0] === 'number') {
    chartData = BINS.map((bin) => ({
      range: bin.range,
      count: data.filter((v) => v >= bin.min && v < bin.max).length,
      min: bin.min,
    }))
  } else if (Array.isArray(data) && data.length > 0 && data[0].range) {
    chartData = data.map((d, i) => ({ ...d, min: BINS[i]?.min ?? 0 }))
  } else {
    // Default demo data
    chartData = BINS.map((bin, i) => ({
      range: bin.range,
      count: Math.floor(Math.random() * 50 * (i > 4 ? i - 2 : i + 1) + 5),
      min: bin.min,
    }))
  }

  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={chartData} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
        <XAxis
          dataKey="range"
          stroke="#334155"
          tick={{ fill: '#64748b', fontSize: 10 }}
          axisLine={{ stroke: '#334155' }}
          tickLine={false}
          angle={-45}
          textAnchor="end"
          height={50}
        />
        <YAxis
          stroke="#334155"
          tick={{ fill: '#64748b', fontSize: 11 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(255,255,255,0.05)' }} />
        <Bar dataKey="count" radius={[3, 3, 0, 0]}>
          {chartData.map((entry, index) => (
            <Cell key={index} fill={getBinColor(entry.min)} fillOpacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export default ConfidenceDistribution
