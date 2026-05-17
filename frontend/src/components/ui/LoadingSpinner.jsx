import { clsx } from 'clsx'

const SIZE_MAP = {
  xs: 'w-3 h-3 border',
  sm: 'w-4 h-4 border-2',
  md: 'w-6 h-6 border-2',
  lg: 'w-8 h-8 border-2',
  xl: 'w-12 h-12 border-4',
}

export function LoadingSpinner({ size = 'md', text, className, center = false }) {
  const spinner = (
    <div className={clsx('inline-flex items-center gap-2', className)}>
      <div
        className={clsx(
          'rounded-full border-slate-600 border-t-primary-500 animate-spin',
          SIZE_MAP[size] || SIZE_MAP.md
        )}
      />
      {text && <span className="text-sm text-slate-400">{text}</span>}
    </div>
  )

  if (center) {
    return (
      <div className="flex items-center justify-center w-full h-full min-h-[100px]">
        {spinner}
      </div>
    )
  }

  return spinner
}

export function PageLoader({ text = 'Loading...' }) {
  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-slate-950">
      <div className="flex flex-col items-center gap-4">
        <div className="relative">
          <div className="w-16 h-16 rounded-full border-4 border-slate-700 border-t-primary-500 animate-spin" />
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-8 h-8 rounded-full border-2 border-slate-600 border-t-accent-500 animate-spin" style={{ animationDirection: 'reverse', animationDuration: '0.8s' }} />
          </div>
        </div>
        <p className="text-slate-400 text-sm font-medium">{text}</p>
      </div>
    </div>
  )
}

export function SkeletonLine({ width = 'full', height = 4, className }) {
  return (
    <div
      className={clsx(
        'animate-pulse bg-slate-700 rounded',
        `h-${height}`,
        width === 'full' ? 'w-full' : `w-${width}`,
        className
      )}
    />
  )
}

export function SkeletonCard({ rows = 3, className }) {
  return (
    <div className={clsx('bg-slate-800/60 border border-slate-700/60 rounded-xl p-5 space-y-3', className)}>
      <SkeletonLine height={5} width="1/3" />
      {Array.from({ length: rows }).map((_, i) => (
        <SkeletonLine key={i} height={4} width={i === rows - 1 ? '2/3' : 'full'} />
      ))}
    </div>
  )
}

export default LoadingSpinner
