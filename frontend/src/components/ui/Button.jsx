import { clsx } from 'clsx'
import LoadingSpinner from './LoadingSpinner.jsx'

const VARIANT_STYLES = {
  primary:   'bg-primary-600 hover:bg-primary-500 active:bg-primary-700 text-white shadow-sm hover:shadow-glow-blue',
  secondary: 'bg-slate-700 hover:bg-slate-600 active:bg-slate-800 text-slate-100 border border-slate-600 hover:border-slate-500',
  danger:    'bg-danger-600 hover:bg-danger-500 active:bg-danger-700 text-white shadow-sm hover:shadow-glow-red',
  success:   'bg-success-600 hover:bg-success-500 active:bg-success-700 text-white shadow-sm',
  ghost:     'hover:bg-slate-700/60 active:bg-slate-700 text-slate-300 hover:text-white',
  outline:   'border border-primary-500 text-primary-400 hover:bg-primary-500/10 active:bg-primary-500/20',
  'outline-danger': 'border border-danger-500 text-danger-400 hover:bg-danger-500/10',
  link:      'text-primary-400 hover:text-primary-300 underline-offset-4 hover:underline p-0 h-auto',
  icon:      'hover:bg-slate-700/60 active:bg-slate-700 text-slate-400 hover:text-white',
}

const SIZE_STYLES = {
  xs: 'px-2 py-1 text-xs rounded-md',
  sm: 'px-3 py-1.5 text-sm rounded-lg',
  md: 'px-4 py-2 text-sm rounded-lg',
  lg: 'px-5 py-2.5 text-base rounded-lg',
  xl: 'px-6 py-3 text-base rounded-xl',
  icon: 'p-2 rounded-lg',
  'icon-sm': 'p-1.5 rounded-md',
}

export function Button({
  children,
  variant = 'primary',
  size = 'md',
  loading = false,
  disabled = false,
  icon: Icon,
  iconRight: IconRight,
  className,
  type = 'button',
  ...props
}) {
  const isDisabled = disabled || loading

  return (
    <button
      type={type}
      disabled={isDisabled}
      className={clsx(
        'inline-flex items-center justify-center gap-2 font-medium',
        'transition-all duration-150',
        'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-2 focus:ring-offset-slate-900',
        'disabled:opacity-50 disabled:cursor-not-allowed disabled:pointer-events-none',
        VARIANT_STYLES[variant] || VARIANT_STYLES.primary,
        variant === 'icon' ? SIZE_STYLES.icon : SIZE_STYLES[size] || SIZE_STYLES.md,
        className
      )}
      {...props}
    >
      {loading ? (
        <LoadingSpinner size="sm" />
      ) : Icon ? (
        <Icon size={size === 'xs' || size === 'sm' ? 14 : size === 'lg' || size === 'xl' ? 18 : 16} />
      ) : null}
      {children}
      {IconRight && !loading && (
        <IconRight size={size === 'xs' || size === 'sm' ? 14 : 16} />
      )}
    </button>
  )
}

export function IconButton({ icon: Icon, size = 'md', tooltip, className, ...props }) {
  return (
    <button
      title={tooltip}
      className={clsx(
        'inline-flex items-center justify-center rounded-lg',
        'transition-all duration-150',
        'text-slate-400 hover:text-white hover:bg-slate-700/60',
        'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-1 focus:ring-offset-slate-900',
        'disabled:opacity-50 disabled:cursor-not-allowed',
        size === 'sm' ? 'p-1.5' : size === 'lg' ? 'p-3' : 'p-2',
        className
      )}
      {...props}
    >
      <Icon size={size === 'sm' ? 14 : size === 'lg' ? 20 : 16} />
    </button>
  )
}

export default Button
