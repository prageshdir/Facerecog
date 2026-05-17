import { clsx } from 'clsx'

export function Card({ children, className, hover = false, glow = false, onClick, ...props }) {
  return (
    <div
      className={clsx(
        'bg-slate-800/60 border border-slate-700/60 rounded-xl backdrop-blur-sm',
        hover && 'hover:bg-slate-800/80 hover:border-slate-600/80 transition-all duration-200 cursor-pointer',
        glow && 'shadow-glow-blue',
        onClick && 'cursor-pointer',
        className
      )}
      onClick={onClick}
      {...props}
    >
      {children}
    </div>
  )
}

export function CardHeader({ children, className, ...props }) {
  return (
    <div
      className={clsx('px-5 py-4 border-b border-slate-700/60 flex items-center justify-between', className)}
      {...props}
    >
      {children}
    </div>
  )
}

export function CardTitle({ children, className, ...props }) {
  return (
    <h3
      className={clsx('text-base font-semibold text-slate-100', className)}
      {...props}
    >
      {children}
    </h3>
  )
}

export function CardBody({ children, className, ...props }) {
  return (
    <div className={clsx('px-5 py-4', className)} {...props}>
      {children}
    </div>
  )
}

export function CardFooter({ children, className, ...props }) {
  return (
    <div
      className={clsx('px-5 py-3 border-t border-slate-700/60 flex items-center justify-between', className)}
      {...props}
    >
      {children}
    </div>
  )
}

export default Card
