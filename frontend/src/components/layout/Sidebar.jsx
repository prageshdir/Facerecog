import { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import {
  LayoutDashboard,
  Monitor,
  Users,
  History,
  Bell,
  BarChart3,
  Brain,
  Settings,
  LogOut,
  ChevronLeft,
  ChevronRight,
  ScanFace,
  Shield,
  User,
} from 'lucide-react'
import { clsx } from 'clsx'
import useAuthStore from '../../store/authStore.js'
import useAlertStore from '../../store/alertStore.js'
import { getInitials } from '../../utils/formatters.js'

const NAV_ITEMS = [
  { to: '/dashboard',    icon: LayoutDashboard, label: 'Dashboard' },
  { to: '/live',         icon: Monitor,         label: 'Live Monitor' },
  { to: '/persons',      icon: Users,           label: 'Persons' },
  { to: '/recognition',  icon: History,         label: 'Recognition History' },
  { to: '/alerts',       icon: Bell,            label: 'Alerts' },
  { to: '/analytics',    icon: BarChart3,       label: 'Analytics' },
  { to: '/training',     icon: Brain,           label: 'Training', adminOnly: true },
  { to: '/settings',     icon: Settings,        label: 'Settings', adminOnly: true },
]

export function Sidebar({ isCollapsed, onToggleCollapse }) {
  const navigate = useNavigate()
  const { user, logout, isAdmin } = useAuthStore()
  const unreadCount = useAlertStore((s) => s.unreadCount)
  const admin = isAdmin()

  return (
    <aside
      className={clsx(
        'flex flex-col h-full bg-slate-900 border-r border-slate-700/60',
        'transition-all duration-300 ease-in-out',
        isCollapsed ? 'w-[68px]' : 'w-[240px]'
      )}
    >
      {/* Logo */}
      <div className={clsx(
        'flex items-center border-b border-slate-700/60 flex-shrink-0',
        isCollapsed ? 'justify-center px-4 py-5' : 'px-5 py-5 gap-3'
      )}>
        <div className="relative flex-shrink-0">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-600 to-accent-500 flex items-center justify-center shadow-glow-blue">
            <ScanFace size={18} className="text-white" />
          </div>
        </div>
        {!isCollapsed && (
          <div>
            <p className="text-sm font-bold text-white leading-none">FaceGait AI</p>
            <p className="text-2xs text-slate-500 mt-0.5">Surveillance System</p>
          </div>
        )}
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-0.5 overflow-y-auto">
        {NAV_ITEMS.map(({ to, icon: Icon, label, adminOnly }) => {
          if (adminOnly && !admin) return null

          return (
            <NavLink
              key={to}
              to={to}
              title={isCollapsed ? label : undefined}
              className={({ isActive }) =>
                clsx(
                  'flex items-center rounded-lg transition-all duration-150',
                  'focus:outline-none focus:ring-2 focus:ring-primary-500/50',
                  isCollapsed ? 'justify-center p-3' : 'gap-3 px-3 py-2.5',
                  isActive
                    ? 'bg-primary-600/15 text-white border border-primary-500/25'
                    : 'text-slate-400 hover:text-white hover:bg-slate-700/50'
                )
              }
            >
              {({ isActive }) => (
                <>
                  <div className="relative flex-shrink-0">
                    <Icon
                      size={18}
                      className={clsx(
                        isActive ? 'text-primary-400' : 'text-current'
                      )}
                    />
                    {to === '/alerts' && unreadCount > 0 && (
                      <span className="absolute -top-1.5 -right-1.5 w-4 h-4 flex items-center justify-center bg-danger-500 text-white text-[9px] font-bold rounded-full leading-none">
                        {unreadCount > 9 ? '9+' : unreadCount}
                      </span>
                    )}
                  </div>
                  {!isCollapsed && (
                    <span className={clsx('text-sm font-medium flex-1', isActive ? 'text-white' : '')}>
                      {label}
                    </span>
                  )}
                  {!isCollapsed && isActive && (
                    <div className="w-1.5 h-1.5 rounded-full bg-primary-400 flex-shrink-0" />
                  )}
                </>
              )}
            </NavLink>
          )
        })}
      </nav>

      {/* Collapse toggle */}
      <div className="px-3 py-2 border-t border-slate-700/60">
        <button
          onClick={onToggleCollapse}
          className={clsx(
            'w-full flex items-center rounded-lg p-2.5 text-slate-500 hover:text-white',
            'hover:bg-slate-700/50 transition-all duration-150',
            isCollapsed ? 'justify-center' : 'gap-3'
          )}
        >
          {isCollapsed ? <ChevronRight size={16} /> : (
            <>
              <ChevronLeft size={16} />
              <span className="text-xs font-medium">Collapse</span>
            </>
          )}
        </button>
      </div>

      {/* User section */}
      <div className={clsx(
        'flex items-center border-t border-slate-700/60 bg-slate-800/50',
        isCollapsed ? 'flex-col gap-2 p-3' : 'gap-3 px-4 py-3'
      )}>
        {/* Avatar */}
        <div className="w-8 h-8 rounded-full bg-gradient-to-br from-primary-600 to-accent-500 flex items-center justify-center flex-shrink-0 text-xs font-bold text-white">
          {getInitials(user?.full_name || user?.username || 'U')}
        </div>

        {!isCollapsed && (
          <div className="flex-1 min-w-0">
            <p className="text-xs font-semibold text-white truncate">
              {user?.full_name || user?.username || 'User'}
            </p>
            <div className="flex items-center gap-1 mt-0.5">
              {admin && (
                <Shield size={9} className="text-primary-400 flex-shrink-0" />
              )}
              <p className="text-2xs text-slate-500 truncate capitalize">
                {user?.role || 'viewer'}
              </p>
            </div>
          </div>
        )}

        {/* Logout */}
        <button
          onClick={logout}
          className="p-1.5 rounded-lg text-slate-500 hover:text-danger-400 hover:bg-danger-500/10 transition-all"
          title="Sign out"
        >
          <LogOut size={14} />
        </button>
      </div>
    </aside>
  )
}

export default Sidebar
