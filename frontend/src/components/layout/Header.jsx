import { useState, useRef, useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import { Moon, Sun, Wifi, WifiOff, ChevronDown, User, Settings, LogOut, Shield } from 'lucide-react'
import { clsx } from 'clsx'
import AlertBell from '../alerts/AlertBell.jsx'
import useAuthStore from '../../store/authStore.js'
import useWebSocket from '../../hooks/useWebSocket.js'
import { getInitials } from '../../utils/formatters.js'

const PAGE_TITLES = {
  '/dashboard':   'Dashboard',
  '/live':        'Live Monitor',
  '/persons':     'Person Management',
  '/recognition': 'Recognition History',
  '/alerts':      'Alerts',
  '/analytics':   'Analytics',
  '/training':    'Model Training',
  '/settings':    'Settings',
}

export function Header({ onAlertClick, isDark, onToggleDark }) {
  const location = useLocation()
  const { user, logout, isAdmin } = useAuthStore()
  const { isConnected } = useWebSocket({ autoConnect: false })
  const [showUserMenu, setShowUserMenu] = useState(false)
  const menuRef = useRef(null)

  const pageTitle = PAGE_TITLES[location.pathname] || 'FaceGait AI'
  const admin = isAdmin()

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (menuRef.current && !menuRef.current.contains(e.target)) {
        setShowUserMenu(false)
      }
    }
    document.addEventListener('mousedown', handleClickOutside)
    return () => document.removeEventListener('mousedown', handleClickOutside)
  }, [])

  return (
    <header className="flex items-center justify-between px-6 py-3.5 bg-slate-900/80 backdrop-blur-sm border-b border-slate-700/60 flex-shrink-0">
      {/* Page title */}
      <div>
        <h1 className="text-lg font-bold text-white">{pageTitle}</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          {new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' })}
        </p>
      </div>

      {/* Right section */}
      <div className="flex items-center gap-2">
        {/* System status */}
        <div className={clsx(
          'flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium',
          isConnected
            ? 'bg-success-500/10 border-success-500/20 text-success-400'
            : 'bg-slate-700/50 border-slate-600/50 text-slate-400'
        )}>
          {isConnected ? (
            <Wifi size={13} />
          ) : (
            <WifiOff size={13} />
          )}
          <span className="hidden sm:inline">
            {isConnected ? 'Connected' : 'Offline'}
          </span>
        </div>

        {/* Dark mode toggle */}
        <button
          onClick={onToggleDark}
          className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-700/60 transition-all"
          title={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {isDark ? <Sun size={18} /> : <Moon size={18} />}
        </button>

        {/* Alert bell */}
        <AlertBell onClick={onAlertClick} />

        {/* User menu */}
        <div className="relative" ref={menuRef}>
          <button
            onClick={() => setShowUserMenu((v) => !v)}
            className={clsx(
              'flex items-center gap-2 px-2.5 py-1.5 rounded-lg transition-all',
              'text-slate-300 hover:text-white hover:bg-slate-700/60',
              showUserMenu && 'bg-slate-700/60'
            )}
          >
            <div className="w-7 h-7 rounded-full bg-gradient-to-br from-primary-600 to-accent-500 flex items-center justify-center text-xs font-bold text-white">
              {getInitials(user?.full_name || user?.username || 'U')}
            </div>
            <span className="text-sm font-medium hidden md:block truncate max-w-[100px]">
              {user?.username || 'User'}
            </span>
            <ChevronDown
              size={14}
              className={clsx('transition-transform hidden md:block', showUserMenu && 'rotate-180')}
            />
          </button>

          {/* Dropdown */}
          {showUserMenu && (
            <div className="absolute right-0 top-full mt-2 w-52 bg-slate-800 border border-slate-700 rounded-xl shadow-2xl z-50 py-1 animate-slide-down">
              {/* User info */}
              <div className="px-4 py-3 border-b border-slate-700/60">
                <div className="flex items-center gap-3">
                  <div className="w-9 h-9 rounded-full bg-gradient-to-br from-primary-600 to-accent-500 flex items-center justify-center text-sm font-bold text-white">
                    {getInitials(user?.full_name || user?.username || 'U')}
                  </div>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-semibold text-white truncate">
                      {user?.full_name || user?.username}
                    </p>
                    <div className="flex items-center gap-1">
                      {admin && <Shield size={9} className="text-primary-400" />}
                      <p className="text-xs text-slate-500 capitalize">{user?.role || 'viewer'}</p>
                    </div>
                  </div>
                </div>
                {user?.email && (
                  <p className="text-xs text-slate-500 mt-2 truncate">{user.email}</p>
                )}
              </div>

              {/* Menu items */}
              <div className="py-1">
                <button
                  onClick={() => { setShowUserMenu(false) }}
                  className="flex items-center gap-3 w-full px-4 py-2.5 text-sm text-slate-300 hover:text-white hover:bg-slate-700/50 transition-colors"
                >
                  <User size={15} />
                  Profile
                </button>
                {admin && (
                  <button
                    onClick={() => { setShowUserMenu(false) }}
                    className="flex items-center gap-3 w-full px-4 py-2.5 text-sm text-slate-300 hover:text-white hover:bg-slate-700/50 transition-colors"
                  >
                    <Settings size={15} />
                    Settings
                  </button>
                )}
              </div>

              <div className="border-t border-slate-700/60 pt-1">
                <button
                  onClick={() => { setShowUserMenu(false); logout() }}
                  className="flex items-center gap-3 w-full px-4 py-2.5 text-sm text-danger-400 hover:text-danger-300 hover:bg-danger-500/10 transition-colors"
                >
                  <LogOut size={15} />
                  Sign Out
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}

export default Header
