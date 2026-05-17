import { useState, useEffect } from 'react'
import { Outlet } from 'react-router-dom'
import Sidebar from './Sidebar.jsx'
import Header from './Header.jsx'
import { Modal } from '../ui/Modal.jsx'
import { AlertItem } from '../alerts/AlertItem.jsx'
import useAlertStore from '../../store/alertStore.js'
import useWebSocket from '../../hooks/useWebSocket.js'

export function Layout() {
  const [isCollapsed, setIsCollapsed] = useState(false)
  const [isDark, setIsDark] = useState(true)
  const [showAlertsPanel, setShowAlertsPanel] = useState(false)
  const { alerts, unreadCount, markAllAsRead, resolveAlert } = useAlertStore()
  const { subscribe } = useWebSocket({ autoConnect: true })

  // Apply dark/light mode
  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
  }, [isDark])

  const handleAlertClick = () => {
    setShowAlertsPanel(true)
    markAllAsRead()
  }

  const handleResolveAlert = (id) => {
    resolveAlert(id)
  }

  const recentAlerts = alerts.slice(0, 20)

  return (
    <div className="flex h-screen bg-slate-950 overflow-hidden">
      {/* Sidebar */}
      <Sidebar
        isCollapsed={isCollapsed}
        onToggleCollapse={() => setIsCollapsed((v) => !v)}
      />

      {/* Main content */}
      <div className="flex flex-col flex-1 overflow-hidden">
        <Header
          onAlertClick={handleAlertClick}
          isDark={isDark}
          onToggleDark={() => setIsDark((v) => !v)}
        />

        {/* Page content */}
        <main className="flex-1 overflow-y-auto bg-slate-950">
          <div className="p-6 max-w-[1600px] mx-auto animate-fade-in">
            <Outlet />
          </div>
        </main>
      </div>

      {/* Alerts slide-in panel (Modal) */}
      <Modal
        isOpen={showAlertsPanel}
        onClose={() => setShowAlertsPanel(false)}
        title={`Alerts${unreadCount > 0 ? ` (${unreadCount} unread)` : ''}`}
        size="lg"
      >
        {recentAlerts.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 text-slate-500">
            <div className="p-4 rounded-full bg-slate-700/50 mb-3">
              <svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>
              </svg>
            </div>
            <p className="text-sm font-medium">No alerts</p>
            <p className="text-xs text-slate-600 mt-1">The system is running normally</p>
          </div>
        ) : (
          <div className="space-y-2">
            {recentAlerts.map((alert) => (
              <AlertItem
                key={alert.id}
                alert={alert}
                onResolve={handleResolveAlert}
                compact
              />
            ))}
          </div>
        )}
      </Modal>
    </div>
  )
}

export default Layout
