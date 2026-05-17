import { create } from 'zustand'

const useAlertStore = create((set, get) => ({
  alerts: [],
  unreadCount: 0,

  addAlert: (alert) => {
    set((state) => {
      const exists = state.alerts.find((a) => a.id === alert.id)
      if (exists) return state

      const newAlerts = [
        {
          ...alert,
          read: false,
          receivedAt: new Date().toISOString(),
        },
        ...state.alerts,
      ].slice(0, 100) // Keep max 100 alerts in memory

      return {
        alerts: newAlerts,
        unreadCount: state.unreadCount + 1,
      }
    })
  },

  markAsRead: (id) => {
    set((state) => {
      const alerts = state.alerts.map((a) =>
        a.id === id ? { ...a, read: true } : a
      )
      const unreadCount = alerts.filter((a) => !a.read).length
      return { alerts, unreadCount }
    })
  },

  markAllAsRead: () => {
    set((state) => ({
      alerts: state.alerts.map((a) => ({ ...a, read: true })),
      unreadCount: 0,
    }))
  },

  resolveAlert: (id) => {
    set((state) => {
      const alerts = state.alerts.map((a) =>
        a.id === id ? { ...a, status: 'resolved', read: true } : a
      )
      const unreadCount = alerts.filter((a) => !a.read).length
      return { alerts, unreadCount }
    })
  },

  removeAlert: (id) => {
    set((state) => {
      const alerts = state.alerts.filter((a) => a.id !== id)
      const unreadCount = alerts.filter((a) => !a.read).length
      return { alerts, unreadCount }
    })
  },

  clearAll: () => {
    set({ alerts: [], unreadCount: 0 })
  },

  setAlerts: (alerts) => {
    const formattedAlerts = alerts.map((a) => ({ ...a, read: a.status === 'resolved' }))
    const unreadCount = formattedAlerts.filter((a) => !a.read).length
    set({ alerts: formattedAlerts, unreadCount })
  },

  getActiveAlerts: () => {
    return get().alerts.filter((a) => a.status !== 'resolved')
  },

  getCriticalAlerts: () => {
    return get().alerts.filter((a) => a.severity === 'critical' && a.status !== 'resolved')
  },
}))

export default useAlertStore
