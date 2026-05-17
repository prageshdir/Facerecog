import { useEffect, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import toast from 'react-hot-toast'
import useAlertStore from '../store/alertStore.js'
import useWebSocket from './useWebSocket.js'
import * as api from '../services/api.js'

/**
 * Custom hook for managing alerts with WebSocket subscription.
 * @param {Object} filters - Query filters
 */
export function useAlerts(filters = {}) {
  const queryClient = useQueryClient()
  const { addAlert, resolveAlert: resolveInStore, alerts, unreadCount } = useAlertStore()
  const { subscribe } = useWebSocket({ autoConnect: true })

  // Fetch alerts from API
  const alertsQuery = useQuery({
    queryKey: ['alerts', filters],
    queryFn: () => api.getAlerts(filters).then((r) => r.data),
    refetchInterval: 30000,
  })

  // Populate store from API data
  useEffect(() => {
    if (alertsQuery.data?.alerts) {
      useAlertStore.getState().setAlerts(alertsQuery.data.alerts)
    }
  }, [alertsQuery.data])

  // Subscribe to WebSocket alerts
  useEffect(() => {
    const unsubscribe = subscribe('alert', (alertData) => {
      addAlert(alertData)

      // Show toast notification based on severity
      const msg = `${alertData.alert_type_label || alertData.type || 'Alert'}: ${alertData.description || ''}`
      switch (alertData.severity) {
        case 'critical':
          toast.error(msg, { duration: 8000, icon: '🚨' })
          break
        case 'high':
          toast.error(msg, { duration: 6000 })
          break
        case 'medium':
          toast(msg, { duration: 4000 })
          break
        default:
          toast(msg, { duration: 3000 })
      }

      // Invalidate alerts query
      queryClient.invalidateQueries({ queryKey: ['alerts'] })
    })

    return unsubscribe
  }, [subscribe, addAlert, queryClient])

  // Resolve alert mutation
  const resolveMutation = useMutation({
    mutationFn: ({ id, note }) => api.resolveAlert(id, note),
    onSuccess: (_, { id }) => {
      resolveInStore(id)
      queryClient.invalidateQueries({ queryKey: ['alerts'] })
      toast.success('Alert resolved')
    },
    onError: () => {
      toast.error('Failed to resolve alert')
    },
  })

  // Bulk resolve mutation
  const bulkResolveMutation = useMutation({
    mutationFn: (ids) => api.resolveAlertsBulk(ids),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['alerts'] })
      toast.success('Alerts resolved')
    },
    onError: () => {
      toast.error('Failed to resolve alerts')
    },
  })

  const resolveAlert = useCallback(
    (id, note = '') => resolveMutation.mutate({ id, note }),
    [resolveMutation]
  )

  const resolveAlertsBulk = useCallback(
    (ids) => bulkResolveMutation.mutate(ids),
    [bulkResolveMutation]
  )

  return {
    alerts,
    unreadCount,
    isLoading: alertsQuery.isLoading,
    isFetching: alertsQuery.isFetching,
    error: alertsQuery.error,
    totalCount: alertsQuery.data?.total || 0,
    resolveAlert,
    resolveAlertsBulk,
    isResolving: resolveMutation.isPending,
    refetch: alertsQuery.refetch,
  }
}

export default useAlerts
