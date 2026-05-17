import { create } from 'zustand'
import { persist } from 'zustand/middleware'

const useAuthStore = create(
  persist(
    (set, get) => ({
      user: null,
      token: null,
      isAuthenticated: false,

      login: async (credentials) => {
        const { default: api } = await import('../services/api.js')
        const response = await api.login(credentials.username, credentials.password)
        const { access_token, user } = response.data
        set({
          token: access_token,
          user,
          isAuthenticated: true,
        })
        return response.data
      },

      logout: () => {
        set({
          user: null,
          token: null,
          isAuthenticated: false,
        })
        // Clear any cached query data
        window.location.href = '/login'
      },

      updateUser: (userData) => {
        set((state) => ({
          user: { ...state.user, ...userData },
        }))
      },

      getAuthHeader: () => {
        const token = get().token
        if (!token) return {}
        return { Authorization: `Bearer ${token}` }
      },

      isAdmin: () => {
        const user = get().user
        return user?.role === 'admin' || user?.is_admin === true
      },
    }),
    {
      name: 'facegait-auth',
      partialize: (state) => ({
        user: state.user,
        token: state.token,
        isAuthenticated: state.isAuthenticated,
      }),
    }
  )
)

export default useAuthStore
