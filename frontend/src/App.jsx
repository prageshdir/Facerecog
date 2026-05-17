import { Routes, Route, Navigate } from 'react-router-dom'
import { Suspense, lazy } from 'react'
import Layout from './components/layout/Layout.jsx'
import { PageLoader } from './components/ui/LoadingSpinner.jsx'
import useAuthStore from './store/authStore.js'

// Lazy load pages for code splitting
const LoginPage              = lazy(() => import('./pages/LoginPage.jsx'))
const DashboardPage          = lazy(() => import('./pages/DashboardPage.jsx'))
const LiveMonitorPage        = lazy(() => import('./pages/LiveMonitorPage.jsx'))
const PersonsPage            = lazy(() => import('./pages/PersonsPage.jsx'))
const RecognitionHistoryPage = lazy(() => import('./pages/RecognitionHistoryPage.jsx'))
const AlertsPage             = lazy(() => import('./pages/AlertsPage.jsx'))
const AnalyticsPage          = lazy(() => import('./pages/AnalyticsPage.jsx'))
const TrainingPage           = lazy(() => import('./pages/TrainingPage.jsx'))
const SettingsPage           = lazy(() => import('./pages/SettingsPage.jsx'))

function ProtectedRoute({ children, adminOnly = false }) {
  const { isAuthenticated, isAdmin } = useAuthStore()

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />
  }

  if (adminOnly && !isAdmin()) {
    return <Navigate to="/dashboard" replace />
  }

  return children
}

export default function App() {
  const { isAuthenticated } = useAuthStore()

  return (
    <Suspense fallback={<PageLoader />}>
      <Routes>
        {/* Public routes */}
        <Route
          path="/login"
          element={
            isAuthenticated
              ? <Navigate to="/dashboard" replace />
              : <LoginPage />
          }
        />

        {/* Protected routes inside layout */}
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <Layout />
            </ProtectedRoute>
          }
        >
          <Route index element={<Navigate to="/dashboard" replace />} />

          <Route path="dashboard"  element={<ProtectedRoute><DashboardPage /></ProtectedRoute>} />
          <Route path="live"       element={<ProtectedRoute><LiveMonitorPage /></ProtectedRoute>} />
          <Route path="persons"    element={<ProtectedRoute><PersonsPage /></ProtectedRoute>} />
          <Route path="recognition"element={<ProtectedRoute><RecognitionHistoryPage /></ProtectedRoute>} />
          <Route path="alerts"     element={<ProtectedRoute><AlertsPage /></ProtectedRoute>} />
          <Route path="analytics"  element={<ProtectedRoute><AnalyticsPage /></ProtectedRoute>} />
          <Route path="training"   element={<ProtectedRoute adminOnly><TrainingPage /></ProtectedRoute>} />
          <Route path="settings"   element={<ProtectedRoute adminOnly><SettingsPage /></ProtectedRoute>} />
        </Route>

        {/* Catch-all */}
        <Route
          path="*"
          element={
            isAuthenticated
              ? <Navigate to="/dashboard" replace />
              : <Navigate to="/login" replace />
          }
        />
      </Routes>
    </Suspense>
  )
}
