import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ScanFace, Eye, EyeOff, Lock, User, Shield, AlertCircle } from 'lucide-react'
import { clsx } from 'clsx'
import useAuthStore from '../store/authStore.js'

export default function LoginPage() {
  const navigate = useNavigate()
  const { login } = useAuthStore()

  const [form, setForm] = useState({ username: '', password: '' })
  const [showPassword, setShowPassword] = useState(false)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: e.target.value })
    setError(null)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!form.username.trim() || !form.password.trim()) {
      setError('Please enter your username and password.')
      return
    }

    setIsLoading(true)
    setError(null)

    try {
      await login(form)
      navigate('/dashboard', { replace: true })
    } catch (err) {
      const msg = err?.response?.data?.detail || err?.response?.data?.message || 'Invalid credentials. Please try again.'
      setError(msg)
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 flex items-center justify-center p-4 relative overflow-hidden">
      {/* Background decoration */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-40 -right-40 w-96 h-96 rounded-full bg-primary-600/10 blur-3xl" />
        <div className="absolute -bottom-40 -left-40 w-96 h-96 rounded-full bg-accent-500/10 blur-3xl" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[800px] h-[800px] rounded-full bg-primary-900/20 blur-3xl" />
        {/* Grid pattern */}
        <div className="absolute inset-0 camera-grid-overlay opacity-30" />
      </div>

      <div className="w-full max-w-md relative z-10">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-gradient-to-br from-primary-600 to-accent-500 shadow-glow-blue mb-4">
            <ScanFace size={32} className="text-white" />
          </div>
          <h1 className="text-3xl font-bold text-white">FaceGait AI</h1>
          <p className="text-slate-400 mt-2 text-sm">Deep Learning Surveillance System</p>
          <div className="flex items-center justify-center gap-2 mt-3">
            <Shield size={12} className="text-accent-400" />
            <span className="text-xs text-accent-400 font-medium">Secure Access Portal</span>
          </div>
        </div>

        {/* Login card */}
        <div className="bg-slate-800/70 backdrop-blur-xl border border-slate-700/60 rounded-2xl p-8 shadow-2xl">
          <h2 className="text-xl font-semibold text-white mb-6">Sign In</h2>

          <form onSubmit={handleSubmit} className="space-y-5">
            {/* Error message */}
            {error && (
              <div className="flex items-start gap-3 p-3.5 rounded-xl bg-danger-500/10 border border-danger-500/20">
                <AlertCircle size={16} className="text-danger-400 flex-shrink-0 mt-0.5" />
                <p className="text-sm text-danger-400">{error}</p>
              </div>
            )}

            {/* Username */}
            <div>
              <label htmlFor="username" className="block text-sm font-medium text-slate-300 mb-1.5">
                Username
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none">
                  <User size={16} className="text-slate-500" />
                </div>
                <input
                  id="username"
                  name="username"
                  type="text"
                  autoComplete="username"
                  autoFocus
                  value={form.username}
                  onChange={handleChange}
                  placeholder="Enter your username"
                  className={clsx(
                    'w-full pl-10 pr-4 py-3 bg-slate-900/80 border rounded-xl text-white placeholder-slate-500 text-sm',
                    'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent',
                    'transition-all duration-200',
                    error ? 'border-danger-500/50' : 'border-slate-600 hover:border-slate-500'
                  )}
                />
              </div>
            </div>

            {/* Password */}
            <div>
              <label htmlFor="password" className="block text-sm font-medium text-slate-300 mb-1.5">
                Password
              </label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none">
                  <Lock size={16} className="text-slate-500" />
                </div>
                <input
                  id="password"
                  name="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={form.password}
                  onChange={handleChange}
                  placeholder="Enter your password"
                  className={clsx(
                    'w-full pl-10 pr-12 py-3 bg-slate-900/80 border rounded-xl text-white placeholder-slate-500 text-sm',
                    'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent',
                    'transition-all duration-200',
                    error ? 'border-danger-500/50' : 'border-slate-600 hover:border-slate-500'
                  )}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute inset-y-0 right-0 pr-3.5 flex items-center text-slate-500 hover:text-slate-300 transition-colors"
                >
                  {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </div>

            {/* Remember me */}
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  className="w-4 h-4 rounded border-slate-600 bg-slate-800 text-primary-600 focus:ring-primary-500 focus:ring-offset-slate-900"
                />
                <span className="text-sm text-slate-400">Remember me</span>
              </label>
              <button
                type="button"
                className="text-sm text-primary-400 hover:text-primary-300 transition-colors"
              >
                Forgot password?
              </button>
            </div>

            {/* Submit */}
            <button
              type="submit"
              disabled={isLoading}
              className={clsx(
                'w-full py-3 px-4 rounded-xl font-semibold text-white text-sm',
                'bg-gradient-to-r from-primary-600 to-primary-500',
                'hover:from-primary-500 hover:to-primary-400',
                'focus:outline-none focus:ring-2 focus:ring-primary-500 focus:ring-offset-2 focus:ring-offset-slate-900',
                'transition-all duration-200 shadow-lg hover:shadow-glow-blue',
                'disabled:opacity-60 disabled:cursor-not-allowed disabled:pointer-events-none'
              )}
            >
              {isLoading ? (
                <span className="flex items-center justify-center gap-2">
                  <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Authenticating...
                </span>
              ) : (
                'Sign In'
              )}
            </button>
          </form>

          {/* Demo credentials */}
          <div className="mt-6 p-3.5 rounded-xl bg-slate-900/60 border border-slate-700/60">
            <p className="text-xs font-medium text-slate-400 mb-2">Demo Credentials:</p>
            <div className="space-y-1">
              <p className="text-xs text-slate-500 font-mono">Admin: <span className="text-slate-300">admin / admin123</span></p>
              <p className="text-xs text-slate-500 font-mono">Operator: <span className="text-slate-300">operator / op123</span></p>
            </div>
          </div>
        </div>

        {/* Footer */}
        <p className="text-center text-xs text-slate-600 mt-6">
          FaceGait AI Surveillance v1.0 · Deep Learning Recognition System
        </p>
      </div>
    </div>
  )
}
