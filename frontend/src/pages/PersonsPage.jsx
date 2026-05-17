import { useState, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { UserPlus, Search, Trash2, Edit, User } from 'lucide-react'
import { useDropzone } from 'react-dropzone'
import toast from 'react-hot-toast'
import * as api from '../services/api'

function PersonCard({ person, onDelete }) {
  const initials = person.name.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2)
  const statusColor = { active: 'bg-green-500', inactive: 'bg-slate-500', unknown: 'bg-amber-500' }

  return (
    <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5 hover:border-slate-600 transition-colors group">
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          {person.photo_path ? (
            <img src={`/api${person.photo_path}`} alt={person.name}
              className="w-12 h-12 rounded-full object-cover border-2 border-slate-600" />
          ) : (
            <div className="w-12 h-12 rounded-full bg-blue-600/20 border-2 border-blue-500/30 flex items-center justify-center">
              <span className="text-blue-400 font-bold text-sm">{initials}</span>
            </div>
          )}
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold text-white text-sm">{person.name}</span>
              <span className={`w-1.5 h-1.5 rounded-full ${statusColor[person.status] || 'bg-slate-500'}`} />
            </div>
            {person.employee_id && <p className="text-xs text-slate-500 font-mono">{person.employee_id}</p>}
          </div>
        </div>
        <button onClick={() => onDelete(person.id)}
          className="opacity-0 group-hover:opacity-100 p-1.5 text-red-400 hover:bg-red-500/10 rounded-lg transition-all">
          <Trash2 size={13} />
        </button>
      </div>
      <div className="mt-3 pt-3 border-t border-slate-700/40 space-y-1">
        {person.department && <p className="text-xs text-slate-400">{person.department}</p>}
        {person.role && <p className="text-xs text-slate-500">{person.role}</p>}
      </div>
    </div>
  )
}

function AddPersonModal({ onClose, onSuccess }) {
  const [form, setForm] = useState({ name: '', employee_id: '', department: '', role: '', notes: '' })
  const [photo, setPhoto] = useState(null)
  const [submitting, setSubmitting] = useState(false)

  const onDrop = useCallback(files => {
    if (files[0]) setPhoto(files[0])
  }, [])
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop, accept: { 'image/*': ['.jpg', '.jpeg', '.png'] }, maxFiles: 1
  })

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!form.name.trim()) { toast.error('Name is required'); return }
    setSubmitting(true)
    try {
      const fd = new FormData()
      Object.entries(form).forEach(([k, v]) => v && fd.append(k, v))
      if (photo) fd.append('photo', photo)
      await api.addPerson(fd)
      toast.success(`${form.name} added successfully`)
      onSuccess()
      onClose()
    } catch (err) {
      toast.error(err.response?.data?.detail || 'Failed to add person')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-2xl w-full max-w-md">
        <div className="flex items-center justify-between p-5 border-b border-slate-700/60">
          <h2 className="text-base font-semibold text-white">Add New Person</h2>
          <button onClick={onClose} className="text-slate-400 hover:text-white transition-colors">✕</button>
        </div>
        <form onSubmit={handleSubmit} className="p-5 space-y-4">
          {/* Photo dropzone */}
          <div {...getRootProps()} className={`border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-colors ${isDragActive ? 'border-blue-500 bg-blue-500/5' : 'border-slate-700 hover:border-slate-600'}`}>
            <input {...getInputProps()} />
            {photo ? (
              <div className="space-y-1">
                <img src={URL.createObjectURL(photo)} alt="preview" className="w-20 h-20 rounded-full object-cover mx-auto" />
                <p className="text-xs text-green-400">{photo.name}</p>
              </div>
            ) : (
              <div className="space-y-1">
                <User size={24} className="text-slate-600 mx-auto" />
                <p className="text-xs text-slate-500">Drop photo here or click to select</p>
              </div>
            )}
          </div>
          {/* Fields */}
          {[
            { key: 'name', label: 'Full Name *', placeholder: 'John Doe' },
            { key: 'employee_id', label: 'Employee ID', placeholder: 'EMP001' },
            { key: 'department', label: 'Department', placeholder: 'Engineering' },
            { key: 'role', label: 'Role / Title', placeholder: 'Software Engineer' },
          ].map(f => (
            <div key={f.key}>
              <label className="block text-xs font-medium text-slate-400 mb-1">{f.label}</label>
              <input
                value={form[f.key]}
                onChange={e => setForm(p => ({ ...p, [f.key]: e.target.value }))}
                placeholder={f.placeholder}
                className="w-full px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-white rounded-lg focus:outline-none focus:border-blue-500 placeholder-slate-600"
              />
            </div>
          ))}
          <div className="flex gap-3 pt-2">
            <button type="button" onClick={onClose}
              className="flex-1 py-2 text-sm text-slate-400 border border-slate-700 rounded-lg hover:bg-slate-800 transition-colors">
              Cancel
            </button>
            <button type="submit" disabled={submitting}
              className="flex-1 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50 transition-colors">
              {submitting ? 'Adding…' : 'Add Person'}
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}

export default function PersonsPage() {
  const queryClient = useQueryClient()
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [page, setPage] = useState(1)
  const [showModal, setShowModal] = useState(false)

  const { data, isLoading } = useQuery({
    queryKey: ['persons', search, statusFilter, page],
    queryFn: () => api.getPersons({ page, limit: 20, search, status: statusFilter }).then(r => r.data),
    keepPreviousData: true,
  })

  const deleteMutation = useMutation({
    mutationFn: api.deletePerson,
    onSuccess: () => { queryClient.invalidateQueries(['persons']); toast.success('Person deleted') },
    onError: () => toast.error('Delete failed'),
  })

  const persons = data?.items || data?.results || (Array.isArray(data) ? data : [])
  const total = data?.total || persons.length

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-white">Persons</h1>
          <p className="text-sm text-slate-400 mt-0.5">{total} registered individuals</p>
        </div>
        <button onClick={() => setShowModal(true)}
          className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors">
          <UserPlus size={14} /> Add Person
        </button>
      </div>

      <div className="flex gap-3">
        <div className="relative flex-1 max-w-xs">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
          <input value={search} onChange={e => { setSearch(e.target.value); setPage(1) }}
            placeholder="Search persons…"
            className="w-full pl-9 pr-3 py-2 text-sm bg-slate-800 border border-slate-700 text-white rounded-lg focus:outline-none focus:border-blue-500 placeholder-slate-600" />
        </div>
        <select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}
          className="px-3 py-2 text-sm bg-slate-800 border border-slate-700 text-slate-300 rounded-lg focus:outline-none focus:border-blue-500">
          <option value="">All Status</option>
          <option value="active">Active</option>
          <option value="inactive">Inactive</option>
        </select>
      </div>

      {isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {[...Array(8)].map((_, i) => <div key={i} className="h-36 bg-slate-800/60 rounded-xl animate-pulse" />)}
        </div>
      ) : persons.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-20 text-slate-600">
          <User size={40} className="mb-3 opacity-30" />
          <p className="text-lg font-medium">No persons found</p>
          <p className="text-sm mt-1">Add your first person to get started</p>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {persons.map(person => (
              <PersonCard key={person.id} person={person}
                onDelete={id => { if (confirm('Delete this person?')) deleteMutation.mutate(id) }} />
            ))}
          </div>
          {total > 20 && (
            <div className="flex items-center justify-center gap-3 pt-2">
              <button disabled={page === 1} onClick={() => setPage(p => p - 1)}
                className="px-3 py-1.5 text-sm text-slate-400 border border-slate-700 rounded-lg disabled:opacity-40 hover:bg-slate-800 transition-colors">
                Previous
              </button>
              <span className="text-sm text-slate-500">Page {page}</span>
              <button disabled={persons.length < 20} onClick={() => setPage(p => p + 1)}
                className="px-3 py-1.5 text-sm text-slate-400 border border-slate-700 rounded-lg disabled:opacity-40 hover:bg-slate-800 transition-colors">
                Next
              </button>
            </div>
          )}
        </>
      )}

      {showModal && (
        <AddPersonModal
          onClose={() => setShowModal(false)}
          onSuccess={() => queryClient.invalidateQueries(['persons'])}
        />
      )}
    </div>
  )
}
