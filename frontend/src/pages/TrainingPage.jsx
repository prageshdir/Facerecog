import { useState, useRef, useCallback } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { useDropzone } from 'react-dropzone'
import { Upload, Play, Square, RefreshCw, CheckCircle, AlertCircle } from 'lucide-react'
import toast from 'react-hot-toast'
import * as api from '../services/api'
import { useWebSocket } from '../hooks/useWebSocket'

const STATUS_CONFIG = {
  pending:   { color: 'text-slate-400', bg: 'bg-slate-500/10', icon: <RefreshCw size={12} className="animate-spin" /> },
  running:   { color: 'text-blue-400',  bg: 'bg-blue-500/10',  icon: <Play size={12} /> },
  completed: { color: 'text-green-400', bg: 'bg-green-500/10', icon: <CheckCircle size={12} /> },
  failed:    { color: 'text-red-400',   bg: 'bg-red-500/10',   icon: <AlertCircle size={12} /> },
}

function TrainingCard({ title, description, jobType, onTrain }) {
  const [config, setConfig] = useState({ epochs: 50, batch_size: 32, learning_rate: 0.001 })

  return (
    <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
      <h3 className="text-sm font-semibold text-white mb-1">{title}</h3>
      <p className="text-xs text-slate-500 mb-5">{description}</p>
      <div className="grid grid-cols-3 gap-3 mb-4">
        {[
          { key: 'epochs', label: 'Epochs', min: 1, max: 500 },
          { key: 'batch_size', label: 'Batch Size', min: 1, max: 128 },
          { key: 'learning_rate', label: 'Learning Rate', min: 0.0001, max: 0.1, step: 0.0001 },
        ].map(({ key, label, min, max, step = 1 }) => (
          <div key={key}>
            <label className="block text-xs text-slate-500 mb-1">{label}</label>
            <input type="number" value={config[key]} min={min} max={max} step={step}
              onChange={e => setConfig(c => ({ ...c, [key]: parseFloat(e.target.value) }))}
              className="w-full px-2 py-1.5 text-sm bg-slate-900 border border-slate-700 text-white rounded-lg focus:outline-none focus:border-blue-500" />
          </div>
        ))}
      </div>
      <button onClick={() => onTrain(jobType, config)}
        className="w-full flex items-center justify-center gap-2 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors">
        <Play size={13} /> Train {title}
      </button>
    </div>
  )
}

export default function TrainingPage() {
  const [logs, setLogs] = useState([])
  const [progress, setProgress] = useState(0)
  const [currentJob, setCurrentJob] = useState(null)
  const [dataset, setDataset] = useState(null)
  const logsEndRef = useRef(null)

  const { data: statusData, refetch: refetchStatus } = useQuery({
    queryKey: ['train-status', currentJob],
    queryFn: () => currentJob ? api.getTrainingStatus(currentJob).then(r => r.data) : Promise.resolve(null),
    enabled: !!currentJob,
    refetchInterval: currentJob ? 3000 : false,
  })

  // Listen for training progress via WebSocket
  useWebSocket({
    onMessage: (msg) => {
      if (msg.type === 'training_progress') {
        const { data } = msg
        if (data.progress !== undefined) setProgress(data.progress)
        if (data.log) {
          setLogs(prev => [...prev.slice(-200), data.log])
          setTimeout(() => logsEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 50)
        }
      }
    }
  })

  const trainMutation = useMutation({
    mutationFn: ({ jobType, config }) =>
      jobType === 'face' ? api.triggerFaceTraining(config) : api.triggerGaitTraining(config),
    onSuccess: (res) => {
      const jobId = res.data?.job_id
      setCurrentJob(jobId)
      setLogs([`[${new Date().toISOString()}] Training job started: ${jobId}`])
      setProgress(0)
      toast.success('Training started')
    },
    onError: () => toast.error('Failed to start training'),
  })

  const onDrop = useCallback(files => { if (files[0]) setDataset(files[0]) }, [])
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop, accept: { 'application/zip': ['.zip'] }, maxFiles: 1
  })

  const handleUploadDataset = async () => {
    if (!dataset) { toast.error('Select a dataset zip first'); return }
    const fd = new FormData()
    fd.append('file', dataset)
    try {
      await api.uploadDataset(fd)
      toast.success('Dataset uploaded')
    } catch {
      toast.error('Upload failed')
    }
  }

  const status = statusData?.status || 'idle'
  const cfg = STATUS_CONFIG[status] || STATUS_CONFIG.pending

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-white">Model Training</h1>
        <p className="text-sm text-slate-400 mt-0.5">Train face and gait recognition models on your dataset</p>
      </div>

      {/* Dataset upload */}
      <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5">
        <h3 className="text-sm font-semibold text-white mb-4">Dataset Upload</h3>
        <div className="flex gap-4">
          <div {...getRootProps()} className={`flex-1 border-2 border-dashed rounded-xl p-6 text-center cursor-pointer transition-colors ${isDragActive ? 'border-blue-500 bg-blue-500/5' : 'border-slate-700 hover:border-slate-600'}`}>
            <input {...getInputProps()} />
            <Upload size={24} className="text-slate-600 mx-auto mb-2" />
            {dataset ? (
              <p className="text-sm text-green-400">{dataset.name}</p>
            ) : (
              <p className="text-sm text-slate-500">Drop dataset .zip or click to browse</p>
            )}
          </div>
          <button onClick={handleUploadDataset}
            className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors self-center">
            Upload
          </button>
        </div>
      </div>

      {/* Training cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <TrainingCard title="Face Recognition" description="Train FaceNet embedding model with ArcFace loss"
          jobType="face" onTrain={(type, cfg) => trainMutation.mutate({ jobType: type, config: cfg })} />
        <TrainingCard title="Gait Recognition" description="Train CNN+LSTM silhouette model with triplet loss"
          jobType="gait" onTrain={(type, cfg) => trainMutation.mutate({ jobType: type, config: cfg })} />
      </div>

      {/* Training progress */}
      {currentJob && (
        <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span className={cfg.color}>{cfg.icon}</span>
              <h3 className="text-sm font-semibold text-white">Training Progress</h3>
              <span className={`text-xs px-2 py-0.5 rounded-full ${cfg.bg} ${cfg.color} capitalize`}>{status}</span>
            </div>
            <span className="text-sm font-mono text-white">{progress}%</span>
          </div>
          <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
            <div className="h-full bg-blue-500 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }} />
          </div>
          {/* Logs console */}
          <div className="bg-slate-950 border border-slate-700/60 rounded-lg p-3 h-48 overflow-y-auto font-mono text-xs text-green-400">
            {logs.length === 0 ? (
              <span className="text-slate-600">Waiting for output…</span>
            ) : (
              logs.map((line, i) => <div key={i}>{line}</div>)
            )}
            <div ref={logsEndRef} />
          </div>
        </div>
      )}
    </div>
  )
}
