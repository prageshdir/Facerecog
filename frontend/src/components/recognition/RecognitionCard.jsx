import { User, Camera, Clock, Eye } from 'lucide-react'
import { clsx } from 'clsx'
import { ConfidenceBar } from './ConfidenceBar.jsx'
import { Badge } from '../ui/Badge.jsx'
import { formatRelativeTime } from '../../utils/formatters.js'
import { getPersonPhoto } from '../../services/api.js'

export function RecognitionCard({ result, onClick, compact = false }) {
  const {
    person_id,
    person_name,
    face_confidence,
    gait_confidence,
    fusion_confidence,
    timestamp,
    camera_id,
    status,
    recognition_type,
    frame_image,
  } = result

  const isIdentified = status === 'identified' && person_id
  const isUnknown = !person_id || status === 'unknown'

  const photoSrc = isIdentified ? getPersonPhoto(person_id) : null

  if (compact) {
    return (
      <div
        className={clsx(
          'flex items-center gap-3 p-3 rounded-lg border transition-all duration-150',
          'hover:bg-slate-700/40 cursor-pointer',
          isIdentified
            ? 'border-success-500/20 bg-success-500/5'
            : 'border-danger-500/20 bg-danger-500/5'
        )}
        onClick={onClick}
      >
        {/* Avatar */}
        <div className={clsx(
          'w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0 overflow-hidden',
          isIdentified ? 'bg-success-500/20' : 'bg-slate-700'
        )}>
          {photoSrc ? (
            <img src={photoSrc} alt={person_name} className="w-full h-full object-cover" onError={(e) => { e.target.style.display = 'none' }} />
          ) : (
            <User size={16} className={isIdentified ? 'text-success-400' : 'text-slate-500'} />
          )}
        </div>

        {/* Info */}
        <div className="flex-1 min-w-0">
          <p className={clsx(
            'text-sm font-medium truncate',
            isIdentified ? 'text-white' : 'text-slate-400'
          )}>
            {person_name || 'Unknown Person'}
          </p>
          <div className="flex items-center gap-2 mt-0.5">
            <span className="text-2xs text-slate-500">{camera_id}</span>
            <span className="text-2xs text-slate-600">•</span>
            <span className="text-2xs text-slate-500">{formatRelativeTime(timestamp)}</span>
          </div>
        </div>

        {/* Confidence */}
        <div className="flex-shrink-0 text-right">
          <span className={clsx(
            'text-sm font-bold tabular-nums',
            (fusion_confidence || face_confidence) >= 0.85 ? 'text-success-400' :
            (fusion_confidence || face_confidence) >= 0.65 ? 'text-warning-400' : 'text-danger-400'
          )}>
            {((fusion_confidence ?? face_confidence ?? 0) * 100).toFixed(0)}%
          </span>
          <Badge
            variant={isIdentified ? 'identified' : 'unknown'}
            size="sm"
            className="mt-1 block"
          >
            {isIdentified ? 'ID' : 'UNK'}
          </Badge>
        </div>
      </div>
    )
  }

  return (
    <div
      className={clsx(
        'bg-slate-800/60 border rounded-xl overflow-hidden',
        'hover:bg-slate-800/80 transition-all duration-200',
        isIdentified ? 'border-success-500/20' : 'border-slate-700/60',
        onClick && 'cursor-pointer'
      )}
      onClick={onClick}
    >
      {/* Frame image thumbnail */}
      {frame_image && (
        <div className="relative h-28 bg-slate-900 overflow-hidden">
          <img
            src={`data:image/jpeg;base64,${frame_image}`}
            alt="Recognition frame"
            className="w-full h-full object-cover"
          />
          <div className="absolute top-2 right-2">
            <Badge variant={isIdentified ? 'success' : 'danger'} size="sm">
              {recognition_type?.toUpperCase() || 'FUSION'}
            </Badge>
          </div>
        </div>
      )}

      <div className="p-4">
        {/* Person info header */}
        <div className="flex items-center gap-3 mb-4">
          <div className={clsx(
            'w-12 h-12 rounded-xl flex items-center justify-center overflow-hidden flex-shrink-0',
            isIdentified ? 'bg-success-500/20 ring-1 ring-success-500/30' : 'bg-slate-700'
          )}>
            {photoSrc ? (
              <img src={photoSrc} alt={person_name} className="w-full h-full object-cover" onError={(e) => { e.target.parentElement.innerHTML = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="w-6 h-6 text-slate-500"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>' }} />
            ) : (
              <User size={22} className={isIdentified ? 'text-success-400' : 'text-slate-500'} />
            )}
          </div>
          <div className="flex-1 min-w-0">
            <p className="text-sm font-semibold text-white truncate">
              {person_name || 'Unknown Person'}
            </p>
            {person_id && (
              <p className="text-xs text-slate-500 mt-0.5">ID: {person_id}</p>
            )}
          </div>
          <Badge
            variant={isIdentified ? 'identified' : 'unknown'}
            size="sm"
            dot
          >
            {isIdentified ? 'Identified' : 'Unknown'}
          </Badge>
        </div>

        {/* Confidence scores */}
        <div className="space-y-2.5 mb-4">
          {face_confidence !== null && face_confidence !== undefined && (
            <ConfidenceBar score={face_confidence} label="Face" height="sm" />
          )}
          {gait_confidence !== null && gait_confidence !== undefined && (
            <ConfidenceBar score={gait_confidence} label="Gait" height="sm" />
          )}
          {fusion_confidence !== null && fusion_confidence !== undefined && (
            <ConfidenceBar score={fusion_confidence} label="Fusion" height="sm" />
          )}
        </div>

        {/* Metadata */}
        <div className="flex items-center justify-between text-xs text-slate-500 pt-3 border-t border-slate-700/50">
          <div className="flex items-center gap-1.5">
            <Camera size={11} />
            <span>{camera_id || 'CAM-001'}</span>
          </div>
          <div className="flex items-center gap-1.5">
            <Clock size={11} />
            <span>{formatRelativeTime(timestamp)}</span>
          </div>
          {onClick && (
            <button className="flex items-center gap-1 text-primary-400 hover:text-primary-300">
              <Eye size={11} />
              <span>Details</span>
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

export default RecognitionCard
