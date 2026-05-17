import { useState, useEffect, useRef } from 'react'
import { Play, Pause, SkipBack, SkipForward, Repeat } from 'lucide-react'
import { clsx } from 'clsx'

export function GaitSequenceViewer({
  frames = [],
  fps = 10,
  autoPlay = false,
  loop = true,
  height = 160,
  label,
  className,
}) {
  const [currentFrame, setCurrentFrame] = useState(0)
  const [isPlaying, setIsPlaying] = useState(autoPlay)
  const [isLooping, setIsLooping] = useState(loop)
  const intervalRef = useRef(null)
  const filmstripRef = useRef(null)

  const frameCount = frames.length
  const interval = Math.floor(1000 / fps)

  // Generate silhouette placeholder frames when no actual frames provided
  const displayFrames = frameCount > 0 ? frames : Array.from({ length: 16 }, (_, i) => null)

  useEffect(() => {
    if (isPlaying && displayFrames.length > 1) {
      intervalRef.current = setInterval(() => {
        setCurrentFrame((prev) => {
          const next = prev + 1
          if (next >= displayFrames.length) {
            if (isLooping) return 0
            setIsPlaying(false)
            return prev
          }
          return next
        })
      }, interval)
    } else {
      clearInterval(intervalRef.current)
    }
    return () => clearInterval(intervalRef.current)
  }, [isPlaying, displayFrames.length, interval, isLooping])

  // Scroll filmstrip to keep current frame visible
  useEffect(() => {
    if (filmstripRef.current) {
      const filmstrip = filmstripRef.current
      const frameWidth = filmstrip.scrollWidth / displayFrames.length
      filmstrip.scrollLeft = Math.max(0, (currentFrame - 3) * frameWidth)
    }
  }, [currentFrame, displayFrames.length])

  const goToPrev = () => {
    setCurrentFrame((prev) => Math.max(0, prev - 1))
  }

  const goToNext = () => {
    setCurrentFrame((prev) => Math.min(displayFrames.length - 1, prev + 1))
  }

  const togglePlay = () => setIsPlaying((p) => !p)
  const toggleLoop = () => setIsLooping((l) => !l)

  const SilhouetteFrame = ({ active, index }) => (
    <div
      className={clsx(
        'flex-shrink-0 w-[calc(var(--frame-height)*0.5)] relative cursor-pointer transition-all duration-100',
        'flex items-center justify-center bg-slate-900 rounded overflow-hidden border',
        active ? 'border-primary-500 ring-1 ring-primary-500' : 'border-slate-700 opacity-60 hover:opacity-80'
      )}
      style={{ '--frame-height': `${height}px`, height: `${height}px` }}
      onClick={() => setCurrentFrame(index)}
    >
      {/* Animated silhouette SVG */}
      <svg
        viewBox="0 0 40 80"
        className={clsx('w-3/4 h-3/4', active ? 'text-accent-400' : 'text-slate-500')}
        fill="currentColor"
      >
        {/* Head */}
        <circle cx="20" cy="10" r="7" />
        {/* Body */}
        <rect x="13" y="18" width="14" height="22" rx="3" />
        {/* Left arm - animated angle based on frame index */}
        <rect
          x="5"
          y="20"
          width="8"
          height="4"
          rx="2"
          transform={`rotate(${-20 + (index % 8) * 10 - 35} 9 22)`}
        />
        {/* Right arm */}
        <rect
          x="27"
          y="20"
          width="8"
          height="4"
          rx="2"
          transform={`rotate(${20 - (index % 8) * 10 + 35} 31 22)`}
        />
        {/* Left leg */}
        <rect
          x="13"
          y="38"
          width="6"
          height="20"
          rx="3"
          transform={`rotate(${-10 + (index % 8) * 5} 16 38)`}
        />
        {/* Right leg */}
        <rect
          x="21"
          y="38"
          width="6"
          height="20"
          rx="3"
          transform={`rotate(${10 - (index % 8) * 5} 24 38)`}
        />
      </svg>

      {/* Frame number */}
      <span className="absolute bottom-1 left-0 right-0 text-center text-[8px] font-mono text-slate-500">
        {index + 1}
      </span>
    </div>
  )

  return (
    <div className={clsx('flex flex-col gap-3', className)}>
      {label && (
        <div className="flex items-center justify-between">
          <span className="text-xs font-medium text-slate-400">{label}</span>
          <span className="text-xs text-slate-500 font-mono">
            Frame {currentFrame + 1}/{displayFrames.length}
          </span>
        </div>
      )}

      {/* Main viewer */}
      <div className={clsx(
        'relative bg-slate-950 rounded-xl overflow-hidden border border-slate-700/60',
        'flex items-center justify-center'
      )} style={{ height: `${height * 1.5}px` }}>
        {/* Current frame display */}
        <div className="flex items-center justify-center w-full h-full p-4">
          {displayFrames[currentFrame] ? (
            <img
              src={`data:image/png;base64,${displayFrames[currentFrame]}`}
              alt={`Gait frame ${currentFrame + 1}`}
              className="max-w-full max-h-full object-contain"
            />
          ) : (
            <svg
              viewBox="0 0 80 160"
              className="h-full text-accent-400/70"
              fill="currentColor"
            >
              <circle cx="40" cy="20" r="14" />
              <rect x="26" y="36" width="28" height="44" rx="6" />
              <rect
                x="8" y="42" width="18" height="8" rx="4"
                transform={`rotate(${-20 + (currentFrame % 8) * 10 - 35} 17 46)`}
              />
              <rect
                x="54" y="42" width="18" height="8" rx="4"
                transform={`rotate(${20 - (currentFrame % 8) * 10 + 35} 63 46)`}
              />
              <rect
                x="26" y="78" width="12" height="40" rx="6"
                transform={`rotate(${-10 + (currentFrame % 8) * 5} 32 78)`}
              />
              <rect
                x="42" y="78" width="12" height="40" rx="6"
                transform={`rotate(${10 - (currentFrame % 8) * 5} 48 78)`}
              />
            </svg>
          )}
        </div>

        {/* Frame counter overlay */}
        <div className="absolute top-2 right-2 bg-black/60 backdrop-blur-sm px-2 py-0.5 rounded text-xs font-mono text-slate-300">
          {currentFrame + 1}/{displayFrames.length}
        </div>
      </div>

      {/* Filmstrip */}
      <div
        ref={filmstripRef}
        className="flex gap-1.5 overflow-x-auto no-scrollbar pb-1"
        style={{ height: `${height + 4}px` }}
      >
        {displayFrames.map((frame, i) => (
          <SilhouetteFrame key={i} active={i === currentFrame} index={i} />
        ))}
      </div>

      {/* Controls */}
      <div className="flex items-center justify-center gap-2">
        <button
          onClick={goToPrev}
          disabled={currentFrame === 0}
          className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
        >
          <SkipBack size={14} />
        </button>

        <button
          onClick={togglePlay}
          className="p-2 rounded-lg bg-primary-600 hover:bg-primary-500 text-white transition-colors"
        >
          {isPlaying ? <Pause size={16} /> : <Play size={16} />}
        </button>

        <button
          onClick={goToNext}
          disabled={currentFrame === displayFrames.length - 1}
          className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-700 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
        >
          <SkipForward size={14} />
        </button>

        <button
          onClick={toggleLoop}
          className={clsx(
            'p-1.5 rounded-lg transition-colors',
            isLooping ? 'text-primary-400 bg-primary-500/15' : 'text-slate-500 hover:text-slate-300 hover:bg-slate-700'
          )}
          title={isLooping ? 'Loop: On' : 'Loop: Off'}
        >
          <Repeat size={14} />
        </button>

        <div className="ml-2 flex items-center gap-2">
          <span className="text-xs text-slate-500">FPS:</span>
          <input
            type="range"
            min="1"
            max="30"
            defaultValue={fps}
            onChange={(e) => {}}
            className="w-16 h-1 accent-primary-500"
          />
        </div>
      </div>
    </div>
  )
}

export default GaitSequenceViewer
