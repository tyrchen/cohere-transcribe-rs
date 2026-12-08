import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { FillerSpan, WordTimestamp } from '../types';

interface Props {
  audioUrl: string | null;
  audioFile: File | null;
  words: WordTimestamp[];
  fillers: FillerSpan[];
  currentTime: number;
  onTimeUpdate: (t: number) => void;
  seekRequest: number | null;
  onSeekConsumed: () => void;
}

export const WaveformPlayer: React.FC<Props> = ({
  audioUrl,
  audioFile,
  fillers,
  currentTime,
  onTimeUpdate,
  seekRequest,
  onSeekConsumed,
}) => {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [duration, setDuration] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);

  // Decode peaks for crisp waveform rendering
  useEffect(() => {
    let cancelled = false;
    if (!audioFile) {
      setPeaks([]);
      setDuration(0);
      return;
    }
    const decode = async () => {
      try {
        const ctx = new AudioContext();
        const buf = await audioFile.arrayBuffer();
        const decoded = await ctx.decodeAudioData(buf);
        if (cancelled) return;
        const ch = decoded.getChannelData(0);
        const bars = 180;
        const step = Math.max(1, Math.floor(ch.length / bars));
        const next: number[] = [];
        for (let i = 0; i < bars; i++) {
          let max = 0;
          const start = i * step;
          const end = Math.min(ch.length, start + step);
          for (let j = start; j < end; j++) {
            const v = Math.abs(ch[j]);
            if (v > max) max = v;
          }
          next.push(max);
        }
        setPeaks(next);
        setDuration(decoded.duration);
        await ctx.close();
      } catch {
        setPeaks([]);
      }
    };
    void decode();
    return () => {
      cancelled = true;
    };
  }, [audioFile]);

  // Apply external seek requests (e.g. clicking a word or filler chip)
  useEffect(() => {
    if (seekRequest !== null && audioRef.current) {
      audioRef.current.currentTime = seekRequest;
      onTimeUpdate(seekRequest);
      if (audioRef.current.paused) {
        void audioRef.current.play();
      }
      onSeekConsumed();
    }
  }, [seekRequest, onSeekConsumed, onTimeUpdate]);

  // Smooth animation loop while playing
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      if (audioRef.current) {
        onTimeUpdate(audioRef.current.currentTime);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, onTimeUpdate]);

  // Render waveform canvas + red CutDesk filler highlight spans + playhead
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dur = duration || (audioRef.current?.duration ?? 0);

    // Highlight detected filler spans in translucent crimson
    if (dur > 0 && fillers.length > 0) {
      ctx.fillStyle = 'rgba(220, 38, 38, 0.22)';
      for (const f of fillers) {
        const x1 = (f.start / dur) * w;
        const x2 = Math.max(x1 + 3, (f.end / dur) * w);
        ctx.fillRect(x1, 0, x2 - x1, h);
      }
    }

    // Waveform bars
    const isDark = document.documentElement.classList.contains('dark');
    const barCount = peaks.length || 90;
    const barW = w / barCount;
    const progressRatio = dur > 0 ? currentTime / dur : 0;

    for (let i = 0; i < barCount; i++) {
      const amp = peaks.length > 0 ? Math.max(0.08, peaks[i]) : 0.12;
      const barH = amp * (h * 0.82);
      const x = i * barW;
      const y = (h - barH) / 2;
      const ratio = i / barCount;
      ctx.fillStyle =
        ratio <= progressRatio
          ? '#c85a32'
          : isDark
            ? 'rgba(244, 241, 234, 0.28)'
            : 'rgba(28, 25, 23, 0.22)';
      ctx.beginPath();
      ctx.roundRect(x + 1, y, Math.max(1.5, barW - 2), barH, 1.5);
      ctx.fill();
    }

    // Playhead
    if (dur > 0) {
      const px = Math.min(w - 1, Math.max(0, progressRatio * w));
      ctx.fillStyle = '#c85a32';
      ctx.fillRect(px - 1, 0, 2, h);
    }
  }, [peaks, duration, currentTime, fillers]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const dur = duration || (audioRef.current?.duration ?? 0);
    if (!audioRef.current || dur <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const t = ratio * dur;
    audioRef.current.currentTime = t;
    onTimeUpdate(t);
  };

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (audioRef.current.paused) {
      void audioRef.current.play();
    } else {
      audioRef.current.pause();
    }
  };

  const formatClock = (s: number) => {
    const mins = Math.floor(s / 60);
    const secs = s - mins * 60;
    return `${String(mins).padStart(2, '0')}:${secs.toFixed(2).padStart(5, '0')}`;
  };

  if (!audioUrl) return null;

  return (
    <div className="rounded-xl border border-stone-200/80 bg-white/90 p-3 shadow-xs dark:border-stone-800 dark:bg-stone-900/70">
      <audio
        ref={audioRef}
        src={audioUrl}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onLoadedMetadata={(e) => {
          if (Number.isFinite(e.currentTarget.duration)) {
            setDuration(e.currentTarget.duration);
          }
        }}
        className="hidden"
      />
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={togglePlay}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#c85a32] text-white transition hover:bg-[#b24d28]"
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
        </button>
        <button
          type="button"
          onClick={() => {
            if (audioRef.current) {
              audioRef.current.currentTime = 0;
              onTimeUpdate(0);
            }
          }}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-stone-200 text-stone-600 transition hover:bg-stone-100 dark:border-stone-700 dark:text-stone-300 dark:hover:bg-stone-800"
          aria-label="Restart"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
        <div className="relative h-14 flex-1">
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            className="h-full w-full cursor-pointer rounded-md"
          />
        </div>
        <div className="shrink-0 font-mono text-xs text-stone-500 dark:text-stone-400">
          {formatClock(currentTime)} / {formatClock(duration)}
        </div>
      </div>
    </div>
  );
};
