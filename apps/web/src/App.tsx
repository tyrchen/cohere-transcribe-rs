import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlignLeft,
  Cpu,
  Download,
  FileAudio,
  History,
  Mic,
  Moon,
  Scissors,
  Sparkles,
  Square,
  Sun,
  Trash2,
  Upload,
} from 'lucide-react';
import { WaveformPlayer } from './components/WaveformPlayer';
import type {
  AlignResult,
  DualTranscribeResult,
  HealthInfo,
  HistorySummary,
  TranscribeMetrics,
  TranscribeResult,
  WordTimestamp,
} from './types';

type StudioTab = 'dual' | 'transcribe' | 'align';

const LANGUAGES = [
  { code: 'auto', label: 'Auto Detect' },
  { code: 'en', label: 'English (en)' },
  { code: 'zh', label: 'Chinese (zh)' },
  { code: 'ja', label: 'Japanese (ja)' },
  { code: 'ko', label: 'Korean (ko)' },
  { code: 'de', label: 'German (de)' },
  { code: 'fr', label: 'French (fr)' },
  { code: 'es', label: 'Spanish (es)' },
  { code: 'it', label: 'Italian (it)' },
  { code: 'pt', label: 'Portuguese (pt)' },
  { code: 'nl', label: 'Dutch (nl)' },
  { code: 'pl', label: 'Polish (pl)' },
  { code: 'vi', label: 'Vietnamese (vi)' },
  { code: 'ar', label: 'Arabic (ar)' },
  { code: 'el', label: 'Greek (el)' },
];

function formatSrtTime(sec: number, vtt = false): string {
  const msTotal = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(msTotal / 3_600_000);
  const m = Math.floor((msTotal % 3_600_000) / 60_000);
  const s = Math.floor((msTotal % 60_000) / 1000);
  const ms = msTotal % 1000;
  const sep = vtt ? '.' : ',';
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}${sep}${String(ms).padStart(3, '0')}`;
}

function buildSubtitle(words: WordTimestamp[], format: 'srt' | 'vtt'): string {
  const lines: string[] = format === 'vtt' ? ['WEBVTT', ''] : [];
  const groupSize = 8;
  let cue = 1;
  for (let i = 0; i < words.length; i += groupSize) {
    const slice = words.slice(i, i + groupSize);
    if (slice.length === 0) continue;
    const start = slice[0].start;
    const end = slice[slice.length - 1].end;
    const text = slice.map((w) => w.text).join(' ');
    if (format === 'srt') lines.push(String(cue++));
    lines.push(`${formatSrtTime(start, format === 'vtt')} --> ${formatSrtTime(end, format === 'vtt')}`);
    lines.push(text);
    lines.push('');
  }
  return lines.join('\n');
}

function downloadText(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function App() {
  const [dark, setDark] = useState<boolean>(() =>
    window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false
  );
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [tab, setTab] = useState<StudioTab>('dual');
  const [language, setLanguage] = useState<string>('auto');
  const [mode, setMode] = useState<'verbatim' | 'clean'>('verbatim');
  const [referenceText, setReferenceText] = useState<string>('');

  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [recording, setRecording] = useState<boolean>(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<TranscribeResult | null>(null);
  const [dualResult, setDualResult] = useState<DualTranscribeResult | null>(null);
  const [alignResult, setAlignResult] = useState<AlignResult | null>(null);

  const [currentTime, setCurrentTime] = useState<number>(0);
  const [seekRequest, setSeekRequest] = useState<number | null>(null);
  const [history, setHistory] = useState<HistorySummary[]>([]);
  const [showHistory, setShowHistory] = useState<boolean>(false);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
  }, [dark]);

  const refreshHealth = useCallback(async () => {
    try {
      const res = await fetch('/health');
      if (res.ok) setHealth((await res.json()) as HealthInfo);
    } catch {
      // ignore offline dev check
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const res = await fetch('/v1/history?limit=40');
      if (res.ok) {
        const data = (await res.json()) as { items: HistorySummary[] };
        setHistory(data.items);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshHistory();
  }, [refreshHealth, refreshHistory]);

  const selectAudio = (file: File) => {
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioFile(file);
    setAudioUrl(URL.createObjectURL(file));
    setCurrentTime(0);
    setError(null);
  };

  const toggleRecording = async () => {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || 'audio/webm' });
        const ext = blob.type.includes('ogg') ? 'ogg' : 'webm';
        selectAudio(new File([blob], `mic-recording.${ext}`, { type: blob.type }));
      };
      recorderRef.current = mr;
      mr.start();
      setRecording(true);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Microphone permission denied');
    }
  };

  const runInference = async () => {
    if (!audioFile) {
      setError('Upload or record an audio clip first.');
      return;
    }
    if (tab === 'align' && !referenceText.trim()) {
      setError('Enter reference transcript text to run forced alignment.');
      return;
    }

    setRunning(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('file', audioFile);
      fd.append('language', language);
      fd.append('timestamps', 'true');
      if (tab === 'transcribe') fd.append('mode', mode);
      if (tab === 'align') fd.append('text', referenceText.trim());

      const endpoint =
        tab === 'dual'
          ? '/v1/transcribe/dual'
          : tab === 'align'
            ? '/v1/align'
            : '/v1/transcribe';

      const res = await fetch(endpoint, { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error?.message || `HTTP ${res.status}`);
      }
      if (tab === 'dual') {
        setDualResult(data.result as DualTranscribeResult);
      } else if (tab === 'align') {
        setAlignResult(data.result as AlignResult);
      } else {
        setSingleResult(data.result as TranscribeResult);
      }
      void refreshHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed');
    } finally {
      setRunning(false);
    }
  };

  const activeWords = useMemo<WordTimestamp[]>(() => {
    if (tab === 'dual') return dualResult?.words ?? [];
    if (tab === 'align') return alignResult?.words ?? [];
    return singleResult?.words ?? [];
  }, [tab, dualResult, alignResult, singleResult]);

  const activeMetrics = useMemo<TranscribeMetrics | null>(() => {
    if (tab === 'dual') return dualResult?.metrics ?? null;
    if (tab === 'align') return alignResult?.metrics ?? null;
    return singleResult?.metrics ?? null;
  }, [tab, dualResult, alignResult, singleResult]);

  const activeFillers = useMemo(() => (tab === 'dual' ? dualResult?.fillers ?? [] : []), [tab, dualResult]);

  const totalFillerSec = useMemo(
    () => activeFillers.reduce((sum, f) => sum + Math.max(0, f.end - f.start), 0),
    [activeFillers]
  );

  const loadHistoryRecord = async (id: string) => {
    try {
      const res = await fetch(`/v1/history/${id}`);
      if (!res.ok) return;
      const rec = await res.json();
      if (rec.kind === 'dual') {
        setTab('dual');
        setDualResult(rec.payload as DualTranscribeResult);
      } else if (rec.kind === 'align') {
        setTab('align');
        setAlignResult(rec.payload as AlignResult);
      } else {
        setTab('transcribe');
        setSingleResult(rec.payload as TranscribeResult);
      }
      setShowHistory(false);
    } catch {
      // ignore
    }
  };

  const deleteHistoryRecord = async (id: string) => {
    await fetch(`/v1/history/${id}`, { method: 'DELETE' });
    void refreshHistory();
  };

  return (
    <div className="min-h-screen bg-[#faf8f4] text-[#1c1917] dark:bg-[#131210] dark:text-[#f4f1ea]">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-stone-200/80 bg-[#faf8f4]/90 backdrop-blur-md dark:border-stone-800 dark:bg-[#131210]/90">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#c85a32] text-white shadow-xs">
              <FileAudio className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight">Cohere Transcribe Studio</h1>
              <p className="text-xs text-stone-500 dark:text-stone-400">
                Zero-MLX Apple Metal 4 ASR · Dual Verbatim/Clean · 10 ms Alignment
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {health && (
              <div className="hidden items-center gap-2 rounded-full border border-stone-200 bg-white px-3 py-1 text-xs text-stone-600 md:flex dark:border-stone-800 dark:bg-stone-900 dark:text-stone-300">
                <Cpu className="h-3.5 w-3.5 text-[#c85a32]" />
                <span className="font-medium">{health.device}</span>
                <span className="text-stone-300 dark:text-stone-700">|</span>
                <span className="uppercase">{health.precision}</span>
                <span className="text-stone-300 dark:text-stone-700">|</span>
                <span>{health.residency_mib} MiB</span>
              </div>
            )}
            <button
              type="button"
              onClick={() => setShowHistory((v) => !v)}
              className="flex items-center gap-1.5 rounded-lg border border-stone-200 bg-white px-3 py-1.5 text-xs font-medium text-stone-700 transition hover:bg-stone-50 dark:border-stone-800 dark:bg-stone-900 dark:text-stone-200 dark:hover:bg-stone-800"
            >
              <History className="h-3.5 w-3.5" />
              History ({history.length})
            </button>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-stone-200 bg-white text-stone-700 transition hover:bg-stone-50 dark:border-stone-800 dark:bg-stone-900 dark:text-stone-200 dark:hover:bg-stone-800"
              aria-label="Toggle theme"
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl grid-cols-1 gap-6 px-4 py-6 lg:grid-cols-12">
        {/* Left Controls */}
        <section className="space-y-4 lg:col-span-4">
          {/* Mode Tabs */}
          <div className="grid grid-cols-3 gap-1 rounded-xl border border-stone-200 bg-stone-100/70 p-1 dark:border-stone-800 dark:bg-stone-900">
            {[
              { id: 'dual', label: 'Dual Diff', icon: Scissors },
              { id: 'transcribe', label: 'Transcribe', icon: Sparkles },
              { id: 'align', label: 'Align 10ms', icon: AlignLeft },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id as StudioTab)}
                  className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-xs font-medium transition ${
                    active
                      ? 'bg-white text-[#c85a32] shadow-xs dark:bg-stone-800 dark:text-[#f08c63]'
                      : 'text-stone-600 hover:text-stone-900 dark:text-stone-400 dark:hover:text-stone-100'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>

          {/* Audio Input Card */}
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              const f = e.dataTransfer.files?.[0];
              if (f) selectAudio(f);
            }}
            className="rounded-xl border border-dashed border-stone-300 bg-white/80 p-5 text-center transition hover:border-[#c85a32] dark:border-stone-700 dark:bg-stone-900/60"
          >
            <Upload className="mx-auto mb-2 h-6 w-6 text-[#c85a32]" />
            <p className="text-sm font-medium">
              {audioFile ? audioFile.name : 'Drop WAV / MP3 / FLAC / M4A / OGG'}
            </p>
            <p className="mt-1 text-xs text-stone-500 dark:text-stone-400">
              {audioFile
                ? `${(audioFile.size / 1024).toFixed(1)} KiB ready for Metal 4`
                : 'Pure-Rust Symphonia decoding — no ffmpeg needed'}
            </p>
            <div className="mt-4 flex justify-center gap-2">
              <label className="cursor-pointer rounded-lg border border-stone-200 bg-stone-50 px-3 py-1.5 text-xs font-medium text-stone-700 transition hover:bg-stone-100 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200">
                Choose File
                <input
                  type="file"
                  accept="audio/*,.wav,.mp3,.flac,.m4a,.ogg"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) selectAudio(f);
                  }}
                />
              </label>
              <button
                type="button"
                onClick={() => void toggleRecording()}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  recording
                    ? 'bg-red-600 text-white hover:bg-red-700'
                    : 'border border-stone-200 bg-stone-50 text-stone-700 hover:bg-stone-100 dark:border-stone-700 dark:bg-stone-800 dark:text-stone-200'
                }`}
              >
                {recording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                {recording ? 'Stop Mic' : 'Record Mic'}
              </button>
            </div>
          </div>

          {/* Options */}
          <div className="space-y-3 rounded-xl border border-stone-200/80 bg-white/90 p-4 dark:border-stone-800 dark:bg-stone-900/70">
            <div>
              <label className="mb-1 block text-xs font-medium text-stone-600 dark:text-stone-400">
                Language
              </label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-lg border border-stone-200 bg-stone-50 px-3 py-2 text-sm dark:border-stone-700 dark:bg-stone-800"
              >
                {LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
            </div>

            {tab === 'transcribe' && (
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600 dark:text-stone-400">
                  Transcript Style
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {(['verbatim', 'clean'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMode(m)}
                      className={`rounded-lg border px-3 py-2 text-xs font-medium capitalize transition ${
                        mode === m
                          ? 'border-[#c85a32] bg-[#c85a32]/10 text-[#c85a32]'
                          : 'border-stone-200 text-stone-600 dark:border-stone-700 dark:text-stone-400'
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {tab === 'align' && (
              <div>
                <label className="mb-1 block text-xs font-medium text-stone-600 dark:text-stone-400">
                  Reference Script (Decoder-free 10 ms CTC + Boundary Align)
                </label>
                <textarea
                  rows={4}
                  value={referenceText}
                  onChange={(e) => setReferenceText(e.target.value)}
                  placeholder="Paste the exact script to align against the audio..."
                  className="w-full rounded-lg border border-stone-200 bg-stone-50 p-2.5 text-sm dark:border-stone-700 dark:bg-stone-800"
                />
              </div>
            )}

            <button
              type="button"
              disabled={running || !audioFile}
              onClick={() => void runInference()}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#c85a32] px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-[#b24d28] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {running
                ? 'Running Metal 4...'
                : tab === 'dual'
                  ? 'Run Dual Verbatim + Clean'
                  : tab === 'align'
                    ? 'Align Reference Script'
                    : 'Transcribe Audio'}
            </button>

            {error && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700 dark:border-red-900/60 dark:bg-red-950/50 dark:text-red-300">
                {error}
              </div>
            )}
          </div>
        </section>

        {/* Right Output Workspace */}
        <section className="space-y-4 lg:col-span-8">
          <WaveformPlayer
            audioUrl={audioUrl}
            audioFile={audioFile}
            words={activeWords}
            fillers={activeFillers}
            currentTime={currentTime}
            onTimeUpdate={setCurrentTime}
            seekRequest={seekRequest}
            onSeekConsumed={() => setSeekRequest(null)}
          />

          {/* Telemetry Bar */}
          {activeMetrics && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-stone-200/80 bg-white/90 px-4 py-2.5 text-xs dark:border-stone-800 dark:bg-stone-900/70">
              <div className="flex flex-wrap items-center gap-3 font-mono text-stone-600 dark:text-stone-300">
                <span className="font-semibold text-[#c85a32]">
                  {activeMetrics.realtime_factor.toFixed(1)}× realtime
                </span>
                <span>enc {activeMetrics.encoder_ms.toFixed(1)}ms</span>
                {activeMetrics.decoder_ms > 0 && (
                  <span>
                    dec {activeMetrics.decoder_ms.toFixed(1)}ms ({activeMetrics.decode_tokens_per_sec.toFixed(0)} tok/s)
                  </span>
                )}
                <span>align {activeMetrics.align_ms.toFixed(1)}ms</span>
                <span>total {activeMetrics.total_ms.toFixed(1)}ms</span>
              </div>
              <div className="flex items-center gap-1.5">
                {activeWords.length > 0 && (
                  <>
                    <button
                      type="button"
                      onClick={() => downloadText('transcript.srt', buildSubtitle(activeWords, 'srt'), 'text/plain')}
                      className="flex items-center gap-1 rounded-md border border-stone-200 px-2 py-1 text-[11px] font-medium hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800"
                    >
                      <Download className="h-3 w-3" /> SRT
                    </button>
                    <button
                      type="button"
                      onClick={() => downloadText('transcript.vtt', buildSubtitle(activeWords, 'vtt'), 'text/vtt')}
                      className="flex items-center gap-1 rounded-md border border-stone-200 px-2 py-1 text-[11px] font-medium hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800"
                    >
                      <Download className="h-3 w-3" /> VTT
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() =>
                    downloadText(
                      'result.json',
                      JSON.stringify(
                        tab === 'dual' ? dualResult : tab === 'align' ? alignResult : singleResult,
                        null,
                        2
                      ),
                      'application/json'
                    )
                  }
                  className="flex items-center gap-1 rounded-md border border-stone-200 px-2 py-1 text-[11px] font-medium hover:bg-stone-100 dark:border-stone-700 dark:hover:bg-stone-800"
                >
                  <Download className="h-3 w-3" /> JSON
                </button>
              </div>
            </div>
          )}

          {/* Dual Verbatim vs Clean Diff View */}
          {tab === 'dual' && dualResult && (
            <div className="space-y-4">
              <div className="rounded-xl border border-stone-200/80 bg-white/90 p-5 dark:border-stone-800 dark:bg-stone-900/70">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold">
                    Verbatim vs Clean Diff (Click any word to seek)
                  </h2>
                  <span className="rounded-full bg-red-100 px-2.5 py-0.5 text-xs font-medium text-red-700 dark:bg-red-950 dark:text-red-300">
                    {dualResult.fillers.length} filler spans · {totalFillerSec.toFixed(2)}s trimmable
                  </span>
                </div>
                <div className="flex flex-wrap gap-1 text-base leading-relaxed">
                  {dualResult.diff.map((seg, i) => {
                    const active =
                      seg.start != null &&
                      seg.end != null &&
                      currentTime >= seg.start &&
                      currentTime <= seg.end;
                    if (seg.kind === 'removed') {
                      return (
                        <button
                          key={i}
                          type="button"
                          onClick={() => seg.start != null && setSeekRequest(seg.start)}
                          title={
                            seg.start != null && seg.end != null
                              ? `Filler ${seg.start.toFixed(2)}s–${seg.end.toFixed(2)}s`
                              : 'Removed in clean'
                          }
                          className={`rounded px-1 line-through transition ${
                            active
                              ? 'bg-red-600 text-white'
                              : 'bg-red-100 text-red-700 hover:bg-red-200 dark:bg-red-950/80 dark:text-red-300'
                          }`}
                        >
                          {seg.text}
                        </button>
                      );
                    }
                    if (seg.kind === 'inserted') {
                      return (
                        <span
                          key={i}
                          className="rounded bg-emerald-100 px-1 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300"
                        >
                          {seg.text}
                        </span>
                      );
                    }
                    return (
                      <button
                        key={i}
                        type="button"
                        onClick={() => seg.start != null && setSeekRequest(seg.start)}
                        className={`rounded px-0.5 transition ${
                          active
                            ? 'bg-[#c85a32] text-white'
                            : 'hover:bg-stone-100 dark:hover:bg-stone-800'
                        }`}
                      >
                        {seg.text}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-xl border border-stone-200/80 bg-white/90 p-4 dark:border-stone-800 dark:bg-stone-900/70">
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-stone-500">
                    Clean Transcript
                  </h3>
                  <p className="text-sm leading-relaxed">{dualResult.clean}</p>
                </div>
                <div className="rounded-xl border border-stone-200/80 bg-white/90 p-4 dark:border-stone-800 dark:bg-stone-900/70">
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-stone-500">
                    Detected CutDesk Filler Spans
                  </h3>
                  {dualResult.fillers.length === 0 ? (
                    <p className="text-xs text-stone-500">No filler spans detected — clean delivery.</p>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {dualResult.fillers.map((f, i) => (
                        <button
                          key={i}
                          type="button"
                          onClick={() => setSeekRequest(f.start)}
                          className="rounded-lg border border-red-200 bg-red-50 px-2.5 py-1 text-xs text-red-700 hover:bg-red-100 dark:border-red-900/60 dark:bg-red-950/60 dark:text-red-300"
                        >
                          <span className="font-medium">{f.text}</span>{' '}
                          <span className="font-mono text-[10px] opacity-75">
                            {f.start.toFixed(2)}–{f.end.toFixed(2)}s
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Single Transcribe / Forced Align Word-Level View */}
          {((tab === 'transcribe' && singleResult) || (tab === 'align' && alignResult)) && (
            <div className="rounded-xl border border-stone-200/80 bg-white/90 p-5 dark:border-stone-800 dark:bg-stone-900/70">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold">
                  {tab === 'align' ? '10 ms Forced Alignment' : 'Timestamped Transcript'} ({activeWords.length} words)
                </h2>
              </div>
              {activeWords.length > 0 ? (
                <div className="flex flex-wrap gap-1.5 text-base leading-relaxed">
                  {activeWords.map((w, i) => {
                    const active = currentTime >= w.start && currentTime <= w.end;
                    return (
                      <button
                        key={i}
                        type="button"
                        onClick={() => setSeekRequest(w.start)}
                        title={`${w.start.toFixed(2)}s – ${w.end.toFixed(2)}s`}
                        className={`group rounded-md px-1.5 py-0.5 transition ${
                          active
                            ? 'bg-[#c85a32] text-white'
                            : 'bg-stone-100/70 hover:bg-stone-200/80 dark:bg-stone-800/70 dark:hover:bg-stone-700'
                        }`}
                      >
                        <span>{w.text}</span>
                        <span
                          className={`ml-1 font-mono text-[10px] ${
                            active ? 'text-white/80' : 'text-stone-400'
                          }`}
                        >
                          {w.start.toFixed(2)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <p className="text-base leading-relaxed">
                  {tab === 'align' ? alignResult?.text : singleResult?.text}
                </p>
              )}
            </div>
          )}

          {/* Empty State */}
          {!activeMetrics && (
            <div className="flex min-h-[260px] flex-col items-center justify-center rounded-xl border border-stone-200/80 bg-white/60 p-8 text-center dark:border-stone-800 dark:bg-stone-900/40">
              <Sparkles className="mb-3 h-8 w-8 text-[#c85a32]/70" />
              <h2 className="text-sm font-semibold">Ready for Native Apple Metal 4 ASR</h2>
              <p className="mt-1 max-w-md text-xs text-stone-500 dark:text-stone-400">
                Upload or record audio on the left to run single-encode dual verbatim/clean filler
                detection, OpenAI-compatible transcription, or 10 ms CTC + boundary forced alignment.
              </p>
            </div>
          )}
        </section>
      </main>

      {/* History Slide-Over */}
      {showHistory && (
        <div className="fixed inset-0 z-30 flex justify-end bg-black/40 backdrop-blur-xs">
          <div className="flex h-full w-full max-w-md flex-col bg-[#faf8f4] p-4 shadow-xl dark:bg-[#191815]">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-semibold">SQLite History</h2>
              <button
                type="button"
                onClick={() => setShowHistory(false)}
                className="rounded-lg border border-stone-200 px-2.5 py-1 text-xs dark:border-stone-700"
              >
                Close
              </button>
            </div>
            <div className="flex-1 space-y-2 overflow-y-auto">
              {history.length === 0 ? (
                <p className="text-xs text-stone-500">No history records yet.</p>
              ) : (
                history.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-start justify-between gap-2 rounded-xl border border-stone-200 bg-white p-3 dark:border-stone-800 dark:bg-stone-900"
                  >
                    <button
                      type="button"
                      onClick={() => void loadHistoryRecord(item.id)}
                      className="flex-1 text-left"
                    >
                      <div className="flex items-center gap-2 text-xs font-medium">
                        <span className="rounded bg-[#c85a32]/15 px-1.5 py-0.5 text-[10px] uppercase text-[#c85a32]">
                          {item.kind}
                        </span>
                        <span className="truncate">{item.filename}</span>
                        <span className="font-mono text-[10px] text-stone-400">
                          {item.realtime_factor.toFixed(1)}×
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-2 text-xs text-stone-600 dark:text-stone-400">
                        {item.preview}
                      </p>
                    </button>
                    <button
                      type="button"
                      onClick={() => void deleteHistoryRecord(item.id)}
                      className="p-1 text-stone-400 hover:text-red-600"
                      aria-label="Delete"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
