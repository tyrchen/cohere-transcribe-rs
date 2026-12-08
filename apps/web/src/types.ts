export interface HealthInfo {
  status: string;
  device: string;
  model: string;
  precision: string;
  residency_mib: number;
  load_ms: number;
  aot_metallib_kb: number;
}

export interface WordTimestamp {
  text: string;
  start: number;
  end: number;
}

export interface TranscribeMetrics {
  audio_duration_s: number;
  num_chunks: number;
  frontend_ms: number;
  encoder_ms: number;
  decoder_ms: number;
  align_ms: number;
  total_ms: number;
  output_tokens: number;
  decode_tokens_per_sec: number;
  realtime_factor: number;
  precision: string;
}

export interface TranscribeResult {
  text: string;
  language: string;
  mode: string;
  words: WordTimestamp[];
  alignment_warning?: string | null;
  metrics: TranscribeMetrics;
}

export type DiffKind = 'keep' | 'removed' | 'inserted';

export interface DiffSegment {
  kind: DiffKind;
  text: string;
  start?: number | null;
  end?: number | null;
}

export interface FillerSpan {
  text: string;
  start: number;
  end: number;
  word_indices: number[];
}

export interface DualTranscribeResult {
  verbatim: string;
  clean: string;
  language: string;
  words: WordTimestamp[];
  diff: DiffSegment[];
  fillers: FillerSpan[];
  alignment_warning?: string | null;
  metrics: TranscribeMetrics;
}

export interface AlignResult {
  text: string;
  words: WordTimestamp[];
  unaligned_words: { text: string; index: number }[];
  alignment_warning?: string | null;
  metrics: TranscribeMetrics;
}

export interface HistorySummary {
  id: string;
  created_at: number;
  kind: 'transcribe' | 'dual' | 'align';
  filename: string;
  language: string;
  audio_duration_s: number;
  preview: string;
  filler_count: number;
  realtime_factor: number;
}

export interface HistoryRecord extends HistorySummary {
  payload: TranscribeResult | DualTranscribeResult | AlignResult;
}
