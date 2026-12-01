"""Project configuration loaded from environment variables (.env)."""

from __future__ import annotations

import json
import os
import re
import types
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from dotenv import load_dotenv

from fish_studio.paths import WorkspacePaths, resolve_data_root


def _slugify_source_id(source_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", source_id.strip()).strip("-").lower()
    if not slug:
        raise ValueError("source id must contain at least one letter or digit")
    return slug


@dataclass
class StorageConfig:
    """Root directory for all runtime artifacts (work, datasets, checkpoints, training)."""

    data_root: str = "./data"


@dataclass
class DataSourceConfig:
    """One audio source (YouTube channel/playlist or local folder)."""

    id: str
    kind: str = "youtube"  # youtube | local
    enabled: bool = True
    url: str = ""
    max_videos: int | None = None
    audio_format: str = "bestaudio/best"
    convert_on_download: bool = False
    min_video_duration_sec: int = 60
    max_video_duration_sec: int | None = None
    speaker_name: str | None = None  # overrides EXPORT_SPEAKER_NAME for this source


@dataclass
class YouTubeConfig:
    """Resolved YouTube options copied onto an :class:`AppConfig` for one source."""

    url: str = ""
    max_videos: int | None = None
    audio_format: str = "bestaudio/best"
    convert_on_download: bool = False
    min_video_duration_sec: int = 60
    max_video_duration_sec: int | None = None


@dataclass
class AudioIntelConfig:
    """Remote transcription service ([audio-intel](https://github.com/thesydoruk/audio-intel))."""

    base_url: str = "http://127.0.0.1:8081"
    language: str = "uk"
    align: bool = True  # word timestamps required for clip cuts
    diarize: bool = True
    sound_events: bool = True  # PANNs labels used by the junk filte
    timeout_sec: float = 7200.0
    drop_failed_segments: bool = True  # drop spans with no word alignment


@dataclass
class SegmentationConfig:
    """Clip length, merge, resample, and loudnorm settings for training WAVs."""

    min_duration_sec: float = 1.5
    # A LoRA learns how long an utterance runs, so the longest clip has to cover the
    # longest span synthesis will ask for in one generation: FISH_SPEECH_CHUNK_LENGTH
    # characters at roughly 14 chars/s. Train only on short clips and the adapter
    # learns to stop early, which shows up as long lines being cut off mid-sentence.
    max_duration_sec: float = 20.0
    target_duration_sec: float = 12.0
    min_speech_duration_sec: float = 0.5
    min_chars: int = 10
    max_chars: int = 320  # headroom over max_duration_sec so duration is the binding limit
    padding_sec: float = 0.05  # extra audio kept on each side of the aligned span
    sample_rate: int = 22050
    # Join adjacent same-speaker segments across gaps this short. Wide enough to
    # cross a sentence pause, so merging can actually reach max_duration_sec.
    merge_gap_sec: float = 0.6
    filter_non_target_language: bool = True
    # Cut aligned words into uk/en runs so bilingual lessons become separate clips.
    split_by_script: bool = False
    # After script split, keep only these languages (ru and everything else is dropped).
    allowed_languages: list[str] = field(default_factory=lambda: ["uk", "en"])
    normalize_loudness: bool = True
    target_loudness_lufs: float = -18.0
    true_peak_db: float = -1.0
    loudness_range: float = 7.0
    # HF corpora ship clips padded with 1-2 s of digital silence on each side.
    # Training on those teaches the acoustic decoder to fade out mid-utterance.
    trim_silence: bool = True
    trim_silence_db: float = -50.0
    trim_silence_keep_sec: float = 0.05


@dataclass
class QualityConfig:
    """Transcript and audio gates applied before a segment becomes a training clip."""

    min_avg_logprob: float = -1.0
    max_no_speech_prob: float = 0.6
    drop_compression_ratio_outliers: bool = True
    max_compression_ratio: float = 2.4  # Whisper repetition / hallucination proxy
    min_avg_word_score: float = 0.5
    min_word_score: float = 0.25
    max_low_score_word_ratio: float = 0.35
    filter_audio_quality: bool = True
    min_mean_volume_db: float = -40.0
    max_mean_volume_db: float = -8.0
    max_peak_volume_db: float = -1.0
    # Non-speech junk (music/noise/…) is always dropped when sound_events exist;
    # see fish_studio.dataset.junk_filter — not configurable.


@dataclass
class ExportConfig:
    """Pipe-delimited dataset layout written under ``datasets/<source>/``."""

    speaker_name: str = "speaker"
    eval_split_size: float = 0.05
    seed: int = 42
    reference_duration_sec: float = 8.0  # pick a clone clip near this length
    reference_sample_rate: int = 24000
    output_dir: str = ""  # filled from data_root + source slug


@dataclass
class PathsConfig:
    """Per-source work tree under ``data/work/<slug>/``. Empty strings are filled at resolve."""

    work_dir: str = ""
    downloads_dir: str = ""
    transcripts_dir: str = ""
    segments_dir: str = ""


@dataclass
class PipelineConfig:
    steps: list[str] = field(default_factory=lambda: ["all"])
    force: bool = False  # re-run steps even when outputs already exist
    num_workers: int = 6


@dataclass
class InferenceConfig:
    """HTTP TTS server bind options and defaults."""

    host: str = "0.0.0.0"
    port: int = 8080
    device: str = "cuda"
    language: str = "uk"
    max_upload_bytes: int = 15 * 1024 * 1024


@dataclass
class StressConfig:
    """Ukrainian stress marking applied to training text and synthesis input.

    The same settings must hold for both: the model learns to read the marks
    during fine-tuning, so marking only one side would reintroduce a
    train/inference mismatch.
    """

    enabled: bool = True
    # skip leaves heteronyms unmarked rather than guessing; see fish_studio.stress
    on_ambiguity: str = "skip"
    disambiguation: str = "dictionary"
    # The three files below are project additions laid over the tables uk-stress
    # ships (fish_studio.stress); each wins on a word both list. Relative to the
    # .env directory unless absolute; empty or missing = the built-in table only.
    # Unambiguous overrides: names and game vocabulary.
    lexicon_path: str = "configs/stress_lexicon.txt"
    # Which accent to keep where the dictionary allows two (ма́бу́ть).
    variants_path: str = "configs/stress_variants.txt"
    # The usual reading of a heteronym that nothing else has resolved (дякую, усі, була).
    defaults_path: str = "configs/stress_defaults.txt"
    # Which words of the line's original text point to which reading of a two-way
    # word (ро́боти / робо́ти). Used only for a request that carries the original;
    # see fish_studio.stress_source. Same rules for the path; empty disables.
    source_cues_path: str = "configs/stress_source_cues.txt"
    # The language that table is written for; an original in another decides nothing.
    source_cues_language: str = "en"
    # Keep Stanza on CPU so dataset prep / the API do not steal the TTS GPU.
    prefer_cpu: bool = True
    # When a clip WAV is available, mark remaining OOV / skipped words from the
    # recording. Synthesis has no aligned audio, so this only affects dataset
    # formation. See fish_studio.stress_align.fill_stress_from_audio.
    acoustic_fallback: bool = True
    # How far the winning vowel must beat the runner-up before a mark is written.
    # 1.0 fills everything at 72% accuracy; 2.0 fills about a third at 85.5%.
    # A wrong mark teaches the wrong stress, so the default buys accuracy.
    acoustic_margin: float = 2.0
    # Alignment device for that fill. CPU costs ~335 ms per clip, which is 18
    # hours over a 196k-clip corpus; dataset prep is the one time the GPU is
    # free, so "cuda" is worth setting there. Synthesis never runs this path.
    acoustic_device: str = "cpu"


# One UA run over the whole slow block: attention, the SwiGLU MLPs and the
# text table. The adapter is trained wide and *merged* narrow (see
# DEFAULT_MERGE_SCALE_FOR); fast_* is timbre and stays opt-in.
DEFAULT_LORA_TARGET_MODULES = ("mlp", "embeddings", "attention")
# What ``train merge`` keeps from the fold; every other tensor stays stock.
# Measured on the probe set with held-out voices: the early layers (0-11) taken
# whole carry stress placement; the late layers' attention hardens the «р»
# without costing clone on voices the model never heard, while the late w2
# projections cost that clone for every trill they add, so they stay stock.
DEFAULT_MERGE_SCALE_FOR = (
    r"^layers\.([0-9]|1[01])\.(attention|feed_forward)\.=1.0",
    r"^layers\.(1[2-9]|2[0-9]|3[0-5])\.attention\.=1.0",
    r"^embeddings\.=1.0",
)


@dataclass
class TrainingConfig:
    """Fish Speech s2-pro LoRA fine-tuning hyperparameters."""

    dataset_id: str = "combined"
    speaker_name: str = "speaker"
    project_name: str = "fish-uk"
    base_checkpoint: str = ""
    merged_checkpoint: str = ""
    max_steps: int = 1000
    batch_size: int = 4
    grad_accum: int = 4
    lr: float = 5e-5
    val_check_interval: int = 500
    # -1 keeps every checkpoint, so the best step can be picked after listening;
    # upstream keeps only the last few, which discards earlier candidates.
    save_top_k: int = -1
    lora_config: str = "r_32_alpha_64"
    lora_r: int = 32
    lora_alpha: float = 64.0
    lora_dropout: float = 0.01
    # Slow (text->semantic) targets drive pronunciation; fast targets shape acoustics.
    lora_target_modules: list[str] = field(
        default_factory=lambda: list(DEFAULT_LORA_TARGET_MODULES)
    )
    # What the merge keeps: PATTERN=SCALE on the fish-native key, first match
    # wins, W = stock + scale × (ft − stock). Tensors no group matches stay stock.
    merge_scale_for: list[str] = field(default_factory=lambda: list(DEFAULT_MERGE_SCALE_FOR))
    # Cap per-speaker sampling weight so huge folders do not own every step.
    max_speaker_weight: int = 10000
    # When a speaker has both scripts, this fraction of pairs is EN-ref → UK-target.
    cross_lingual_prob: float = 0.7
    continue_path: str = ""
    # Stress-marking processes for `train export`; each holds Stanza + the aligner.
    export_num_workers: int = 8
    # One VQ worker at batch 8 peaks at ~14 GB; 2 x 4 fits a 32 GB card beside nothing else.
    vq_batch_size: int = 4
    vq_num_workers: int = 2
    proto_num_workers: int = 8
    proto_shard_size_mb: int = 10


@dataclass
class FishSpeechConfig:
    """Fish Speech serving (vLLM-Omni) and training checkpoint settings.

    Serving is always via an external vLLM process (``./run.sh vllm start``).
    ``model`` is relative to paths.data_root or a HuggingFace repo id.
    ``llama_checkpoint`` is the stock checkpoint LoRA training starts from.
    """

    base_url: str = "http://127.0.0.1:8091"
    model: str = "checkpoints/fish-speech/s2-pro"
    gpu_memory_utilization: float = 0.72
    voice: str = "default"
    timeout_sec: float = 300.0
    llama_checkpoint: str = "checkpoints/fish-speech/s2-pro"
    decoder_config_name: str = "modded_dac_vq"
    chunk_length: int = 200  # chars per vLLM request; 0 disables splitting
    max_new_tokens: int = 0  # 0 = vLLM server default
    max_concurrent_requests: int = 6
    default_reference_text: str = ""
    # Persist recent synthesize dumps under {data_root}/logs/synthesis/.
    synth_log: bool = True
    synth_log_keep: int = 40


@dataclass
class SpeakerClusterConfig:
    """Cross-video speaker clustering within one SOURCES channel."""

    # Cosine similarity above this merges two video-local speakers.
    threshold: float = 0.75
    # After mapping, drop speakers that fail either floor (junk diarization tails).
    min_clips: int = 100
    min_speech_sec: float = 300.0


@dataclass
class AppConfig:
    """Runtime config for a single source — paths derived from data_root + source slug."""

    source: DataSourceConfig
    youtube: YouTubeConfig
    audio_intel: AudioIntelConfig = field(default_factory=AudioIntelConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    speaker_cluster: SpeakerClusterConfig = field(default_factory=SpeakerClusterConfig)

    @property
    def source_slug(self) -> str:
        return _slugify_source_id(self.source.id)

    def ensure_dirs(self) -> None:
        for path in (
            self.paths.work_dir,
            self.paths.downloads_dir,
            self.paths.transcripts_dir,
            self.paths.segments_dir,
            self.export.output_dir,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)
        Path(self.export.output_dir, "wavs").mkdir(parents=True, exist_ok=True)


@dataclass
class ProjectConfig:
    """Top-level project config from .env: shared settings + list of sources."""

    sources: list[DataSourceConfig]
    storage: StorageConfig = field(default_factory=StorageConfig)
    audio_intel: AudioIntelConfig = field(default_factory=AudioIntelConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    fish_speech: FishSpeechConfig = field(default_factory=FishSpeechConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    speaker_cluster: SpeakerClusterConfig = field(default_factory=SpeakerClusterConfig)
    _config_path: Path = field(default=Path(".env"), repr=False)

    def workspace(self) -> WorkspacePaths:
        return WorkspacePaths(resolve_data_root(self._config_path, self.storage.data_root))

    def resolve_sources(
        self, source_ids: list[str] | tuple[str, ...] | None = None
    ) -> list[DataSourceConfig]:
        """Return enabled sources, optionally filtered by id (slug-matched)."""
        enabled = [s for s in self.sources if s.enabled]
        if not source_ids:
            return enabled
        wanted = {_slugify_source_id(sid) for sid in source_ids}
        selected = [s for s in enabled if _slugify_source_id(s.id) in wanted]
        missing = wanted - {_slugify_source_id(s.id) for s in selected}
        if missing:
            known = ", ".join(_slugify_source_id(s.id) for s in self.sources)
            raise ValueError(
                f"Unknown source id(s): {', '.join(sorted(missing))}. Configured: {known}"
            )
        return selected

    def app_config(self, source: DataSourceConfig) -> AppConfig:
        """Bind shared project settings to one source's work and dataset directories."""
        slug = _slugify_source_id(source.id)
        ws = self.workspace()
        sp = ws.source_paths(slug)
        speaker = source.speaker_name or self.export.speaker_name
        export = replace(
            self.export,
            speaker_name=speaker,
            output_dir=str(ws.dataset_dir(slug)),
        )
        paths = PathsConfig(
            work_dir=str(sp.work_dir),
            downloads_dir=str(sp.downloads_dir),
            transcripts_dir=str(sp.transcripts_dir),
            segments_dir=str(sp.segments_dir),
        )
        youtube = YouTubeConfig(
            url=source.url,
            max_videos=source.max_videos,
            audio_format=source.audio_format,
            convert_on_download=source.convert_on_download,
            min_video_duration_sec=source.min_video_duration_sec,
            max_video_duration_sec=source.max_video_duration_sec,
        )
        return AppConfig(
            source=source,
            youtube=youtube,
            audio_intel=self.audio_intel,
            segmentation=self.segmentation,
            quality=self.quality,
            export=export,
            paths=paths,
            pipeline=replace(self.pipeline),
            stress=self.stress,
            speaker_cluster=self.speaker_cluster,
        )


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _unwrap_optional(field_type: Any) -> Any:
    origin = get_origin(field_type)
    if origin in (types.UnionType, Union):
        args = [arg for arg in get_args(field_type) if arg is not type(None)]
        if args:
            return args[0]
    return field_type


def _parse_env_value(raw: str, field_type: Any) -> Any:
    if raw.strip().lower() in {"null", "none"}:
        return None

    origin = get_origin(field_type)
    if field_type is bool:
        return _parse_bool(raw)
    if origin is bool:
        return _parse_bool(raw)

    inner = _unwrap_optional(field_type)
    inner_origin = get_origin(inner)

    if inner is int:
        return int(raw)
    if inner is float:
        return float(raw)
    if inner_origin is list:
        if raw.strip().startswith("["):
            return json.loads(raw)
        item_type = get_args(inner)[0] if get_args(inner) else str
        return [
            _parse_env_value(part.strip(), item_type) for part in raw.split(",") if part.strip()
        ]
    return raw


def _dataclass_from_env(cls: type, prefix: str):
    # `from __future__ import annotations` makes field_def.type a string, which never
    # matches the real types in _parse_env_value, so every value would stay a str.
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for field_def in fields(cls):
        env_key = f"{prefix}_{field_def.name}".upper()
        raw = os.environ.get(env_key)
        if raw is None or raw == "":
            continue
        kwargs[field_def.name] = _parse_env_value(raw, hints[field_def.name])
    base = cls()
    merged = {field_def.name: getattr(base, field_def.name) for field_def in fields(cls)}
    merged.update(kwargs)
    return cls(**merged)


def _normalize_sources(entries: list[Any]) -> list[DataSourceConfig]:
    if not entries:
        return []

    sources: list[DataSourceConfig] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("each sources entry must be a mapping")
        source = DataSourceConfig(**entry)
        slug = _slugify_source_id(source.id)
        if slug in seen:
            raise ValueError(f"duplicate source id: {slug}")
        seen.add(slug)
        kind = source.kind.strip().lower()
        if kind not in {"youtube", "local"}:
            raise ValueError(f"source {slug}: kind must be youtube or local")
        if kind == "youtube" and not source.url.strip():
            raise ValueError(f"source {slug}: youtube kind requires url")
        sources.append(replace(source, kind=kind))
    return sources


def _sources_from_env() -> list[DataSourceConfig]:
    raw = os.environ.get("SOURCES", "[]").strip()
    if not raw:
        return []
    entries = json.loads(raw)
    if not isinstance(entries, list):
        raise TypeError("SOURCES must be a JSON array")
    return _normalize_sources(entries)


def _has_config_env() -> bool:
    return any(
        os.environ.get(key) for key in ("DATA_ROOT", "FISH_SPEECH_BASE_URL", "INFERENCE_PORT")
    )


def _load_dotenv(env_file: Path) -> Path:
    if env_file.is_file():
        load_dotenv(env_file)
        return env_file.resolve().parent
    if _has_config_env():
        return Path.cwd()
    raise FileNotFoundError(f"Config not found: {env_file}. Copy .env.example to .env")


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load ``.env`` into :class:`ProjectConfig`. Paths in the file are relative to its directory."""
    env_file = Path(path or ".env")
    anchor = _load_dotenv(env_file)

    fish_speech = _dataclass_from_env(FishSpeechConfig, "FISH_SPEECH")

    stress = _dataclass_from_env(StressConfig, "STRESS")
    if stress.lexicon_path.strip():
        lexicon = Path(stress.lexicon_path)
        if not lexicon.is_absolute():
            # Resolve once so training export and synthesis share the same file.
            stress = replace(stress, lexicon_path=str((anchor / lexicon).resolve()))
    if stress.variants_path.strip():
        variants = Path(stress.variants_path)
        if not variants.is_absolute():
            stress = replace(stress, variants_path=str((anchor / variants).resolve()))
    if stress.defaults_path.strip():
        defaults = Path(stress.defaults_path)
        if not defaults.is_absolute():
            stress = replace(stress, defaults_path=str((anchor / defaults).resolve()))
    if stress.source_cues_path.strip():
        source_cues = Path(stress.source_cues_path)
        if not source_cues.is_absolute():
            stress = replace(stress, source_cues_path=str((anchor / source_cues).resolve()))

    return ProjectConfig(
        sources=_sources_from_env(),
        storage=StorageConfig(data_root=os.environ.get("DATA_ROOT", "./data")),
        audio_intel=_dataclass_from_env(AudioIntelConfig, "AUDIO_INTEL"),
        segmentation=_dataclass_from_env(SegmentationConfig, "SEGMENTATION"),
        quality=_dataclass_from_env(QualityConfig, "QUALITY"),
        export=_dataclass_from_env(ExportConfig, "EXPORT"),
        pipeline=_dataclass_from_env(PipelineConfig, "PIPELINE"),
        training=_dataclass_from_env(TrainingConfig, "TRAINING"),
        inference=_dataclass_from_env(InferenceConfig, "INFERENCE"),
        fish_speech=fish_speech,
        stress=stress,
        speaker_cluster=_dataclass_from_env(SpeakerClusterConfig, "SPEAKER_CLUSTER"),
        _config_path=anchor / ".env",
    )


PIPELINE_STEPS = ("download", "transcribe", "segment", "cluster", "export")


def resolve_steps(steps: list[str]) -> list[str]:
    """Expand 'all' into the full pipeline."""
    if "all" in steps:
        return list(PIPELINE_STEPS)
    return [step for step in PIPELINE_STEPS if step in steps]
