from pathlib import Path
from pydantic import Field
from service.settings import Settings, ROOT


class AgenticSettings(Settings):
    agentic_allow_model_calls: bool = False
    agentic_rerank_enabled: bool = True
    agentic_reflect_enabled: bool = True
    agentic_fast_path_enabled: bool = True
    agentic_candidate_count: int = Field(default=20, ge=20, le=20)
    agentic_retry_candidates: int = Field(default=40, ge=21, le=50)
    agentic_condition_scan_limit: int = Field(default=200, ge=40, le=500)
    agentic_generation_reserve_seconds: float = Field(default=15, ge=0, le=30)
    agentic_max_corrections: int = Field(default=2, ge=0, le=2)
    agentic_max_model_calls: int = Field(default=5, ge=1, le=5)
    agentic_token_reservation: int = Field(default=64000, ge=1000, le=200000)
    agentic_reranker_path: Path = ROOT / 'models' / 'bge-reranker-base'
    agentic_embedding_path: Path = ROOT / 'models' / 'filmreview-sbert'
    agentic_reranker_revision: str = '2cfc18c9415c912f9d8155881c133215df768a70'
    agentic_reranker_batch: int = Field(default=8, ge=1, le=8)
    agentic_reranker_max_length: int = Field(default=256, ge=128, le=384)
    agentic_reranker_threads: int = Field(default=4, ge=1, le=8)
    agentic_calibration_path: Path | None = None
    # Scores are raw ranking logits. No uncalibrated probability threshold.
    session_dir: Path = ROOT / 'var' / 'agentic' / 'sessions'
    cache_enabled: bool = False


def local_d_path(path):
    path = Path(path).resolve()
    return path
