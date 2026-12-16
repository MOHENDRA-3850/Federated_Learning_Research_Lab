"""Communication volume accounting (separate upload and server broadcast)."""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class CommunicationTracker:
    """Tracks per-round and cumulative upload vs. broadcast bytes."""

    round_records: List[Dict[str, float]] = field(default_factory=list)
    total_upload_bytes: int = 0
    total_broadcast_bytes: int = 0

    def record_round(self, round_idx: int, upload_bytes: int, broadcast_bytes: int) -> Dict[str, float]:
        """Record upload and broadcast byte volumes for one communication round."""
        self.total_upload_bytes += int(upload_bytes)
        self.total_broadcast_bytes += int(broadcast_bytes)
        rec = {
            "round": round_idx,
            "upload_mb": round(upload_bytes / (1024 * 1024), 4),
            "broadcast_mb": round(broadcast_bytes / (1024 * 1024), 4),
            "round_comm_mb": round((upload_bytes + broadcast_bytes) / (1024 * 1024), 4),
        }
        self.round_records.append(rec)
        return rec

    def summary(self) -> Dict[str, float]:
        """Return cumulative upload, broadcast, and total communication totals in MB."""
        return {
            "total_upload_mb": round(self.total_upload_bytes / (1024 * 1024), 4),
            "total_broadcast_mb": round(self.total_broadcast_bytes / (1024 * 1024), 4),
            "total_comm_mb": round((self.total_upload_bytes + self.total_broadcast_bytes) / (1024 * 1024), 4),
        }
