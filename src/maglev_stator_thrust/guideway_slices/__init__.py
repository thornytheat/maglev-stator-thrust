"""Long-stator guideway substation telemetry slicing and canonical ordering."""

from .contracts import (
    SegmentPartitionPlan,
    SliceDiagnostics,
    SlicePolicy,
    SlicedSegment,
    StatorReading,
)
from .service import GuidewaySliceEngine

__all__ = [
    "GuidewaySliceEngine",
    "SegmentPartitionPlan",
    "SliceDiagnostics",
    "SlicePolicy",
    "SlicedSegment",
    "StatorReading",
]
