"""Hotpath: JIT behavioral compiler and continual-routing proxy for production AI agents."""

from .config import HotpathConfig, ModelPricing
from .diversity import DiversityFilter, DiversityReport
from .drift import DriftDetector, DriftEvent, hash_prompt, hash_schema
from .extractor import StructuredOutputAssembler, ExtractionResult, extract_entities
from .fisher import ClampedDecoupledFisher
from .store import TraceStore, TraceRecord, SkillRecord
from .detector import HotpathDetector, DetectedHotpath
from .compiler import SkillCompiler, CompiledSkill
from .router import ContinualBouncer, RouteDecision
from .shadow import ShadowEvaluator, ShadowReport
from .audit_html import render_shadow_audit_html, write_shadow_audit_html

__version__ = "1.7.0"

__all__ = [
    "HotpathConfig",
    "ModelPricing",
    "DiversityFilter",
    "DiversityReport",
    "DriftDetector",
    "DriftEvent",
    "hash_prompt",
    "hash_schema",
    "StructuredOutputAssembler",
    "ExtractionResult",
    "extract_entities",
    "ClampedDecoupledFisher",
    "TraceStore",
    "TraceRecord",
    "SkillRecord",
    "HotpathDetector",
    "DetectedHotpath",
    "SkillCompiler",
    "CompiledSkill",
    "ContinualBouncer",
    "RouteDecision",
    "ShadowEvaluator",
    "ShadowReport",
    "render_shadow_audit_html",
    "write_shadow_audit_html",
]
