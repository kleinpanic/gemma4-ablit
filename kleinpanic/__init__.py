"""Import marker for kleinpanic Gemma 4 tooling.

Public symbols re-exported here are stable API surface for downstream
integrations (notebooks, evaluation pipelines, etc.). Internals stay private
under their submodules.
"""

# Semantic version. Bumped at milestone close; v0.1.0 covers Phases 1.1, 1.2,
# 2 (BF16 abliteration with TrevorS-aligned math + invariant guards), 3
# (NVFP4 quantization + vLLM smoke wired), and the unified pipeline dashboard
# with full resumability via --resume. v0.3.0 lays the V2 multi-Gemma-4
# family preset registry foundation (`kleinpanic.presets`) — V1 31B-IT code
# paths remain unchanged.
__version__ = "0.3.0"

# Pipeline / milestone version — separate from package version so users can
# tell whether the artifacts on disk were produced by the current code.
PIPELINE_VERSION = "milestone-v1.0"
