# NRA Toolbox Decisions — 2026-09-21

## Use now

- Serena — verified at https://github.com/oraios/serena; code intelligence and focused refactoring only.
- Sourcebot — verified at https://github.com/sourcebot-dev/sourcebot; cross-repository search only.
- vLLM — benchmark consumer, not an NRA runtime dependency.
- megfile — correct repository is https://github.com/megvii-research/megfile; optional cloud filesystem adapter for benchmark harnesses.

## Conditional

- Squish — https://github.com/demureiskander/squish; GPLv3 macOS Swift image conversion/compression. External preprocessing only; do not embed or call it lossless without evidence.
- Manticore Search — only if Registry is revived; Registry is currently frozen.

## Do not use now

- Turbovec: https://github.com/turbovec/turbovec was not verified.
- Headroom: https://github.com/headroomlab/headroom was not verified.
- RepoWise: https://github.com/repowise-dev/repowise was not verified.

## Benchmark references

- https://github.com/lance-format/lance
- https://github.com/mosaicml/streaming
- https://github.com/Lightning-AI/litdata
- https://github.com/webdataset/webdataset
- https://github.com/libffcv/ffcv
- https://github.com/mindspore-ai/mindspore
- https://github.com/datajuicer/data-juicer
