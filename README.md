# Triton GPU Kernel Syntax Analyzer

Yacc-based parser for the Triton GPU kernel language subset.
Validates syntactical structure and updates symbol tables with semantic roles.

## Build

Requires `bison`, `flex`, and `gcc` (tested on WSL Ubuntu).

```bash
make            # build triton_parser
make clean      # remove generated files
```

## Usage

```bash
./triton_parser <source_file>
```

- **stdout**: symbol tables with semantic types, success/failure message
- **stderr**: syntax error messages with line numbers
- **exit code**: 0 = valid, 1 = errors found

## Examples

Extract sample kernels from the TritonBench dataset and run them:

```bash
cd tests/scripts
python3 extract_kernels.py              # lists extracted kernels
python3 extract_kernels.py --run-parser # runs parser on all 278 kernels
```

Or test individual files directly:

```bash
./triton_parser path/to/kernel.triton
```

Real-world kernel dataset sourced from [TritonBench](https://github.com/triton-lang/tritonbench) (`TritonBench_G_v1`).

## Tests

Requires `python3` and `pytest`.

```bash
make test                                              # run all 249 tests
python3 -m pytest tests/test_parser.py -k curated      # 112 curated kernels
python3 -m pytest tests/test_parser.py -k adversarial  # 100 invalid kernels
python3 -m pytest tests/test_parser.py -k custom       # 35 targeted cases
```
