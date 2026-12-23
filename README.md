# Raijin

Raijin is a single-head MXINT8 attention accelerator built from three reusable
blocks: a dot-product unit (DPU) array, a GEMM accumulate array, and a softmax
unit. One controller runs attention two ways on the same hardware:

- **Unfused**: S = QKᵀ into a score buffer, batch softmax per row, then O = P·V.
- **Fused**: keys stream past four query rows with base-2 online softmax, so the
  N×N score matrix is never stored.

The softmax-to-V path has an exact mode (16-entry LUT, 9×8 multipliers) and two
multiplier-free modes where each probability is one or two powers of two, so
P·V becomes shifts and adds. Every RTL block is bit-exact with the Python golden
model in `model/`.

The same Verilog targets sky130 through OpenLane 2 (LibreLane) and the Arty
A7-100T through Vivado.

## Layout

| Path | Contents |
| --- | --- |
| `model/raijin_model.py` | Bit-exact golden model, quantisation helpers, FP32 reference |
| `model/accuracy.py` | Accuracy study of every numeric variant against FP32 |
| `rtl/` | Core RTL (Verilog-2005) |
| `tb/` | cocotb tests (block level and full pass) |
| `openlane/` | OpenLane 2 config for the sky130 macro |
| `fpga/` | Arty A7-100T top, UART bridge, constraints, Vivado scripts, host script |
| `docs/` | Numerics and architecture notes |
| `learn/` | Seven beginner builds that run in the browser (Google Colab) |
| `scripts/dock.sh` | Runs any command inside the `hpretl/iic-osic-tools` container |

## Quick start (WSL or Linux with Docker)

```bash
scripts/dock.sh python3 model/raijin_model.py        # golden model self-check
scripts/dock.sh python3 tb/run_tests.py all          # every cocotb test (Icarus)
scripts/dock.sh python3 model/accuracy.py            # accuracy table
scripts/run_openlane.sh                              # sky130 RTL-to-GDS
```

The container image `hpretl/iic-osic-tools` bundles Icarus Verilog, Verilator,
cocotb, Yosys, LibreLane (OpenLane 2) and the sky130 PDK, so nothing needs to be
installed on the host besides Docker.
