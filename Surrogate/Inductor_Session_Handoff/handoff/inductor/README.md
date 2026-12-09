# Project handoff: start the inductor surrogate example

Prepared 20 November 2026 (Europe/Amsterdam). This is a handoff, not a completed
inductor experiment. Read `START_NEXT_SESSION.md` for a paste-ready next-session prompt.

## 1. Start here

The user wants to extend a working circuitRF transmission-line surrogate workflow
to a simple inductor, eventually supporting Cadence Virtuoso as well. Existing
work includes microstrip surrogates, CPWG transfer learning, a CPWG PCell, and an
attempted 3D EM run. No inductor dataset, trained inductor model, or Virtuoso
automation has been implemented here.

Actual project root (one level below the outer shared workspace):

```text
C:\Users\14765\Documents\VScode\AI_Assisted_RFIC_Design\Automated-TL
```

Use PowerShell, this working directory, and `.\.venv\Scripts\python.exe`.
The existing environment works; do not recreate it unnecessarily.

```powershell
Set-Location 'C:\Users\14765\Documents\VScode\AI_Assisted_RFIC_Design\Automated-TL'
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py check
.\.venv\Scripts\python.exe automation\probe_inductor_environment.py
```

The probe only reads MCP schemas, solver inventory and installed documentation;
it starts no simulation and makes no CAD changes. Its generated output is in
`automation/reports/inductor_handoff/`. It was tested successfully on 20 November:
circuitRF 1.6.0, 20 MCP tools, no documentation failures, zero simulations started.
Read-only snapshots of the successful discovery are also copied into this handoff
folder, so the next session does not depend on ignored report files.

## 2. Existing project and results

All completed line datasets below use 90–140 GHz with 201 frequency points.
Port reference impedance is 50 ohm. Characteristic line impedance Zc is a
different quantity from the network cube's port reference `Z0`.

| Experiment | Data | Existing model / report |
|---|---|---|
| Fixed-height microstrip, W/L | `datasets/tl_em/`: 512 designs, 410 train / 51 validation / 51 test; 30-cell cross-section reference | `results/mlp_comparison/mlp.pt`, `REPORT.md` |
| Coarse microstrip | `datasets/tl_em_v1/`: 10-cell cross-section mesh | Compared with refined reference, schematic and MLP in `results/mlp_comparison/` |
| Height-aware microstrip, W/L/h | `datasets/tl_em_wlh/`: 2,048 designs, 1,638 / 205 / 205 | `results/mlp_height_comparison/mlp.pt`, `REPORT.md` |
| CPWG with ideal continuous side grounding | `datasets/cpwg_continuous_ground/`: 352 designs, 256 / 32 / 64 | `results/cpwg_transfer/REPORT.md`; models under `independent/` and `transfer/` |
| CPU / workflow comparison | Existing line predictions and separate loading / export timings | `results/rf_benchmark/`, `results/mlp_cpu_workflow/` |

Microstrip design bounds: W=0.4–1.6 mm, L=5–12 mm, h=0.254–0.508 mm
for the height-aware dataset; original fixed h=0.508 mm. CPWG additionally varies
each gap G=0.2–0.8 mm with 1 mm side-ground rails. These are **line bounds**,
not proposed inductor bounds.

The CPWG comparison reused the microstrip W/L/h checkpoint and cached six-port
cross-section results. It recovered coupled per-unit-length operators and imposed
ideal side grounds continuously. It did not run physical via fences in full-wave
3D. The older 224-design end-shorted aggregate remains separate; do not mix it
with the 352-design continuous-ground labels.

CPWG training used nested budgets 32/64/128/256, two arms and five paired target
seeds (20261116–20261120): 40 runs. Source pretraining is fixed across those seeds;
its variability was not sampled. Both target networks have 14 encoded inputs,
three 128-unit SiLU layers, four outputs, and 35,460 parameters; all layers train.
At 256 training designs, mean held-out complex S11 RMSE was approximately
0.003575 independent versus 0.002532 transfer. This is evidence for this finite
training protocol and reference, not proof of a universal transfer advantage.

Existing consolidated PDFs:

- `output/pdf/TL_MLP_Project_Summary.pdf`
- `output/pdf/TL_MLP_CPU_Workflow_Comparison.pdf`
- `output/pdf/CPWG_Transfer_Learning_Comparison.pdf`

For deeper reproduction: `automation/README.md`,
`automation/CPWG_CONTINUOUS_GROUND_WORKFLOW.md`, and
`automation/CPW_TRANSFER_LEARNING_PLAN.md`. Some earlier planning text is
superseded by the completed continuous-ground workflow and final reports.

## 3. MCP: connection, discovery, and calls

Implementation: `automation/circuitrf_mcp.py`, using the official Python MCP v1
SDK (`mcp>=1.30,<2`). It starts circuitRF's local **stdio** server and initializes
`ClientSession`. No HTTP endpoint, API key, separately running server or GUI is
needed. Closing the Python context closes its server process.

The wrapper locates `circuitRF.com` via PATH, `CIRCUITRF_COMMAND`, or LOCALAPPDATA,
then runs `serve --root ... --print-config` to obtain the current executable.
This avoids hardcoding `app-1.6.0`. `.mcp.json` is a host-importable configuration
snapshot, not automatic registration in the chat; regenerate it after moves or updates.

```powershell
# Global options precede the subcommand.
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py --output automation\reports\tools.json tools
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py reference
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py reference em-setup
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py read TL/layout/TL.clay
.\.venv\Scripts\python.exe automation\circuitrf_mcp.py --timeout 14400 call run --arguments-file handoff\inductor\em_run_TEMPLATE.json
```

**The final command is a template and will not work until the new inductor setup
exists.** Do not run it as a connectivity test. Use the first commands or probe.

For a Python script placed in `automation/`:

```python
import asyncio
from circuitrf_mcp import connect, call_tool
from generate_em_dataset import unpack, cube_array

async def main():
    async with connect(timeout=14400) as session:
        # Run only after creating and checking the new inductor setup.
        payload = await call_tool(session, "run", {
            "analysis": "em",
            "path": "Inductor/em/Inductor.cem",
            "workspace": ".cws",
            "output": "results/inductor/nominal.s2p",
        })
        document = unpack(payload)
        # Inspect result.shape / cube axes before interpreting result.groups.
        # cube_array(cube) converts a returned real/complex cube to NumPy.

asyncio.run(main())
```

Keep one initialized MCP session open across dataset cases. `unpack` supports
structuredContent and text JSON; do not assume content is already the native
result. `cube_array` is generic; `arrays_from_result` and `validate_arrays` in the
same module are **uniform-line-specific** and must not be copied unchanged.

Use the current tool schemas before constructing arguments:

- `check`: `{"path":"Inductor/em/Inductor.cem"}`
- `explain`: `{"path":"Inductor/em/Inductor.cem"}`
- `run`: `{"analysis":"em", "path":..., "workspace":".cws", "output":...}`
- `solver`: `{}` for inventory, no expensive GPU capability request needed.
- `reference`: `{"topic":"components","type":"SPIRAL"}` for built-in inductor.

Other available tools include create, render, netlist, read, impedance, history
and batch. The server's `batch` tool says to open a restore batch before CAD
modifications and close it afterwards. Follow its current returned rules; its
schema is copied into `mcp_schemas.json`. Documentation/output generation alone
does not require changing the existing CAD designs.

On this host, sandboxed native launches can fail to resolve the Documents parent
path. The ordinary MCP client prefix already has approved use; the new probe
also succeeded with approved execution outside the sandbox. If a real sandbox
failure recurs, use the platform's escalation request for that specific command;
do not change workspace boundaries or invent another endpoint.

## 4. EM methods, current setup, and stopped run

Explicitly distinguish these methods in every new report:

1. **Cross-section / quasi-static EM:** completed microstrip and CPWG datasets.
   Mesh discretizes the transverse cross-section; uniform-line propagation
   creates length/frequency responses. This cannot model arbitrary spirals.
2. **Full-wave planar EM:** `AnalysisKind: "Planar"`; suitable only within its
   documented layered-conductor and vertical-connection limits. Use `check`
   and `explain`, inspect the chosen solver and all diagnostics.
3. **3D full-wave openEMS FDTD:** external openEMS is installed and tested.
   Its applicability, losses, ports and mesh still need checking for each design.

The installed docs explicitly support `AnalysisKind: "Planar"` and
`"CrossSection"`; omitting it selects Auto. Set the intended method explicitly.
The installed MCP topic is `em-setup`; `mom-engine` is not a valid MCP topic in
1.6.0 even though a web documentation page has that name.

**Stopped CPWG run:** On 19 November the user asked to stop the first excitation
and run it manually. The solver processes exited; port 2 never started. Do not
restart it as part of the inductor task. Last recorded p1 progress was about
11 minutes and -32 dB energy, short of the requested -60 dB. The run JSON is
empty, and no complete S-parameter result was produced. `status.json` still
incorrectly says `running` after cancellation; do not treat it as live-process or
completion evidence. These observations were rechecked from saved files on
20 November; do not claim a later manual run has completed without fresh evidence.

Relevant files:

- Live PCell: `CPWG_PCell/layout/CPWG_PCell.clay`
- Generator: `pcell-kit/cpwg.py`, kit registry and symbol beside it
- Flat EM snapshot with explicit parent ports: `CPWG_PCell/layout/CPWG_PCell_EM.clay`
- Valid 3D setup: `CPWG_PCell/em/CPWG_PCell_openems_3d.cem`
- Runner: `automation/run_cpwg_fullwave.py`; reporter: `report_cpwg_fullwave.py`
- Partial raw runs: `results/CPWG_PCell_openems_3d.openems/p1/`, `p2/`
- Checks, explain, exact input snapshots: `results/cpwg_pcell_fullwave/`
- Inspected cross-section image: `output/layout/CPWG_PCell_3D_cross_section.png`

The runner's top docstring still says planar, but its actual default is the
3D openEMS setup. Its flat-layout preparation is hardcoded to CPWG_VIA, so
`--setup` alone does not turn it into an inductor runner. Its `pilot` action
only reduces the number of frequency samples; that generally does **not**
meaningfully shorten a broadband FDTD simulation. Do not use it as a cheap
inductor pilot without reviewing mesh, bandwidth, decay and actual solver work.
The report helper was prepared but not end-to-end tested against a completed
openEMS result because the run was stopped.

The nominal CPWG 3D setup contains 56 physical vias; two 50-ohm lumped ports;
20 cells/wavelength, grading 1.3, thirds rule, min cell parameter 10 um,
8 PML cells, -60 dB end criterion and 200,000 max steps. Actual preflight grid:
312 × 135 × 41 = 1,726,920 cells. Run uses separate broadband excitations per
port, not 201 independent time-domain solves. Runtime estimate was optimistic:
measured tens of millions of cell updates/s made the full job much slower.

Important limitations of this export: metals are **PEC**, so conductor loss is
omitted; dielectric loss uses constant conductivity fitted at 115 GHz; ports
include lumped launch effects; finite bottom ground; CellConstantMaterial=true
without edge averaging; no mesh-convergence evidence. In particular, do not use
this PEC workflow to claim realistic inductor resistance or Q.

The first planar CPWG attempt was refused because 0.508 mm ground vias gave
k*l=2.852 at 140 GHz versus its 0.3 limit for a uniform vertical basis. Its
archived setup is `results/cpwg_pcell_fullwave/planar_refused_input.cem`.
Do not bypass numerical validity checks.

Installed solver as freshly reported by MCP:
`%LOCALAPPDATA%\circuitRF\solvers\openems\0.37.0\openEMS\openEMS.exe`
(openEMS 0.37.0 / CSXCAD 0.7.0). Palace, Gmsh and EMerge are not installed.
Do not reinstall openEMS or start installing alternative solvers without a
concrete need. No completed 3D inductor run is available.

For an **existing, prepared** CPWG geometry only, these are the working commands:

```powershell
.\.venv\Scripts\python.exe automation\run_cpwg_fullwave.py check
.\.venv\Scripts\python.exe automation\run_cpwg_fullwave.py explain
# Do not run the following for this handoff / new inductor task:
# .\.venv\Scripts\python.exe automation\run_cpwg_fullwave.py run
# .\.venv\Scripts\python.exe automation\report_cpwg_fullwave.py
```

Equivalent native CLI pattern for a NEW prepared inductor setup:

```powershell
$rfLauncher = Join-Path $env:LOCALAPPDATA 'Programs\circuitRF\circuitRF.com'
& $rfLauncher check 'Inductor/em/Inductor.cem' --json
& $rfLauncher explain 'Inductor/em/Inductor.cem' --json
# Starts a simulation; only after validating the setup:
& $rfLauncher em 'Inductor/em/Inductor.cem' -o 'results/inductor/nominal.s2p' --json
```

Use `--trust-kit pcell-kit` only when this workspace's reviewed Python kit is
actually needed. For native JSON/log capture and provenance, adapt the subprocess
pattern in the CPWG runner, not its CPWG-specific geometry builder.

## 5. Geometry and technology conventions

Current default technology: `tech/pcb-2layer_RO4350B_20mil_1oz.ctech`.
It is a **PCB**, not an RFIC process: RO4350B er=3.66, tan(delta)=0.0037,
0.508 mm substrate, 35 um copper, conductivity 58 MS/m. Drawing layers are
Top Copper=1, Bottom Copper=2, Drill=7. Stackup names differ from drawing-layer
names (e.g. `Top Copper (1 oz)` versus `Top Copper`). Use exact stackup names in .cem.

The current copper-rule floor used by the PCell is 152.4 um. Consequently the
built-in SPIRAL's 10 um defaults are not valid drop-in dimensions for this PCB
technology. Inspect the intended inductor technology before choosing dimensions.
If using an RFIC/MMIC example, use a separate technology/workspace rather than
silently replacing the existing PCB defaults. The Virtuoso screenshot from the
conversation was of a PCell label/bounding box, not imported process geometry.
No Cadence PDK, layer map, licenses or running-session integration are configured.

`.clay` coordinates are integer DBU; at DbuPerMicron=1000, 1 DBU=1 nm,
1 mm=1,000,000 DBU. PCell declared length defaults use SI metres; runtime
geometry receives converted DBU. Preserve that distinction. `$type` must be
the first field in each native shape object. `LayoutRef` is workspace-relative,
not .cem-relative. The original `TL/layout/TL.clay` was preserved.

Native generated-child pins/labels did not become external EM excitations in
the tested CPWG flow. Its 3D builder also did not recover the in-memory PCell
cache. An exact flat snapshot plus explicit **parent-level port labels** solved
this. Reuse the approach when needed, but inspect the new component's actual
terminal layers and locations; do not assume every PCell has the same issue.

## 6. Existing MLP implementation and how to adapt it

Useful code:

- `train_mlp.py`: `MLP` class, generic optimizer loop, complex S11 error metrics.
- `train_mlp_height.py`: train-only scaling, checkpoint replay, history, hashing.
- `train_cpwg_transfer.py`: matched two-arm experiment, function-preserving
  input/output scaling transformation, paired seeds, locked-test handling.
- `mlp_predictor.py`, `predict_mlp*.py`: load once and repeated inference APIs.
- `benchmark_rf.py`, `compare_mlp_height.py`, `benchmark_mlp_cpu_workflow.py`:
  timing definitions and measurement patterns.

Historical architecture: three 128-unit SiLU hidden layers and a linear head.
Line outputs are Re/Im(S11), Re/Im(Zc). Frequency is an explicit raw input;
each geometry–frequency pair is a training row. The original line encoding adds
L*f and phase harmonics, making 12 W/L/f features; height makes 13; gap makes 14.
Those fixed line-phase harmonics encode uniform-line physics and should **not**
be copied blindly into a spiral surrogate. Start with geometry and frequency,
appropriately scaled; validate any new feature engineering on validation data.

The line trainers are not generic inductor training commands: they contain
hardcoded bounds, shapes, Zc targets, file paths and evaluation baselines. Create
separate `train_inductor_mlp.py` / predictor modules with a clear input schema.
Do not pass an inductor NPZ to an existing trainer unchanged.

Historic optimizer: AdamW lr=0.002, weight decay=1e-6; standardized component-wise
MSE; up to 600 epochs; validation every five epochs; ReduceLROnPlateau factor 0.5,
patience eight validation checks, minimum lr=1e-5; early stop after 120 epochs
without validation improvement. Scales fit to training geometries only.

**Batch size discussion to carry forward:** 2048 was inherited from the original
microstrip configuration, not proven optimal by a search. It means frequency
rows per weight update, not designs. For 32 CPWG designs, 32×201=6432 rows,
only four updates/epoch; for 256 designs, 51,456 rows and 26 updates/epoch.
Do not present 2048 as an optimized setting. If tuning the next experiment,
compare smaller batches on validation data, record learning rate, elapsed time,
epochs and optimizer steps, and disclose the chosen budget policy. Same epochs
across different data sizes do not mean equal update counts. Same-protocol
comparisons answer a different question from separately tuned best-performance
comparisons. Existing test labels have already been evaluated; do not silently
reuse them to select new settings for claims of untouched-test performance.

Existing commands for reference (not needed to start the new example):

```powershell
# Evaluation only; does not retrain the old W/L network.
.\.venv\Scripts\python.exe automation\train_mlp.py --evaluate-only
.\.venv\Scripts\python.exe automation\predict_mlp_height.py --width-mm 0.9 --length-mm 8 --height-mm 0.381
.\.venv\Scripts\python.exe automation\predict_cpwg_surrogate.py --method transfer --width-mm 1 --length-mm 7 --height-mm 0.508 --gap-mm 0.5
```

## 7. Concrete next-session inductor workflow

The following is a proposed implementation sequence, not work already done.

1. **Inspect the built-in SPIRAL and choose a platform.** The installed component
   is placeable and simulatable, with N (turns), W (trace width), S (spacing), Din
   (inner opening). Terminal 1 is outer; terminal 2 is inner and escapes on bridge
   metal. Whole quarter turns are drawn. The circuit model is an estimate using
   partial inductances, skin-effect resistance and approximate capacitances.
   This provides a useful schematic baseline, not EM ground truth. Its native
   documentation recommends extracting the drawn part through `run` with
   `analysis="em"` and `component="SPIRAL ..."` (output required); discover the
   technology resolution and actual extraction method before running it.

2. **Resolve meaningful missing choices early.** Determine PCB versus RFIC/MMIC
   technology, frequency band and whether the device is grounded or floating.
   Inspect available shipped technologies and any user-provided design first.
   If those choices are still absent, ask the user a focused question while
   continuing read-only discovery. Do not automatically inherit 90–140 GHz,
   microstrip dimensions or 10 um defaults on the current PCB.

3. **Create one separate nominal example.** Prefer the built-in simple square
   spiral initially. Use its actual bridge and vias if present, inspect terminal
   ordering, check DRC and render geometry/cross-section. Keep stackup/ground
   treatment explicit. Save schematic, layout, tech and EM setup independently
   from TL/CPWG examples. If making a new PCell, start from the existing SDK
   conventions but do not modify CPWG_VIA to pretend it is an inductor.

4. **Validate an EM pilot before a sweep.** Set Planar explicitly if it supports
   the chosen stackup/bridge; otherwise assess a suitable 3D route using current
   solver inventory. Compare at least two useful mesh resolutions on the
   nominal design and representative corners, recording the difference and
   expense. Include conductor loss if resistance/Q are targets; verify the
   exporter actually retains it. Check passivity, reciprocity, units, reference
   planes and solver termination. Do not enforce S11=S22 just because the
   schematic model is symmetric: inner and outer physical terminals differ.

5. **Choose observable definitions, then freeze a dataset plan.** Retain the
   full complex two-port S-matrix with port order and references. A sensible
   surrogate predicts its real/imaginary components (eight outputs if all four
   S entries are modeled). This preserves the ability to derive impedances and
   alternative terminations. If the user only needs a grounded one-port,
   define and model that termination explicitly instead. Do not train an
   inductor's line characteristic Zc: it is not the relevant observable.

   With equal real reference R0, convert S to Z using a linear solve equivalent
   to Z=R0*(I+S)*(I-S)^(-1), guarding ill-conditioned frequencies. For a floating
   two-terminal excitation I1=-I2, define
   Zd=Z11+Z22-Z12-Z21. Then L_eff=Im(Zd)/(2*pi*f) and
   Q_series=Im(Zd)/Re(Zd), only where the device is inductive, the denominator
   is positive and numerically resolved, and the definition remains useful.
   Other port terminations give other impedances; never silently substitute
   50-ohm-terminated Zin for this differential definition. Report self-resonance
   only with a stated definition and a band that brackets it; do not extrapolate
   a resonance outside the simulated sweep.

6. **Generate a modest, resumable first dataset.** Freeze fabrication-valid
   bounds for N/W/S/Din; choose admissible discrete turns and cover continuous
   dimensions using a space-filling plan plus boundary/nominal cases. Set the
   count using measured pilot cost, not an assumed solver speed. Split complete
   designs before flattening frequency rows. Group related duplicates/variants
   where needed to prevent leakage. Cache one EM case per geometry and reuse
   it across seeds and model experiments. Refine selected coarse cases to create
   a small high-fidelity set if coarse-to-refined transfer is studied.

7. **Train an independent baseline first.** Reuse the MLP implementation and
   scaling/checkpoint machinery; adapt geometry features and the output head.
   Use the same reference/splits to compare schematic, coarse EM and MLP against
   refined EM. A microstrip checkpoint is a weak and untested starting point for
   a spiral: the geometry meanings/output quantities differ. More natural
   transfer experiments are simple-inductor → more complex-inductor or coarse
   planar EM → refined EM for the same geometry. Propose and test them rather
   than claiming line weights necessarily transfer. If comparing transfer,
   use matched target data, architecture, seeds and explicit training budgets.

8. **Evaluate accuracy and cost.** Primary complex-S error; magnitude error;
   wrapped phase error masked near deep nulls; impedance/L/Q errors only where
   well-conditioned. Summarize per-design distributions and worst cases as
   well as means. Measure single-design latency for the whole spectrum, vectorized
   batch throughput in designs/s, and model loading separately. Distinguish warm
   resident inference, fresh-process startup, input preparation, file/CSV export,
   EM acquisition, training and reusable pretraining costs. Use consistent plot
   legends and explain reference/mesh before model results in the report.

9. **Keep a portable boundary.** Separate geometry/technology description,
   simulator adapter, canonical dataset, trainer and evaluator. circuitRF and a
   future Virtuoso/EM adapter should produce the same dataset schema and units.
   Cadence automation still needs its own PDK, simulator access and environment;
   it is an intended extension, not currently available functionality.

Suggested new folders (do not confuse these with existing files):

```text
Inductor/{schematic,layout,em}/
automation/inductor/{geometry.py,simulator_circuitrf.py,dataset.py,metrics.py}
automation/{generate_inductor_dataset.py,train_inductor_mlp.py,predict_inductor.py}
datasets/inductor_v1/{manifest.json,cases/,dataset.npz,validation/}
results/inductor_v1/{REPORT.md,mlp.pt,training_config.json,plots/}
```

Proposed canonical NPZ: `geometry_id[N]`, `split[N]`, `geometry_parameters[N,P]`,
`parameter_names[P]`, `frequency_hz[F]`, `s[N,F,2,2]`, `port_zref_ohm[2]` for the
initial fixed-real-reference case. Store units, terminal/termination definitions,
technology hash, solver/version, method, conductor-loss policy, mesh settings,
timings and input hashes in the manifest and per-case provenance. Derived L/Q
should have explicit validity masks and definitions. This schema is a proposal;
no such inductor NPZ currently exists.

## 8. Preservation and local workflow

- User prefers execution over repeated confirmations. Inspect available context
  first; ask only for genuinely missing design choices. Do not restart the
  stopped CPWG job or launch a large sweep as a side effect of discovery.
- Preserve existing layouts, tech defaults, trained weights and published
  comparisons. New experiments get separate output directories.
- `datasets/`, `results/`, `tmp/`, `.generated-cells/`, `.venv/` and
  `automation/reports/` are Git-ignored. Do not stage generated data, caches,
  checkpoints or solver work folders. This handoff does not stage or commit.
- Git may require an explicit `safe.directory` for this checkout; use
  `git -c safe.directory=C:/Users/14765/Documents/VScode/AI_Assisted_RFIC_Design/Automated-TL ...`
  rather than altering global configuration.
- Existing tests: `test_cpwg_pcell.py`, `test_cpwg_transfer.py`,
  `test_mlp_height.py`, `test_rf_metrics.py`. Run checks relevant to actual edits;
  do not regenerate datasets or train old models merely to establish connectivity.
- Existing requirements: `requirements-mcp.txt`, `requirements-dataset.txt`,
  `requirements-training.txt`; the latter includes the first two. Python 3.13.9,
  torch 2.15.0+cpu and numpy 2.5.4 were recorded in the existing experiments.
  Use the next session's installed versions when writing new provenance.

Local installed MCP references are the tested source of API truth. Upstream
entry points for later documentation lookup:
https://github.com/potatobeanradio/circuitRF and
https://potatobeanradio.github.io/circuitRF/ . These links are pointers, not a
claim that current upstream behavior matches the installed 1.6.0 build.
