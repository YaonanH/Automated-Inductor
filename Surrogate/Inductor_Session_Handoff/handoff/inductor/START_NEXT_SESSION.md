# Paste this into the next session

Continue the RF surrogate project with a simple inductor example. First read
`Automated-TL/handoff/inductor/README.md` (or `handoff/inductor/README.md` if your
cwd is already Automated-TL), plus `manifest.json` and the installed reference
snapshots beside it. The actual project is:
`C:\Users\14765\Documents\VScode\AI_Assisted_RFIC_Design\Automated-TL`.

Use the existing `.venv\Scripts\python.exe` and
`automation/circuitrf_mcp.py` stdio MCP client. You can run the read-only
`automation/probe_inductor_environment.py` to refresh schemas and solver inventory.
There is a built-in `SPIRAL` with N/W/S/Din and bridge-metal inner-terminal escape;
inspect it as the initial candidate. No inductor dataset or trained model exists yet.

Start by establishing the intended inductor technology, frequency band and port
termination. Inspect available designs/technologies before asking me for missing
choices. The current default is a two-layer RO4350B PCB; do not put a 10 um
RFIC spiral on that stackup or automatically reuse the old 90–140 GHz band.
Build a separate nominal example, validate geometry/ports/EM method and losses,
measure pilot runtime and mesh sensitivity, then prepare a resumable dataset and
an independent MLP baseline. Reuse the infrastructure, not the line-specific Zc
targets, phase features or hardcoded geometry assumptions. Preserve full complex
S-parameters; define impedance/L/Q and valid bands explicitly if required.

Prior completed line references are quasi-static cross-section EM. The physical
CPWG openEMS run was stopped at my request in excitation 1; no completed full-wave
S-parameters exist. Its stale status file says running. Do not restart it. The
tested openEMS export uses PEC metal, so it is unsuitable for claiming realistic
inductor conductor loss/Q without a verified change of method.

For training, frequency is an input and a geometry–frequency pair is one row.
Split by whole design. Batch size 2048 was an inherited default, not tuned;
evaluate suitable batches using validation data and report optimizer steps as
well as epochs/time. For any transfer-learning comparison use matched target
data and paired seeds; simple-inductor or coarse-to-refined transfer is a more
natural starting hypothesis than automatically copying microstrip weights.
Keep datasets/results/checkpoints ignored and unstaged. The longer-term goal is
a simulator-independent dataset/training workflow with circuitRF and eventually
Cadence Virtuoso adapters; Virtuoso integration is not implemented yet.
