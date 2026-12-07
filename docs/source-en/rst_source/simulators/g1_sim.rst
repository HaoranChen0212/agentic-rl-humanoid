Zero-HLM G1
============

Run fixed Zero-HLM episodes with GR00T and SONIC in Isaac.
RPent supports complete episodes and interactive observation, policy chunks, and humanoid corrections.

Overview
--------

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: Action Models

      GR00T with SONIC whole-body control.

   .. grid-item-card:: Planners

      RPent planners, including Codex.

   .. grid-item-card:: Tasks

      Three Zero-HLM task profiles.

   .. grid-item-card:: Hardware

      GPU environments configured for Isaac and policy inference.

Tasks
~~~~~

.. list-table::
   :header-rows: 1

   * - Profile
     - Task
   * - task1
     - Walk, pick up a banana, and place it in a basket.
   * - task2
     - Place a hat in a low cabinet.
   * - task3
     - Open a door and transport a basket to a stool.

Each profile has 100 fixed initial conditions. Row indices are zero-based.
Tasks 2 and 3 use the same launcher and require matching assets and policy checkpoints.

Observation and Action
~~~~~~~~~~~~~~~~~~~~~~

The following table describes complete-episode mode.

.. list-table::
   :header-rows: 1

   * - Interface
     - Content
   * - Observation
     - The planner receives job status, native episode metrics, and saved first/final RGB frames. These frames are not live observations.
   * - Action
     - Start or stop a complete episode using the configured GR00T and SONIC policy.
   * - Reward / success
     - The evaluator's terminal reason and success field determine native_success. Planner finish does not determine task success.
   * - Task prompt
     - The benchmark profile supplies the policy instruction. The planner instruction describes the experiment.

A repeated row starts a fresh simulator at the same manifest initial condition.
Batch mode runs complete episodes. For paused stepping and humanoid corrections,
use the interactive mode described below. Task 1 recordings also support the
pre-failure restoration workflow at the end of this guide.

Installation and Resources
--------------------------

Install the RPent base package in Python 3.10–3.12:

.. code-block:: bash

   uv venv --python 3.11
   source .venv/bin/activate
   uv pip install -e .

Prepare a Zero-HLM checkout with its scene assets, SONIC files, and a compatible
GR00T checkpoint. Keep its Isaac and policy Python environments separate from
RPent. Use the environment variables required by the existing working
Zero-HLM deployment, including its CUDA toolchain settings.

The supplied launcher validates
asset and protocol hashes before evaluation. Configure your planner using
:doc:`../guides/configure_planner`.

Run a Task
----------

From the RPent checkout, enter the four absolute deployment paths:

.. code-block:: bash

   source .venv/bin/activate
   read -r -p "Zero-HLM checkout: " ZEROHLM_ROOT
   read -r -p "Isaac Python executable: " SIM_PYTHON
   read -r -p "Policy Python executable: " POLICY_PYTHON
   read -r -p "GR00T checkpoint: " G1_CHECKPOINT
   rpent --robot g1_sim --planner codex --codex-sandbox read-only \
     --zerohlm-root "$ZEROHLM_ROOT" --sim-python "$SIM_PYTHON" \
     --policy-python "$POLICY_PYTHON" --checkpoint "$G1_CHECKPOINT" \
     --sim-task task1 --sim-row 9 --sim-max-episodes 1 \
     --sim-timeout-s 600 --planner-timeout-s 900

- Set ``--sim-task`` and ``--checkpoint`` to a matching task/policy pair.
- ``--sim-row`` requests an initial row in the planner prompt.
- ``--sim-max-episodes`` caps the number of episode starts.
- ``--sim-timeout-s`` bounds each episode, including policy and simulator startup. Choose a larger planner timeout.
- ``--sim-device`` selects a CUDA device for both policy and simulation; it defaults to ``cuda:0``.

Stopping an episode ends the simulator and policy processes started for that
episode. Exiting RPent also stops the active episode.

View Results
------------

The default output is a timestamped directory under ``logs/``.
Each ``episodes/episode_NNNN/`` contains:

- ``status.json``: lifecycle phase, native outcome, and process cleanup status.
- ``policy.log`` and ``simulation.log``: startup and execution diagnostics.
- ``checkpoint.json``: the policy checkpoint provenance.
- ``rollout/launch.json``: the evaluated profile and selected manifest row.
- ``rollout/sim/sim_eval/episodes.csv``: native termination reason, control steps, inference count, and image/video paths.

``completed`` means that evaluation ended; inspect ``native_success``
and ``terminal_reason`` to determine task success.
``stopped`` and ``timed_out`` without a native result leave success
unknown. ``observe`` returns saved first/final frames after episode
finalization. Video recording follows the original profile: rows 9, 19, …, 99
have ego and third-person videos.

Interactive Tools and Humanoid Corrections
------------------------------------------

Add ``--sim-interactive --sim-urdf /absolute/path/to/g1_29dof.urdf`` to the
command above. Use an existing G1 body URDF from your whole-body-control checkout.
The simulator Python must provide NumPy and SciPy in addition to the working
Zero-HLM dependencies. The default URDF path assumes a sibling
``GR00T-WholeBodyControl`` checkout with its supplied G1 model.

Wait for ``paused``, call ``get_robot_info`` and ``observe_current``, then
execute one ``groot_act`` chunk. Physics advances only during action tools.
Use ``stop_rollout`` before ``finish``; stopping releases both owned processes.
The session timeout includes startup and time spent waiting for the planner.
The episode budget includes resets.

.. list-table::
   :header-rows: 1

   * - Capability
     - Tools and behavior
   * - State and images
     - ``get_robot_info`` reports joints, limits, frames, and action rate. ``observe_current`` returns current ego, third-person, and mesh-head RGB; ``view_env_state`` retrieves a saved snapshot.
   * - Policy execution
     - ``groot_act`` runs 1–4 chunks, then pauses. Pass an optional task instruction to GR00T. Task 1 consumes 16 control steps per chunk.
   * - Reset
     - ``reset`` restores a manifest initial condition and clears policy history in the same simulator process.
   * - Hands
     - ``set_gripper`` and ``release`` change hand opening. Reference mode holds the body reference through SONIC; legacy mode continues the native full-body policy. The right hand command is binary.
   * - Geometry
     - ``sample_world_xyz`` and ``query_world_map`` use saved mesh-head RGB-D and calibration. Pixel coordinates are [row, column]; returned points use world meters.
   * - Forward kinematics
     - ``forward_kinematics`` calculates both wrist poses and the torso pose. With current joints, it also reports disagreement with Isaac.
   * - Inverse kinematics
     - ``solve_ik`` solves one or both arms with the waist and base fixed. Targets use world xyz and optional wxyz orientation. It reports convergence and residuals without moving the robot.
   * - Corrections
     - ``execute_upper_body`` sets selected arm or waist targets. In reference mode, SONIC tracks the edited motion reference. ``move_to``, ``rotate_wrist``, and ``rotate_waist`` use the same control mode.
       ``lift_wrist`` adds an upward joint bias to SONIC for 32–160 steps, with a requested lift of up to 0.10 m. The bias increases over the first 32 steps and is removed when the call ends. The policy continues to control the hands; check the measured wrist and object displacement after execution.

       Set ``smooth=True`` in ``lift_wrist`` to smooth the selected arm’s joint targets across subsequent commands, including the return to the native policy. Smoothing uses a weight of 0.25 and limits target changes to 0.04 rad per control step; it remains enabled until reset. Check measured motion and task success, since smoothing changes the policy response.

       Use ``servo_wrist`` to request a wrist displacement of up to 0.15 m in world coordinates over 40–160 control steps. It uses measured joint feedback, treats the initial wrist orientation as a soft target, and holds the specified hand opening (0 closed, 1 open). Reset first if arm smoothing is enabled.

       Use ``servo_wrist_path`` to follow 1–4 waypoints in world coordinates over 80–480 control steps, without pausing between waypoints. Starting at the current wrist position, each straight segment must be longer than zero and at most 0.15 m; the total must not exceed 0.45 m. Successful Task 1 placement with this tool has not yet been validated.
   * - Placement validation
     - Call ``begin_placement_validation`` before correction to continue past native success. The mode requires the right hand to open, both wrists to stay at least 0.30 m from the object, and the object to remain within conservative bounds derived from the loaded Task 1 basket USD asset, with speed below 0.025 m/s for 2 seconds.

       ``placement_validation`` records these checks separately from native success. Check the video to confirm that the object rests inside the basket. A fall or the episode step limit ends execution. Reset clears this mode.
   * - Working notes
     - ``read_text_file``, ``list_dir``, and ``write_text_file`` use RPent's memory access policy.

Wrist targets refer to ``wrist_yaw_link``, not the fingertip or a calibrated
grasp point. IK checks wrist agreement with Isaac before solving. In the tested
Task 1 scene, wrist FK agrees within 0.03 mm at reset; the URDF torso origin
differs from Isaac by 10 mm. Use the returned native torso pose for scene measurements.

With ``--sim-controller-mode reference`` (the default), the first motion tool
queries VLA for a starting reference. Consecutive reference tools carry forward
the last applied token and motion window, edit the requested trajectory, and
encode it for SONIC to track.

SONIC controls all body joints with continuous
history and unchanged actuator gains. Body-motion tools preserve hand opening.
Resetting or advancing physics under another controller discards the saved reference.

``set_gripper`` and ``release`` keep reference control while the fingers move.
Residual joint-reference velocity eases to zero over 0.2 seconds, then the body
reference holds. Check measured wrist and object motion: holding a joint reference
does not guarantee a fixed world wrist pose or a successful grasp.

Reference control requires matched ``model_kinematic.onnx`` and
``reference-manifest.json`` alongside the active SONIC encoder, decoder and
observation configuration. Resource hashes and joint order are checked before
motion. The simulator Python needs ONNX Runtime and PyYAML. Explicit
``--sim-controller-mode legacy`` selects the separate balance controller and
requires ``--sim-walk-assets``.

``execute_upper_body`` interpolates selected reference angles and holds the
requested angles for the final 20% of control steps. Each selected joint's change
is limited to 0.35 radians from its measured angle. Root tilt above 12 degrees,
height loss above 8 cm, planar drift above 15 cm, or speed above 0.6 m/s stops the
call. Disable persistent arm smoothing before using reference control.

Check measured tracking errors and ``balance.stop_reason``. ``target_reached``
requires every requested joint error within 0.03 radians and no stability stop.
Physics pauses after the call. Returning to VLA blends tokens over 20 control
steps while SONIC keeps its history.

``servo_wrist`` and ``servo_wrist_path`` limit motor target changes to 0.012 radians
per step and changes in that increment to 0.0012 radians per step. Their IK targets
keep the elbow at or above 0.12 radians and wrist joints within ±0.95 radians,
subject to URDF limits. Actual joints can overshoot these targets. Both tools pause
if constrained IK cannot meet its tolerances or body tilt exceeds 12 degrees.

These correction tools are experimental and do not provide collision avoidance. After each correction, check ``target_reached``, measured
joint positions and wrist poses, and fall metrics. IK convergence alone does not
confirm that the robot reached the target.

Interactive Artifacts
~~~~~~~~~~~~~~~~~~~~~

Each session saves ``observation_NNNNNN.json``, three RGB views, and mesh
depth, world coordinates, and camera calibration in NPZ files. The Gaussian Splatting (GS) ego image
has a different background representation: use only the accompanying mesh-head
image for pixel-to-world queries.

Each ``attempt_NNNN/`` contains action directories with executed joint targets,
physical states, and before/after snapshot IDs. Reference interventions report
``control_mode=sonic_reference_tracking``, ``post_decoder_overrides=false``, and
measured stability.

The first reference tool reports ``seed_vla_queries=1`` and
``reference_seed_source=vla``. Consecutive tools report ``seed_vla_queries=0`` and
``reference_seed_source=previous_tool``. ``references.npz`` saves the reference
windows and encoded tokens; ``reference_seed_directory`` points to the starting
policy input and token for a VLA seed and is null for a continued reference.

With ``--sim-record-analysis``, each GR00T request also saves a
``query_NNNN/`` directory inside its action directory. Open ``request.json``
for the control step, override settings, request status, and image paths.

The PNG files preserve the RGB input pixels; ``state.npz`` stores numeric inputs.
These records capture the inputs passed to the inference client, before server
preprocessing.
A ``returned`` status means the client call completed, not that the task succeeded.
Recording adds disk I/O; a recording failure stops that request.

``commands.jsonl`` records tool requests and response paths. Without ``--sim-record-analysis``, video follows the native recording interval. Interactive runs are labeled
``interactive_intervention``; these records require a separate training-data
conversion and retain ``training_ready=false``.

Migration Limits
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Capability not implemented
     - Missing interface or resource
   * - Lingbot/WAM execution
     - G1 uses GR00T/SONIC token actions. RoboTwin model weights and dual-arm action layouts are incompatible.
   * - Accurate world-frame wrist tracking
     - Legacy joint overrides do not compensate for moving-base dynamics. A bounded legacy-mode check measured 13.4 cm error after a wrist move and 6.8 cm drift after a wrist rotation. Reference-mode arrival is measured separately.
   * - Collision-aware or balance-constrained IK
     - Requires G1 collision geometry, contact constraints, and an integrated whole-body trajectory controller.
   * - Stable navigation and footstep primitives
     - ``move_root`` supports bounded planar adjustments. Navigation and footstep planning are unavailable.
   * - Exact intermediate-state restoration
     - Recorded physical state and SONIC history can be reconstructed for Task 1. Hidden contact state and future stochastic motion are not guaranteed to match.
   * - GS background depth and wrist cameras
     - Mesh depth does not describe the full GS scene. Wrist camera sensors and calibration are absent from this integration.
   * - Semantic segmentation tools
     - SAM3-style object grounding is not connected; geometry queries require selected image pixels.
   * - Causal validation and learning
     - Task 1 supports event analysis and posture-based reference retrieval. Causal validation, training export, and RL updates require separate components.
   * - Dashboard control
     - Interactive tools and exploration run through the CLI planner; Dashboard control is unavailable.

The GPU smoke covers Task 1, row 9, on RTX 5090 with the provisioned
``walk_pick_place_20k`` checkpoint. It checks bounded actions, reset in the
same process, artifacts, and cleanup. Tasks 2 and 3 have not received the
interactive GPU check. This is integration evidence, not a task success rate.

Collect Task 1 Trajectories
---------------------------

Use the deployment paths from the first-run example and select a Task 1 checkpoint.
Install the analysis extra in the RPent environment, then collect 1,000 policy
rollouts. This command runs without a planner or external language-model API calls:

.. code-block:: bash

   uv pip install -e ".[g1-analysis]"
   python -m robots.g1_sim.collect_task1 \
     --zerohlm-root "$ZEROHLM_ROOT" --sim-python "$SIM_PYTHON" \
     --policy-python "$POLICY_PYTHON" --checkpoint "$G1_CHECKPOINT" \
     --sim-task task1 --sim-interactive --sim-record-analysis \
     --sim-timeout-s 3600 --count 1000 --episodes-per-session 5 \
     --output-dir logs/task1-collection

The collector runs each of the 100 manifest initial conditions ten times. GR00T
uses native random sampling without per-episode seed control. The collector applies no action corrections. It saves every control step and
both camera videos, with video frame 0 corresponding to control step 1.

``collection-status.json`` reports progress and native success/failure counts.
``episodes.jsonl`` records completed samples and execution errors separately.
Each completed attempt contains ``analysis-meta.json``, ``trajectory.jsonl``, videos, and
``recording-complete.json``. Metadata includes the scenario, checkpoint digests,
control rate, and launch protocol. Trajectories contain joint positions, root and
object state, wrist poses, policy tokens, hand commands, and executed joint targets.
Contact measurements are unavailable; data retains ``training_ready=false``.

The collector stops on an execution error or when free space drops below 30 GiB.
Create ``logs/task1-collection/STOP`` to request a stop after the active bounded
command. To resume, remove that file and rerun the same command. Completed
trajectory hashes and the collection plan are checked before new work starts.
An interrupted attempt remains outside the completed count. Each simulator session
has the configured wall-clock timeout. For a new collection plan and output
directory, reduce ``--episodes-per-session`` if a session cannot finish within it.

Analyze Task 1 Trajectories
---------------------------

Build a reference index from the Task 1 LeRobot dataset. The paths below use the
same Zero-HLM deployment variable and the first collected attempt:

.. code-block:: bash

   python -m robots.g1_sim.analysis index \
     --sources "$ZEROHLM_ROOT/data/task1" \
     --output logs/task1-demo-index.json
   python -m robots.g1_sim.analysis diagnose \
     --source logs/task1-collection/session_00001/episode_0001/attempt_0001 \
     --index logs/task1-demo-index.json \
     --output logs/task1-diagnosis.json

The index also accepts collection directories and includes their native-success
attempts. Demo references keep the label ``demonstration_unverified`` because the
dataset has no per-episode native success result or object world poses.

The planner tools ``inspect_episode``, ``segment_task1``,
``find_reference_segments``, ``compare_segments``, and ``diagnose_episode`` save JSON
reports under the run's ``analysis/`` directory. They accept a Task 1 Parquet file or
an attempt recorded with ``--sim-record-analysis``. Inspection needs no running
simulator when used through the Python analysis command.

Use ``compare_grasp_dynamics`` to compare actual hand motion before choosing a
correction. Supply two recorded attempt directories as ``source`` and ``reference``,
and their hand-close frames from ``segment_task1`` as ``closure_frame`` and
``reference_closure_frame``. Both recordings must have the same control rate.

The defaults compare the right hand from 0.32 seconds before closure to 3 seconds
after it; ``side``, ``before_s`` and ``after_s`` select another hand or window.

The tool compares measured finger joints, wrist motion and object lift, then saves
the frame-by-frame comparison under ``analysis/``. It returns at most one
``key_review_window`` for image review. While both hands are commanded closed,
the first finger-joint difference of at least 15 degrees or object-lift difference
of at least 3 cm sustained for 0.12 seconds selects a window.

These thresholds are heuristics. Finger differences may follow a missed grasp,
so check the images before treating them as a cause. Missing finger measurements
remain unknown; a window extending beyond the recording is marked incomplete.

Segmentation detects hand transitions, sustained object lift, descent, falls, and
native success. Retrieval matches joint/hand posture before an event; it does not
match visual appearance or world layout. Comparison uses bounded dynamic time
warping and reports differences with frame pairs.

Diagnosis checks for sustained object lift between a close command and the next
open command or native termination. It flags closures without sustained lift and
records closure-to-lift delays. Closures shorter than the required sustained-lift
duration provide insufficient observations for this check.

Diagnosis also flags sustained descent after a confirmed lift when the object is
outside a target-centered review region. The region extends 0.15 m in each
direction along world X and 0.10 m along world Y. Possible explanations include
lost support, release outside the target, and intentional intermediate lowering.

Reports include possible explanations, evidence, proposed correction windows,
and heuristic thresholds. A paused attempt has an unknown outcome, and successful
trajectories can still contain flagged intermediate events. A native failure with
no candidate explanation has ``diagnosis_status=unresolved_failure``.

Causal intervention tests, automatic correction execution, visual retrieval,
contact-based grasp diagnosis, and training export remain separate work.

Select Critical Review Windows
------------------------------

Use the analysis extra installed above to rank short windows in a recorded
attempt. This command selects at most three two-second windows:

.. code-block:: bash

   python -m robots.g1_sim.critical_regions \
     --source logs/task1-collection/session_00001/episode_0001/attempt_0001 \
     --method events --top-k 3 --window-s 2 \
     --output logs/task1-critical-regions.json

The planner can call ``judge_critical_regions`` with the same source, method,
window count, and duration. Its report includes frame and time ranges, observations,
source hashes, and the fraction of the trajectory selected for review.

.. list-table:: Selection Methods
   :header-rows: 1
   :widths: 20 45 35

   * - Method
     - What It Selects
     - Interpretation
   * - ``events``
     - Closures without sustained lift, sustained descent or object loss outside the target review region, lift, opening, falls
     - Task-specific observations and correction hypotheses
   * - ``waypoints``
     - Points needed to reconstruct scaled joint, hand, and available geometry signals
     - Motion structure
   * - ``pelt``
     - Changes in the same signals, sampled at 10 Hz
     - Stage boundaries from the upstream ``ruptures`` library
   * - ``chunk_disagreement``
     - Differences between adjacent predictions at overlapping action times
     - Single-sample policy inconsistency; requires saved predictions
   * - ``ensemble``
     - Candidates ranked within each method, with a bonus for nearby agreement
     - Exploratory ranking; agreement does not establish a cause

``waypoints`` adapts the reconstruction idea from
`AWE <https://proceedings.mlr.press/v229/shi23b.html>`_ with time-linear interpolation
and scaled state coordinates. It verifies an error bound of 0.5 in those scaled
coordinates; it does not reproduce AWE's metric, controller, or training.
``pelt`` uses `ruptures PELT <https://centre-borelli.github.io/ruptures-docs/user-guide/detection/pelt/>`_
with an L2 cost and penalty 12.

``chunk_disagreement`` borrows temporal overlap from
`Sentinel/STAC <https://proceedings.mlr.press/v270/agia25a.html>`_. It compares one saved
prediction per query. Full STAC uses action distributions and calibration on
successful runs; the reported discrepancy has no calibrated failure probability.

Review the ego video and state evidence before accepting a correction hypothesis.
A selected frame can precede the observation that establishes a symptom;
``available_at_frame`` records that later time for delayed event evidence.
Causal validation requires a controlled intervention and a new rollout.
The ensemble can displace a relevant task event with a large motion change, so
compare methods separately before choosing a default for a dataset.

For a repeatable comparison, freeze completed entries from ``episodes.jsonl`` into
a JSON object with ``selection`` and ``episodes`` fields. Keep each entry's sample
ID, scenario row, repeat, attempt path, native outcome, and trajectory hash.
The comparison command verifies these hashes and recording completion markers:

.. code-block:: bash

   python -m robots.g1_sim.critical_evaluation \
     --cohort logs/task1-cohort.json \
     --output-dir logs/task1-comparison --top-k 3 --window-s 2

``comparison.json`` and per-method reports compare all five methods with uniform
windows and 100 seeded, stratified random selections. Actual coverage is reported
because methods can return fewer or clipped windows. Optional ``--annotations``
accepts an ``episodes`` mapping from sample-ID strings to lists of objects containing ``label``,
``start_frame``, and ``end_frame``. Event overlap measures review coverage;
unannotated intervals are not counted as negative examples. Keep repeats of the
same scenario in one split before training or calibrating a selector.

Review Actions and Later Symptoms
---------------------------------

Event reports include related windows for the candidate action and the later
observation that confirms a symptom. For object loss, they also link up to three
preceding hand or lift events within ten seconds. These links describe temporal
context; they do not establish which earlier action caused the outcome.
``coverage_including_context_fraction`` includes this additional review time.

With ``ffmpeg`` and ``ffprobe`` on PATH, export the report above to a fresh directory:

.. code-block:: bash

   python -m robots.g1_sim.critical_review \
     --report logs/task1-critical-regions.json \
     --output-dir logs/task1-critical-review

Open ``logs/task1-critical-review/index.html`` to play the first-person clips and
view contact sheets showing each clip's first, middle, and last frames alongside
the event evidence.
``review.json`` records source hashes and exact frame mappings. The exporter checks
video rate and frame count; a rollout's video frame zero corresponds to control
step one, while demonstration videos start at state frame zero. Completed recordings
are required, and existing output directories are preserved.

The planner can call ``export_critical_review`` with the ``report_path`` returned
by ``judge_critical_regions``. It saves the same bundle under the run's analysis
directory and returns the HTML, manifest, and image paths.

Restore a Pre-Failure State
---------------------------

Use ``restore_to_frame(source, frame)`` in an interactive session with
``--sim-record-analysis`` to pause at a recorded Task 1 control step. Set ``source``
to a completed attempt directory and ``frame`` to a step before native termination.
Each restore counts as one episode toward ``--sim-max-episodes``. The source
trajectory up to the requested frame must contain only native-policy actions. Its
checkpoint, configuration, and manifest must match the current session.

The tool restores the scene, robot and object dynamics, and SONIC history, then
returns fresh images and state comparisons. Check ``physical_state_matches`` and
``controller.controller_targets_match`` before applying a correction. An early
replay termination returns the reached frame without aligning to the requested one.
``restore-progress.json`` records errors before and after writing the recorded state, and
``restored-state.json`` records the state injection separately from the replay.

Trajectory analysis starts from ``restored-state.json`` after checking
``restore-progress.json``. It excludes the replay prefix and retains the original
control-step numbers; the source files remain unchanged. If restore records are missing or fail validation, analysis of the restored
attempt stops.

``exact_restore`` remains false: source recordings lack GR00T random-generator state,
and hidden contact-solver state cannot be recovered exactly. Background transforms
are checked against the manifest; rendered pixel identity is not checked. A passed
comparison validates the measured state at the pause, not identical future motion.
Resume with ``groot_act`` or an intervention tool, and measure the resulting trajectory.

Pink Wrist Motion
-----------------

Use ``move_eef_to(arm, xyz, quat_wxyz=None, steps=120)`` in interactive mode.
The target is the ``wrist_yaw_link`` origin in world meters, with wxyz orientation.
Omitting orientation holds the starting orientation. Both hand openings remain
unchanged during the command. Commands accept 20–160 control steps, up to 0.15 m
translation and 45 degrees rotation.

Install the optional dependencies in the Isaac Python environment, using the
existing deployment's package constraints:

.. code-block:: bash

   uv pip install --python "$SIM_PYTHON" -e '.[g1-pink]'

The tested dependency versions are Pink 3.1.0, Pinocchio 2.7.0, qpsolvers 4.13.0
and quadprog 0.1.14. In reference mode, Pink computes a joint trajectory that SONIC tracks. Reference velocity is limited
to 0.6 rad/s. Bounded joint-error feedback adjusts the reference before encoding. Read ``target_reached``,
``achieved_position_error_m`` and ``achieved_rotation_error_rad``: arrival requires
5 mm and 0.03 rad. ``ik.qp_solved`` only reports reference-space IK convergence.

A fixed reference can miss a world target as the body moves. Check the measured
wrist pose and replan if needed. The tool has no collision or contact constraints
and does not hold the wrist after returning to VLA. ``solve_ik`` remains a
read-only calculation; ``servo_wrist`` retains its separate feedback backend.

To compensate for tracking error within the requested step budget, set
``compensate_tracking=True`` on ``move_eef_to``. Supply the wrist pose you want to reach. The tool can adjust the position command by at most 8 mm and its orientation
by at most 3 degrees, then executes one segment with the requested steps. With
compensation disabled, it sends the requested pose unchanged. Check clearance for
both adjustments before enabling compensation.

With ``--sim-eef-experience-mode online`` (the default), each completed EEF segment
records its starting state, actual reference, command and measured final pose.
The next call and later sessions retrieve matching records from
``--sim-eef-experience-path``. The default store is
``_internal/eef-responses.sqlite3`` under the selected G1 memory directory.
The tool fits a response model from these records.

The tool matches the controller version, step budget, reference, posture,
velocity, hand opening and object geometry. It selects a local response model
using older samples and reserves recent samples to measure prediction error.

Compensation requires sufficient position and orientation coverage and evidence
that both errors will decrease after allowing for the measured uncertainty.
Otherwise, the requested pose passes through unchanged.

Old records without the actual reference remain available for analysis but cannot enable compensation.
Interrupted or unstable segments are retained and excluded from fitting.
These checks use empirical error estimates; they do not guarantee improvement on
every call or establish contact safety.

Inspect ``eef_response`` for the desired, commanded, predicted and measured poses,
training and calibration evidence, and the reason for applying or declining a
correction. ``eef_response.goal_reached`` reports whether the wrist reached the desired pose;
``target_reached`` reports whether it reached the commanded pose. Both use
tolerances of 5 mm and 0.03 rad.

Use ``--sim-eef-experience-mode frozen`` for a read-only snapshot taken at worker
startup, or ``off`` to disable storage and prediction.

To compare compensated and uncompensated calls, freeze the database before either
run and exclude test outcomes
from model selection and compensation. Restore the same state and pass the same
recorded ``seed.npz`` as ``reference_seed_path`` to both calls; this replays the
reference token without querying VLA. Hidden contact state is not restored, so
also measure repeatability.

``reach_eef`` retains its explicit
multi-segment feedback budget; its internal moves record responses without applying
this compensation a second time.

The following measurements used ``--sim-controller-mode legacy``.

A bounded Task 1 check restored recorded frame 480 and requested a 1 cm upward
right-wrist move. Two consecutive 160-step calls to the same world pose produced
position errors of 6.54 mm and 1.36 mm, with final orientation error 0.0079 rad
and no fall. The first call did not meet the 5 mm threshold. A separate single-call
run ended at 8.18 mm. These are individual interventions, not a task-success or
stability benchmark. Inspect the returned state before a further call, and keep
the same explicit orientation when refining the same pose.

Review Intervention Effects
---------------------------

For Task 1 experiments saved with ``plan.json``, ``started.json``, and per-attempt trial JSON files, ask the planner to call ``review_intervention_attempt`` after each attempt ends. Supply ``experiment_dir``, the original ``failure_id``, and the one-based ``attempt`` number. The tool saves a report with measured changes, policy outcomes, before/after image paths, and cumulative success rates for the same failure, phase, and tool.

Before choosing a correction, use ``find_intervention_experience`` with the same experiment directory. Filter by ``failure_id``, ``phase``, or ``tool_name``. It returns successful and failed examples alongside statistics for all matching attempts; ``top_k`` limits examples per category, not the rate denominator. Execution errors count as attempts, while unfinished attempts are excluded from rates.

Both tools also read composite repair campaigns with ``cohort.json`` and per-attempt records: ``reserved.json``, ``evidence.json``, ``review-summary.json``, and ``completed.json``. Results report native task success, local grasp verification, policy handoff, and execution errors separately for the recorded attempts, with action costs and review links. Reserved attempts without a completion marker remain pending.

For campaigns, ``phase`` matches the planned objective, such as ``first_grasp``. The ``tool_name`` filter matches any intervention tool executed in the sequence. Both tools check the plan hash recorded in ``reserved.json`` and verify that the plan's source matches ``cohort.json`` without rereading raw trajectories.

Compare the saved images to assess whether visibility improved. Rates describe observed outcomes; testing causal improvement requires a matched continuation without intervention. Review tools read saved records. The fixed candidate plan stays unchanged.

Reuse Reviewed Experience
~~~~~~~~~~~~~~~~~~~~~~~~~

Add ``--memory-profile local --memory-dir /path/to/task1-memory`` to your G1 command, replacing the path with your reviewed memory directory. The planner reads ``MEMORY.md`` and relevant notes before choosing a correction. Use the same directory across runs to retain access to earlier experience; In evaluation mode, omitting ``--memory-dir`` uses the current run's ``memory`` directory. Exploration uses persistent G1 memory by default.

Published memory is read-only during execution. Save trial notes in the run output, review their supporting evidence, then use the shared :doc:`../guides/memory` maintenance workflow to publish them. Keep the observed success count, attempt count, scene conditions, and source records with each lesson.

For recorded intervention experiments, ``review_intervention_attempt`` also links
verified input records before the intervention and after policy handoff.
Missing records remain unknown. Compare these images before attributing recovery
to better visibility; server-side model tensors are not captured.

Repair outcome workflow
~~~~~~~~~~~~~~~~~~~~~~~

The default objective is native task success after an intervention and return to the original policy. Untreated-policy and hold-only comparisons are optional and require an explicit request. Active holding can still be used as a repair when it addresses the failure. Older experiment memories recommending mandatory controls do not change this workflow.

Use ``repair_rates`` from the experience query, or ``repair_rates_after`` from the attempt review, for repair outcomes. The denominator includes ended repair attempts and execution errors, excludes unfinished attempts and untreated controls, and keeps conditions separate in the context summaries. Existing historical statistics remain available. Placement geometry is diagnostic and does not veto native task success.

Before handing control back, inspect achieved motion, grasp retention, obstacle clearance, and robot stability. For a basket-rim collision, inspect the earlier contact and consider lifting before moving across the rim. A fixed duration does not establish readiness. These are planner instructions; the review tools do not implement an automatic handoff gate.

Classify Failure Causes
-----------------------

Use ``attribute_task1_failure`` for offline cause classification before selecting a repair. Supply the recorded attempt as ``source``, an inclusive ``start_frame`` and ``end_frame``, and ``side`` (``right`` by default). Omit the frame arguments to inspect the available episode. This tool reads saved data and does not advance simulation.

The report separates symptoms from eight built-in causes and any categories saved in repair memory. The built-in causes are: grasp alignment, target reachability, target visibility, transport slip, transport collision, premature release, closure timing, and placement alignment. Each cause includes evidence, counterevidence, missing observations, and a next check. Multiple cause hypotheses can coexist. Status is ``supported``, ``candidate``, ``insufficient_evidence``, ``conflicting``, or ``not_supported``. A ``supported`` status means evidence supports the hypothesis; it does not establish that the hypothesis caused the final failure. Later lifts are reported so an intermediate error is not silently treated as terminal.

Current automatic checks use world states and hand commands. They cannot establish contact, camera visibility, or reachability. Opening outside the target followed by descent supports a premature-release hypothesis; closed-command separation remains a slip candidate. Success and incomplete episodes retain their native outcome and are excluded from failure counts.

Omit ``review_path`` to classify recorded states alone. To add visual or measured evidence, set ``review_path`` to the path of a JSON file with ``schema`` set to ``task1_attribution_review_v1``, the trajectory's ``trajectory_sha256``, a named ``reviewer``, and a ``findings`` list. The tool returns a ``task1_failure_attribution_v2`` report; use the review format to submit evidence on later calls.

Each finding supplies a cause code in ``cause``, ``assessment`` (``candidate``, ``supports``, or ``contradicts``), inclusive ``frames``, a ``note``, an existing ``evidence_path`` relative to the review file, and ``evidence_kind`` (``video``, ``policy_input``, ``contact_log``, or ``reachability``). Visibility requires actual ``policy_input`` evidence; reachability requires ``reachability`` evidence. A supporting collision finding also supplies ``event_frame`` and ``loss_frame`` showing that the collision precedes the loss of support.

The output records evidence-file hashes and reviewer identity and flags conflicting reviews.

Compose and Review Repairs
--------------------------

Start with ``find_task1_repair_skills(query)`` to inspect built-in and learned
categories. It returns the full catalog with text matches first; compare each
skill's applicability before selecting it. Load a match with
``get_task1_repair_skill(cause)``, then choose its repair plan. The plan includes
the skill and its latest refinements. The grasp-alignment skill has only been tested on sample 273; the other
built-in skills have not been validated.

Failure categories describe causes; behavior skills describe reusable procedures
that several categories can share. Call ``get_task1_behavior_skills()`` to inspect
the applicability, exclusions, parameters, checks and failure handling for the
first grasp, revealing the target, carrying with clearance, and placing and
releasing; pass ``cause`` to filter the skills used by a repair method.
These skills are marked ``planner_procedure`` and ``proposed``: the planner
executes and checks each step, with no standalone executable program.

Before using an unfamiliar tool, call ``get_tool_contract(name)`` to inspect its
registered argument schema, description and revision; omit ``name`` to list the
tools available in the current mode. Check the description for units and limits,
and confirm which controller mode and assets the run uses. A completed call or
IK convergence does not prove that the robot reached the requested pose.

Use ``plan_task1_repair`` with an ``attribution_path``, a cause code in ``cause``, and an optional saved ``snapshot_path`` to select a versioned repair method. Each stage lists tool options, completion checks, and what to do if the intended effect is absent. Choose numeric targets from the latest state. Methods permit early handoff once the original policy can continue; they do not dispatch actions or enforce runtime gates. Short walking adjustments require configured assets; see `Walk to a Nearby Root Position`_.

If no category explains the evidence, native Explore can call
``create_task1_repair_skill`` after a fresh catalog lookup. Supply a cause name,
applicability, distinguishing evidence, required checks, composite actions and
completion conditions. Choose stages from the existing plan vocabulary. Creation
saves a standalone ``SKILL.md`` and a memory proposal with validation ``proposed``;
it preserves existing definitions. Reclassify the trajectory with cited evidence
for the new cause before selecting its plan. Registration alone does not support
the new cause or validate the method.

Each Explore attempt records its cause
and skill revision. In ``review_attempt``, use ``skill_refinement`` to explain when
to reuse the method, which actions to change, and what still needs testing. The
review saves this guidance alongside actual effects, native outcome and cost.
After ``reset()``, reload the matching skill and plan to use those refinements.

At run end, native memory merge publishes definitions and refinements for future
runs. With ``--no-auto-merge-memory``, they remain drafts in the current run.
Proposed changes still need testing. Repeated attempts from one recovery point
do not establish whether a method works in other scenes. Skill creation and updates preserve the run's attempt
budget, grasp gate and native success criterion.

New attempts record the revisions of the method, robot code, behavior skills and
tool interfaces, with observations stored separately from proposed changes.
Reloading experience can update the planner's context without changing the
method revision.

The evidence summary checks archived review hashes and counts local outcomes,
policy handoffs, native successes, failures and unknown outcomes separately.
It counts distinct recovery points by source trajectory hash and recovery frame.
Missing or modified records, older records without revision bindings, and
records from other revisions are flagged separately. These counts do not
raise a skill's validation level.

Before claiming broader applicability, record the exact method revision, tested
conditions and all outcomes. Test independently selected recovery points and
rerun previously successful cases after changes. Reassess applicability when
counterexamples appear. The native RPent Codex planner handles controller
exploration and its summaries.

Call ``measure_task1_repair_state`` with ``snapshot_path`` pointing to a saved observation JSON file before and after each action. It reports object, wrist and root poses, velocities, relative distances, hand commands, and native outcome. Positions use world coordinates, in meters. Object poses are simulator ground truth; they do not establish what the policy sees. Distances alone cannot establish grasp contact, collision clearance, or readiness to release.

To measure continuous motion, call ``measure_task1_motion_window`` with ``trace_path`` pointing to a recorded JSONL file and inclusive ``start_frame`` and ``end_frame``. It requires every frame in the range and reports root, wrist and object motion with the source hash. Set ``joint_names`` to include measured joint angles.

Displacements are measured relative to the first selected frame. The report supplies measurements without a pass/fail decision. Use ``verify_grasp`` to verify the grasp; it measures displacement relative to the pre-closure frame.

Use ``review_task1_repair_sequence`` with ``record_path`` to compare a recorded composite intervention. The JSON record uses schema ``task1_repair_sequence_v1``, a nonempty ``attempt_id``, ``plan_path``, the saved plan file's ``plan_sha256``, ``status`` (``running``, ``complete``, or ``error``), and ``steps``. 

Each step records ``stage_id``, ``tool``, ``arguments``, ``before_path``, ``after_path``, and ``result_path``. Paths are relative to the record; the result file contains the raw tool result data. Observations must belong to the same session, scene row, and episode, in chronological order. The report compares actual motion, flags tracking failures, and retains artifact hashes.

Count a whole composite intervention and policy continuation as one attempt. Record method versions and parameters separately when comparing outcomes. The review reports native success independently of tracking or execution errors; it does not certify complete policy continuation, automatically retry, or calculate aggregate success rates. Existing single-action experience reports retain their original format.

Explore a Failure Repair
------------------------

Use ``--explore`` to retry repairs from the same pre-failure state and review each
attempt. It requires Task 1, interactive analysis recording, and a finalized
attempt directory meeting the requirements in `Restore a Pre-Failure State`_.
Using the deployment paths from
**Run a Task**, this command permits at most two repair attempts:

.. code-block:: bash

   read -r -p "Finalized failure recording directory: " FAILURE_RECORDING
   read -r -p "Pre-failure control frame: " RECOVER_FRAME
   rpent --robot g1_sim --planner codex --codex-sandbox read-only --explore \
     --zerohlm-root "$ZEROHLM_ROOT" --sim-python "$SIM_PYTHON" \
     --policy-python "$POLICY_PYTHON" --checkpoint "$G1_CHECKPOINT" \
     --sim-task task1 --sim-interactive --sim-record-analysis \
     --sim-recover-source "$FAILURE_RECORDING" --sim-recover-frame "$RECOVER_FRAME" \
     --sim-repair-objective first_grasp \
     --explore-attempts-per-session 2 --explore-sessions 1 --sim-max-episodes 3 \
     --sim-timeout-s 3600 --planner-timeout-s 3900 \
     --sim-instruction "Repair the grasp with one closure; verify retention before VLA handoff."

The first attempt restores the source frame automatically. A single attempt can
combine many motions, observations and calculations. After inspecting the result,
the planner calls ``review_attempt`` with evidence, the observed effect, a failure
explanation and one next change. Only then can ``reset()`` begin another attempt
at the same source frame. By default, native success ends exploration; it remains separate
from the local grasp verdict.

Add ``--sim-post-success-steps 200`` to run and record up to 200 additional VLA control steps after
native success. The planner must call ``continue_after_success`` before review.
The result keeps the first success frame and reports actual follow-up steps;
falls, execution errors and the episode horizon can stop it early.

Use ``--sim-optimize-success`` to compare shorter repairs within the same attempt
budget even after a successful attempt. Both options are disabled by default.

``--sim-max-episodes`` must cover all attempts plus one startup episode per
planner session. Startup episodes only initialize the simulator and do not count
as repair attempts. The simulation timeout is a wall-clock limit for each simulator
process, including startup and planner thinking. Errors remain charged to the
current attempt; they do not add replacement attempts.

For a tool error, read ``next_action``. ``adjust_current_attempt`` means the failed
call executed no motion. The planner can revise its arguments within the same attempt. ``review_then_reset`` allows
observations and calculations, but requires ``review_attempt`` before ``reset()``
starts the next numbered attempt. Failed restoration, uncertain execution,
recording failures, or unavailable simulation halt execution. Interrupted runs
cannot restart automatically. If IK returns normally without converging, the
planner can revise the target within the same attempt.

For ``--sim-repair-objective first_grasp`` (the default), ``verify_grasp`` must
pass before ``groot_act`` can run. ``verify_grasp`` combines single-action and multi-part ``move_root``
traces in execution order and rejects missing, repeated, or discontinuous steps.
This tool checks right-hand step traces for one closure,
40 final frames with at least 3 cm object lift, and retained relative position.

Body stability uses the latest 40 control frames (0.8 seconds): root tilt at most
10 degrees, root displacement from the pre-closure position at most 3 cm, and
root speed at most 0.08 m/s. Earlier transient instability remains in the record;
handoff is allowed once the latest window is stable. A fall since closure always
blocks handoff.

If only body stability fails, stabilize and check again within the same attempt.

The planner supplies a visual assessment with current-frame image evidence.
Report this measured proxy and visual verdict separately from native
success. Use ``--sim-repair-objective task`` for other repair categories; their
local completion checks remain planner decisions.

Results live in ``exploration.json``, ``attempts/attempt_NNN_failed.json`` or
``attempt_NNN_success.json``, matching Markdown reports, and per-attempt command records.
Failed calls retain the error, completed steps, current state, and next action;
Markdown reports include a tool-error section. Action directories also save
``error.json`` when a command fails after creating its directory. Execution errors
remain marked in reviewed attempts even when the next attempt proceeds.

Working notes go to
``_internal/inbox/<run-tag>/wip/notes.md`` in the memory directory. The planner
writes reusable lessons as memory proposals; native memory merge publishes valid
proposals after the run. Use ``--no-auto-merge-memory`` to retain drafts only.
Exploration defaults to the persistent G1 memory directory; ``--memory-dir``
selects a different corpus.

A successful reviewed attempt also exports its audit
and executed command recipe. Recompute targets before using a recipe in another
scene. See :doc:`../guides/memory` for memory formats.

Compose Motions from Simulator State
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Call ``get_scene_state(name_filter="table")`` for live object, basket, wrist and
root poses and matching geometry. Use ``prim_path`` for an exact USD root and its
boundable descendants; name filters can match several objects. Inspect
``query.ambiguous_name``, ``matched_count`` and ``truncated`` before using bounds.

Dynamic geometry identifies the actual descendant rigid body and maps local
bounds through its live pose at ``control_frame``. Rotation, scale and mesh
transforms are included. Unmapped bodies remain unknown. Bounds enclose authored
geometry; contact, collision margins and whole-sweep clearance remain unknown.
Use bounds and current images to assess a bounded segment against real obstacles,
including the other hand, and inspect actual motion after each segment.

For hand geometry, call ``get_scene_state(name_filter="right", max_results=100)``.
``robot_links`` reports matching physics origins at ``state.steps`` in world meters
and wxyz orientations. The query leaves simulation paused. Calibrated offsets
are still needed to locate fingertip surfaces and grasp centers.

For an already retained object, ``plan_held_object_motion`` takes ``arm``, a world
``object_goal`` in meters and the desired wrist ``quat_wxyz``. It measures the
object offset in wrist coordinates and calculates the wrist goal after rotation.
Recompute after each segment and assess actual object progress and rotation.
Pass the desired goal to ``reach_eef`` without adding an outer residual bias.
Every reference call has a 20-step entry blend; repeated short calls do not
establish steady-state behavior, and longer calls are not always better.

Keep desired, commanded and achieved wrist poses separate from phase acceptance.
``verify_grasp(mode="first_closure")`` checks acquisition;
``mode="retained_grasp"`` checks a closed restore anchor with no regrasp,
40 continuous frames, at most 15 mm relative drift, at most 10 degrees relative
rotation and the existing body stability limits. Supply current image evidence
and ``clearance_observation``. A failed ``target_reached`` alone does not veto a
verified functional handoff; low wrist error does not prove grasp. VLA continuation
must not conceal a failed intervention with another grasp.

For completed RSI history, ``find_intervention_experience`` recognizes
``rounds/rNN/slots`` and requires ``before_round``. It excludes that round,
later rounds and uncommitted slots. Pin ``source_sha256`` and ``anchor_frame``
for exact-source evidence; ``historical=True`` labels prior-study evidence without
changing the cutoff. Historical phase evidence does not certify new coordinates.

``plan_grasp_approach`` computes a candidate sequence: vertical adjustment,
horizontal approach, wrist orientation, then descent. It accepts a grasp point
in object coordinates, the calibrated grasp-point offset in wrist coordinates,
and a desired world wrist orientation. These offsets must come from geometry or
a verified reference. It uses the current object pose to calculate the wrist
target, splits motions into bounded steps, and reports per-waypoint IK results.
An explicit ``transit_z`` can first lower a raised hand before horizontal motion;
check the tabletop and whole-hand clearance when choosing it.

Install the dependencies in `Pink Wrist Motion`_ before executing these candidates.
The plan does not execute. The planner chooses a waypoint, calls ``move_eef_to``,
checks achieved pose and stability, and adjusts or recomputes before continuing.
IK convergence does not prove a collision-free path or a successful grasp.
Short walking adjustments are described in `Walk to a Nearby Root Position`_. Waist actions preserve both hand openings; inspect grasp retention and body stability after moving the waist.

Walk to a Nearby Root Position
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reference-mode walking requires a matching ``planner_sonic.onnx`` alongside the
SONIC assets. The planner generates a leg-and-root motion reference from measured
root error. SONIC tracks that reference at 50 Hz, with unchanged gains and history.


Call ``move_root`` with ``offset_xy=[0.1, 0.0]``, ``frame="body"`` and ``upper_body="hold"`` to request a 10 cm forward adjustment. Offsets in the body frame use the heading at command entry; ``frame="world"`` uses world XY. ``yaw_deg`` adds relative yaw. Vertical root offsets are not supported.

``hold`` retains the initial measured arm angles in the reference; the waist follows the gait.
``natural`` uses the planner's upper-body motion. Both preserve hand openings;
actual joint angles and world hand positions can still move.

Check peak root tilt, planar speed and minimum root height. ``max_speed`` limits
the requested speed; measured speed can exceed it. Explicit legacy mode requires
``--sim-walk-assets`` containing ``g1_gear_wbc.yaml`` and
``policy/GR00T-WholeBodyControl-{Walk,Balance}.onnx``.

Each call permits at most 0.5 m, 30 degrees and 100–600 control steps, with ``max_speed`` between 0.1 and 0.2 m/s in reference mode (0.05–0.2 m/s in legacy mode). Reference walking uses short strides at a valid planner speed, then switches to standing inside the arrival region. Arrival requires XY error at most 2 cm, yaw error at most 3 degrees, planar speed at most 0.04 m/s, yaw speed at most 0.08 rad/s, and 20 consecutive settled frames. The call reserves its final 60 steps for braking. Read ``target_reached``, ``stop_reason``, measured displacement and recording paths before planning another action. Arrival is separate from native task success.

This backend has no obstacle planner or contact guarantee. Use a clear walking corridor. Tilt, root-height loss or excessive speed stops simulation stepping and reports the guard. Validate the intended posture mode and displacement in Isaac before relying on grasp preservation or stable walking.

Save Paired Success Data
------------------------

Paired SFT export is disabled by default. To enable collection,
add ``--sim-paired-sft-dir /absolute/path/to/paired-successes`` to a Task 1
Explore command with analysis recording and reference control. The template is
``data/task1`` under the Zero-HLM root; use ``--sim-sft-template`` to select
another copy of the original dataset. The simulator Python needs PyArrow,
and ``ffmpeg`` with the H.264 encoder and ``ffprobe`` must be available.

Each attempt with native task success exports a separate LeRobot v2.1 dataset with 50 Hz
Parquet rows, a synchronized 640×480 H.264 ego video, 34 state values and 66
action values. Recording starts after restoration passes validation. Each observation is paired
with the action that follows it. Replay frames used for restoration are excluded;
configured post-success steps are included. Failed attempts discard temporary
training data. Episodes shorter than the original 40-step action window are
saved with ``training_ready=false``.

``pair.json`` links the successful episode to the original failed rollout path,
trajectory and video hashes, and recovery frame. It also records control segments,
the source control-step range, template hashes and export validation. The original
failure remains in place. Omitting the collection flag on later runs disables
training capture again; planners cannot enable it through an action tool.

Reach a Target with Feedback
----------------------------

Use ``reach_eef`` for a desired actual wrist pose in free space. It chooses a
small posture-dependent command offset, executes a reference segment, measures
the remaining error and adjusts the next command within the total step budget.
The requested target stays fixed. The report distinguishes that target from each
sent command, and records the final error and stopping reason.

Use ``reach_root`` for the same measured-feedback process on a planar root goal.
Body-frame offsets are converted using the starting heading, so later corrections
keep the original world target. Both tools use reference control and bounded
compensation. They stop when the target is reached, the robot becomes unstable, progress stalls,
the episode ends, or the step budget is exhausted. Allow enough clearance for
every compensated movement. Near objects or contact,
use one ``move_eef_to`` segment and reobserve geometry before continuing.
