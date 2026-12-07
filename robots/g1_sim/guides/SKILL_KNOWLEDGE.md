# Skill, knowledge and tool contracts

Use four distinct layers when planning or updating experience:

- **Tool**: a registered callable with typed arguments, documented units, runtime
  limits and measured results. Inspect `get_tool_contract(name)` and runtime
  `get_robot_info`. A successful call or IK solve does not prove actual arrival.
- **Diagnostic repair method**: an explanation of a failure and a conditional
  repair plan. `find_task1_repair_skills` searches this layer. Existing cause-based
  `SKILL.md` files keep their names for compatibility.
- **Behavior skill**: a reusable action procedure with applicability, exclusions,
  parameters, preconditions, checks and failure exits. Inspect
  `get_task1_behavior_skills`; one behavior can serve several causes. The current
  contracts are `planner_procedure`, with no standalone program entrypoint.
- **Knowledge**: observed effects, uncertain explanations, counterexamples and
  proposed changes, each tied to evidence and tested conditions. Knowledge can
  inform a method without changing its implementation or validation status.

The native RPent Codex planner owns controller exploration and authors its
findings. External orchestration may launch, monitor and audit authorized runs;
it must not substitute a fixed experimental action sequence for that planner.
Respect the user's existing attempt budget and paused campaigns. Training-data
collection stays disabled until the user explicitly requests it.

## Before and during execution

1. Read the matching knowledge and diagnostic method; check contradictions and
   whether the behavior's entry conditions hold at this restore anchor.
2. Select the repair plan. It binds the method, delivered knowledge, robot code,
   behavior contracts and tool-registration revisions to this attempt. Historical
   base labels such as `single_anchor_evidence` apply only to their cited cases.
3. Derive targets from the current geometry. Record the desired actual wrist/root
   goal separately from the commanded offset and measured result. Wrist position
   means `wrist_yaw_link`, not the grasp center. Specify frames, units and runtime
   controller mode. Reobserve after root, waist, grasp or contact changes.
4. Execute one conditional segment and inspect tracking, object retention,
   clearance and stability. A previous offset is a pose-conditioned hypothesis.
   Use bounded feedback in clear space; near contact, reobserve each segment.
   A missed first closure ends that grasp attempt. Tool limits remain authoritative.
5. Record local correction, policy handoff and environment-native success
   separately. A handoff is an event, not an outcome. Preserve failed and unknown
   outcomes and partial execution errors alongside successes.

## Update and validation

`review_attempt` records an **observation** and a **proposed change** separately.
Supply `skill_refinement` with applicability, the intended change, counterexamples
and the next discriminating test. The immutable archive and selected revisions
are hashed in the memory proposal. Reload after reset to read new observations;
the delivered knowledge revision can change while the method revision stays fixed.

Publication through the native inbox/merge workflow means the note is available
to future runs. It does not validate a proposed change. The evidence summary checks
archive integrity and counts recorded outcomes for the selected method/code;
it never promotes validation. Repetition at one source hash/frame remains one
anchor. Missing, modified, legacy-unbound and other-version records remain labeled.
These checks do not certify simulator assets, infer causality or prove generalization.

For a stronger claim, keep a separate validation report with the exact method,
code and tool hashes; runtime mode and asset versions; source hashes and restore
frames; all successes, failures, errors and unknowns; local/native criteria; and
the claimed applicability. First check the target anchor, then independently
selected anchors within that scope, and regress previous successful anchors after
a method change. Agree the test scope within the user's authorization and budget.
Never relabel repeated attempts as cross-scene evidence. Do not add mandatory
untreated-policy, hold-only or knowledge-ablation runs without a user request.

A counterexample requires narrowing applicability, revising the method or marking
the claim for review. Keep the old evidence and the rejected hypothesis. Generic
memory merge preserves conflicting prose separately, flags review and does not
increase confidence from cell counts. A changed method needs its own evidence.

If a behavior later gains an executable program, register a concrete entrypoint,
parameter and return schemas, dependency/code hashes, pre/postconditions and
failure exits; test the runtime path before claiming it executes. Bind validation
to that program revision. Never describe a prose proposal as a tested program.

## Measured recovery phases

Record desired geometry G, commanded pose C, and achieved pose A separately from
functional phase acceptance. `target_reached=false` alone does not veto a measured
retention, clearance and stability handoff. Low wrist error never proves grasp.
Use `verify_grasp` in `first_closure` mode for acquisition, or `retained_grasp` for
an already closed restore anchor. Keep continuous retention and body checks; VLA
must not regrasp to conceal a failed intervention. Clearance requires current
obstacle evidence and a grounded visual assessment in addition to numeric checks.

`get_scene_state` maps local bounds to exact live rigid-body paths at the paused
control frame. Use `prim_path` for exact roots; a name filter can be ambiguous.
Inspect every moving hand/object link and nearby real obstacles, including the
other arm. Bounds support measured, staged candidate motions; they do not certify
contact or a whole dynamic sweep. Missing mappings or missing relevant obstacles
stay unknown. Choose a segment only when the observed bounds, images, prior entry
excursions and stop conditions justify it; unresolved risk stops that segment.
Do not require a collision certificate the tool cannot provide or treat unknown
geometry as clear. Compare geometry with live wrist/body poses during the counted
attempt; do not launch a separate reset to test geometry.

For retained grasps, measure r = inverse(R_wrist) * (p_object - p_wrist), then use
p_wrist_goal = p_object_goal - R_goal * r. `plan_held_object_motion` computes this
candidate and the predicted object rotation. Recompute after every segment using
actual object progress, rotation and wrist-local retention; reidentify after
closure, contact changes or release. Never transfer world offsets from another case.

Each reference call starts a 20-step entry blend. Reusing the previous reference
does not preserve the controller index or integrator. A repeated 20-step call is
another entry transient, not steady-state tracking. Choose duration from measured
entry motion, available clearance and endpoint trends; longer is not universally
better. `reach_eef` already applies prior and feedback bias: pass G unchanged and
never add an outer residual correction. Keep entry excursions in the motion review.

History 034 and 049 provide reference-only phase evidence: retention and stability
supported VLA handoff despite `target_reached=false`. Their coordinates, durations
and occluded contacts do not establish a universal safe motion. Record no-action
infrastructure stops separately from executed native failures, and retain both
in the reserved-attempt budget. A current pre-action request receipt and the final
whole-run model audit have different lifecycles; an old fault remains historical.
