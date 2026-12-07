Review Saved G1 Rollouts
========================================

Inspect saved G1 / GR00T / SONIC episodes, compare action layers, and ask a planner to review failure evidence.

Prepare the Data
----------------

Use the base RPent installation from :doc:`../get_started/quickstart` and a round directory containing exported ``episode_NNNN`` bundles with schema ``g1_real_rl_episode_bundle_v1``. Review runs on CPU and reads the bundles without changing them. Keep outputs outside the data directory.

From the RPent repository, enter the absolute path to that round directory:

.. code-block:: bash

   source .venv/bin/activate
   read -r -p "Rollout round directory: " G1_DATA_ROOT
   export G1_DATA_ROOT
   python -m robots.g1_review --data-root "$G1_DATA_ROOT"

The command returns JSON with episode names, recorded outcomes, quality flags, and a pagination offset. It requires no model login.

Inspect an Episode
------------------

Replace ``episode_0011`` in these examples with a name from the output:

.. code-block:: bash

   python -m robots.g1_review --data-root "$G1_DATA_ROOT" describe_episode --arguments '{"episode":"episode_0011"}'
   python -m robots.g1_review --data-root "$G1_DATA_ROOT" read_events --arguments '{"episode":"episode_0011"}'
   python -m robots.g1_review --data-root "$G1_DATA_ROOT" verify_episode --arguments '{"episode":"episode_0011"}'

``read_events`` returns sent commands and nearby feedback; ``verify_episode`` checks every manifest-listed file against its size and SHA-256.

To view a camera frame, replace ``6:179`` with a request key returned by ``describe_episode``:

.. code-block:: bash

   python -m robots.g1_review --data-root "$G1_DATA_ROOT" inspect_request --arguments '{"episode":"episode_0011","request_key":"6:179"}'

The JSON includes observation timestamps, state, raw decoded actions, and postprocessed actions. It also gives the PNG path under ``logs/g1-review/``; use ``--output-dir`` to choose another location.

Ask Codex to Review
-------------------

Authenticate Codex on the machine running RPent, following :ref:`planner-codex-isolation`. ChatGPT account login can replace API-key authentication. Then check the connection and start a review:

.. code-block:: bash

   rpent-check-llm --planner codex --json
   rpent --robot g1_review --planner codex --codex-sandbox read-only \
     --data-root "$G1_DATA_ROOT" \
     --review-instruction "Compare a failed episode with a similar successful episode. Cite earlier evidence for possible causes."

This starts an independent Codex session. It does not attach to an existing Desktop conversation. RPent supplies the review tools and saves the run under ``logs/``, or the path set by ``--output-dir``. See :doc:`configure_planner` for model selection.

Interpret the Evidence
----------------------

- A recorded outcome is an operator label. Finishing a review does not change it.
- Generated action chunks can be discarded. Use sent events to establish which commands were sent.
- Feedback beside a sent command does not prove the low-level controller consumed that command.
- SONIC tokens are latent commands; they cannot be interpreted directly as joint corrections.
- Bundle integrity and ``complete`` do not establish ``training_ready``. Read the stored blockers.
- Confirming a cause requires additional tests. The review proposes hypotheses and checks; it does not correct live actions or train policies.

Use the returned pagination offset to inspect more records. Dashboard and exploration mode are unsupported for this offline adapter.
