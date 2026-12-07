Collect G1 Controller Experience on a Dedicated Machine
=======================================================

Run bounded EEF and waist experiments on a separate GPU machine and retain the command-to-arrival samples in a local SQLite ledger.

Prepare the Machine
-------------------

Use Linux x86-64 with Python 3.11, an NVIDIA GPU and driver compatible with Isaac Sim 5.1, CUDA Toolkit 12.8, Git, rsync, a C++ compiler, FFmpeg, and access to the configured Codex planner model. Keep the GPU available for one simulator and one policy server. The package versions match the 5090 deployment.

The runtime environments are separate: Isaac Sim 5.1.0.0, IsaacLab 0.54.2 and Torch 2.7.0+cu128 for simulation; Torch 2.7.1+cu128 for policy inference. The package inventories record the deployed versions. The setup script installs those complete inventories without dependency resolution, then installs the pinned local source packages. Accept the vendor's Isaac Sim license terms before the first simulator launch.

Choose a working directory and fetch the dedicated branch:

.. code-block:: bash

   mkdir -p ~/g1-experience
   cd ~/g1-experience
   git clone --branch eef-experience-station \
     https://github.com/HaoranChen0212/agentic-rl-humanoid.git RPent
   bash RPent/deployment/g1-experience/setup.sh sources "$PWD"

The source setup pins Zero-HLM and IsaacLab and applies the deployed camera, CUDA header and dependency patches. It preserves an existing checkout at a different revision and stops with an error.

Transfer Assets
---------------

Transfer the prepared external payload separately. Set ``EEF_SOURCE`` to the source machine's SSH address and transfer-directory path, in ``user@host:/absolute/path`` format. From the working directory above, run:

.. code-block:: bash

   rsync -aL --partial --info=progress2 "${EEF_SOURCE:?Set EEF_SOURCE}/" "$PWD/"
   python3 RPent/deployment/g1-experience/verify_assets.py "$PWD"

The payload contains 304 files totaling 8,743,781,746 bytes (about 8.14 GiB):

* Task1 assets, SONIC models, the Task1 checkpoint, and all files required by the shared scene manifest, including the Task3 scene.
* G1 URDF/meshes and walk/balance assets from GR00T-WholeBodyControl.
* A finalized three-file recording for restoring frame 350 and a replay reference seed.
* A consistent snapshot of the 37 legacy response records, runtime inventories, patches and a SHA-256 manifest.

The ``-L`` option copies the content behind the source transfer directory's asset links. Retain model and dataset licenses with their files. Credentials, planner traces, videos and complete runtime environments are outside this payload.

Install and Check the Runtime
-----------------------------

Set ``CUDA_HOME`` to the installed CUDA 12.8 toolkit directory, then install the environments and copy the station configuration:

.. code-block:: bash

   bash RPent/deployment/g1-experience/setup.sh envs "$PWD"
   cp RPent/deployment/g1-experience/station.example.json station.json

Edit ``station.json``: ``root`` and ``plan`` are relative to the configuration file's directory; deployment paths are relative to ``root``. Set ``codex_bin`` to the installed, authenticated planner executable and ``model`` to an available model. Then check the configuration:

.. code-block:: bash

   source RPent/.venv/bin/activate
   python -m robots.g1_sim.experience_station station.json --prepare-only

The preparation check validates task and scene manifests, required files and the saved recording without starting the GPU. Expect ``ready: true`` and ``gpu_started: false``. It also reports the number of planner sessions.

Collect a Bounded Batch
-----------------------

After preparation succeeds and planner authentication is ready, start one batch:

.. code-block:: bash

   python -m robots.g1_sim.experience_station station.json

The supplied plan restores the same frame independently for 12 position trials and six waist trials. Each EEF call uses 120 steps. Each waist trial has a 120-step primer, an 80-step waist rotation and a 120-step return to the fixed world EEF goal. The complete batch has 24 EEF calls and six waist calls, totaling 3,360 intervention steps. Restoration replay is additional work. The planner checks clearance and restoration before motion and stops on a fall, guard, error or invalid target.

The launcher splits the plan into five native planner sessions, with at most four trials per session, to limit conversation growth. Sessions run sequentially and share ``experience/eef-responses.sqlite3``. Each launch creates a unique queue directory under ``experience/runs/`` and saves separate records for each session. The launcher locks the output root to prevent another batch from using it at the same time.

Check ``collection.json`` in the queue directory for batch progress. Before starting the next session, the launcher verifies action counts, steps and EEF goals, and checks that samples were saved, restoration succeeded and cleanup finished. If collection is incomplete, the queue stops with a nonzero exit code. After an interruption, use a separate plan for unfinished trials and retain the original records.

A planner exit code alone does not establish complete collection or native task success. On each additional machine, inspect the first batch's results before collecting more samples. Repeat the same plan to measure variation between runs; add valid targets to broaden coverage.

Collection uses ``compensate_tracking=false`` to measure the controller's direct response. Later EEF calls with compensation enabled consume matching records automatically. Waist effects enter those records through the measured robot state before the EEF call. This does not train a separate waist controller. SFT export is disabled, and run memory stays local.

Share Experience and Check Accuracy
-----------------------------------

Export a consistent snapshot before transferring a ledger. Use a new export filename for each snapshot:

.. code-block:: bash

   python -m robots.g1_sim.eef_store snapshot \
     experience/eef-responses.sqlite3 experience/export.sqlite3

Copy that file to the receiving machine, then merge it into that machine's ledger:

.. code-block:: bash

   python -m robots.g1_sim.eef_store merge \
     experience/export.sqlite3 experience/eef-responses.sqlite3

Merging preserves controller signatures, ignores identical duplicates and rolls back the whole merge on conflicting record IDs. Unique run directories keep independently collected samples distinct. The controller signature uses runtime versions and source, model and checkpoint contents rather than machine-specific directories. Changing those contents or versions creates a separate compatibility group.

Keep the legacy snapshot as a separate archive. Its older record format cannot be merged with station ledgers, and its controller signature remains unchanged. The station collects a new compatibility group.

Additional samples can improve supported local predictions, but do not guarantee monotonically improving accuracy or a better result for every command. Weak support makes the adapter retain the direct command.

Keep the reserved Q0/Q1 targets outside collection, freeze the training ledger, and compare compensated and direct commands with the same 120-step horizon before claiming an improvement.

See :doc:`../simulators/g1_sim` for EEF tools, restoration limits and the adapter's calibration rules.
