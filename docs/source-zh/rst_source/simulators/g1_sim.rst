Zero-HLM G1
============

用 RPent 在 Isaac 中运行 Zero-HLM 任务，由 GR00T 和 SONIC 控制机器人。规划器可以运行完整任务，也可以分段执行策略、读取实时观测并尝试上肢和腰部纠正。

概览
----

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 动作模型

      GR00T 与 SONIC 全身控制。

   .. grid-item-card:: 规划器

      RPent 规划器，包括 Codex。

   .. grid-item-card:: 任务

      三类 Zero-HLM 任务。

   .. grid-item-card:: 硬件

      为 Isaac 和策略推理配置 GPU 环境。

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 配置
     - 任务
   * - task1
     - 行走、拿起香蕉并放入篮子。
   * - task2
     - 将帽子放入低处柜子。
   * - task3
     - 打开门，将篮子搬到凳子上。

每个任务有 100 个固定初始条件，行号从 0 开始。task2 和 task3 使用同一启动接口，需要准备对应的资源和 checkpoint。

观测与动作
~~~~~~~~~~

下表介绍默认的完整任务模式。

.. list-table::
   :header-rows: 1

   * - 接口
     - 内容
   * - 观测
     - 规划器读取运行状态、任务指标和保存的首尾 RGB 图像。图像不代表实时状态。
   * - 动作
     - 启动或停止完整 episode，使用已配置的 GR00T 与 SONIC 策略。
   * - 奖励与成功判定
     - 评测器的结束原因和成功字段决定 native_success。规划器调用 finish 不代表任务成功。
   * - 任务指令
     - 策略使用评测配置中的任务指令；规划器指令用于说明要做的实验。

重复运行同一行时，仿真会重新启动，并使用该行指定的初始条件。默认模式执行完整 episode；下文的交互模式支持分段执行和人形机器人动作纠正。Task 1 记录还支持本页末尾的失败前状态恢复流程。

安装与资源准备
--------------

在 Python 3.10–3.12 环境中安装 RPent 基础依赖：

.. code-block:: bash

   uv venv --python 3.11
   source .venv/bin/activate
   uv pip install -e .

准备 Zero-HLM 仓库、场景资源、SONIC 文件和兼容的 GR00T checkpoint。Isaac、策略服务和 RPent 分别使用独立 Python 环境。沿用现有 Zero-HLM 部署所需的环境变量，包括 CUDA 工具链配置。

Zero-HLM 启动器会在执行前校验资源与协议文件。规划器配置见 :doc:`../guides/configure_planner`。

运行一个任务
------------

在 RPent 仓库中输入四个部署路径，均使用绝对路径：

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

- 用 ``--sim-task`` 和 ``--checkpoint`` 指定匹配的任务与策略。
- ``--sim-row`` 在规划器提示中指定初始行号。
- ``--sim-max-episodes`` 限制可启动的 episode 数量。
- ``--sim-timeout-s`` 限制每次运行的总时间，包含模型和仿真启动。规划器超时应设得更长。
- ``--sim-device`` 指定策略和仿真共用的 CUDA 设备，默认 ``cuda:0``。

停止 episode 会结束本次运行启动的仿真和策略进程。退出 RPent 也会停止正在运行的 episode。

查看结果
--------

默认输出位于 ``logs/`` 下带时间戳的目录。每个 ``episodes/episode_NNNN/`` 包含：

- ``status.json``：运行阶段、原生结果和进程清理状态。
- ``policy.log`` 与 ``simulation.log``：启动和执行日志。
- ``checkpoint.json``：策略权重的来源与校验信息。
- ``rollout/launch.json``：本次任务配置与初始行号。
- ``rollout/sim/sim_eval/episodes.csv``：原生结束原因、控制步数、推理次数，以及图像和视频路径。

``completed`` 表示评测结束，任务是否成功应查看 ``native_success`` 和 ``terminal_reason``。手动停止或达到运行时限后，若没有原生结果，成功状态保持未知。评测器保存结果后，可用 ``observe`` 查看首尾图像。视频沿用原始配置，行号为 9、19、…、99 的场景保存第一和第三人称视频。

交互工具与人形机器人纠正
------------------------

在上面的命令中加入 ``--sim-interactive --sim-urdf /absolute/path/to/g1_29dof.urdf``，并将路径换成全身控制仓库中的 G1 身体模型。仿真 Python 环境除了已有的 Zero-HLM 依赖，还需提供 NumPy 和 SciPy。省略 URDF 参数时，默认使用同级 ``GR00T-WholeBodyControl`` 仓库附带的 G1 模型。

等待状态变为 ``paused``，先调用 ``get_robot_info`` 和 ``observe_current``，再用 ``groot_act`` 执行一个 chunk。只有动作工具会推进物理仿真。结束前先调用 ``stop_rollout`` 释放策略和仿真进程，再调用 ``finish``。会话时限包含启动和等待规划器的时间，reset 也占用 episode 预算。

.. list-table::
   :header-rows: 1

   * - 能力
     - 工具与行为
   * - 状态与图像
     - ``get_robot_info`` 返回关节名称、限位、坐标系和控制频率。``observe_current`` 获取第一人称、第三人称和网格相机 RGB 图像；``view_env_state`` 查看历史观测。
   * - 策略执行
     - ``groot_act`` 执行 1–4 个 chunk 后暂停。可选的 prompt 会传给 GR00T。task1 每个 chunk 执行 16 个控制步。
   * - 重置
     - ``reset`` 在同一仿真进程中恢复指定初始条件，同时清空策略历史。
   * - 手部
     - ``set_gripper`` 和 ``release`` 控制手部开合。参考模式下由 SONIC 保持身体参考，legacy 模式下全身策略继续运行。右手指令按二值处理。
   * - 几何查询
     - ``sample_world_xyz`` 和 ``query_world_map`` 使用保存的网格相机 RGB-D 和标定。像素按行、列顺序输入，返回世界坐标，单位为米。
   * - 正运动学
     - ``forward_kinematics`` 计算双腕与躯干位姿；使用实时关节角度时，还会报告与 Isaac 实测位姿的差异。
   * - 逆运动学
     - ``solve_ik`` 固定腰部和基座，求解单臂或双臂目标。目标使用世界 xyz 和可选的 wxyz 四元数，返回收敛状态与残差，不执行动作。
   * - 动作纠正
     - ``execute_upper_body`` 设置指定上肢或腰部关节的目标角，参考模式下由 SONIC 跟踪编辑后的动作参考。``move_to``、``rotate_wrist`` 和 ``rotate_waist`` 使用同一控制模式。
       ``lift_wrist`` 在 SONIC 动作上叠加向上的关节修正，持续 32–160 步，请求抬升量不超过 0.10 m。修正在前 32 步逐渐增加，调用结束后撤销。手部仍执行原策略指令，执行后需核对手腕和物体的实际位移。

       在 ``lift_wrist`` 中设置 ``smooth=True`` 后，所选手臂的关节目标角在后续调用中持续平滑，包括恢复原策略的过渡阶段，直到重置环境。平滑权重为 0.25，每步目标角变化不超过 0.04 rad。平滑会改变策略响应，需检查实际动作和任务结果。

       ``servo_wrist`` 根据实测关节位置调整手腕，请求位移不超过 0.15 m，使用世界坐标，持续 40–160 个控制步。执行期间以初始手腕朝向为软目标，保持指定手部开合状态（0 为闭合，1 为张开）。如果已启用手臂平滑，需先重置。

       ``servo_wrist_path`` 用 80–480 个控制步跟踪 1–4 个世界坐标路径点，中途不停顿。从当前腕部位置到第一个路径点，以及后续相邻路径点之间，每段直线距离须大于零且不超过 0.15 m，总长不超过 0.45 m。该工具尚未通过 Task 1 放置成功验证。
   * - 放置验证
     - 修正前调用 ``begin_placement_validation``，可在原生判定成功后继续执行。验证要求右手张开、双腕距物体至少 0.30 m，物体须连续 2 秒位于 Task 1 篮子的保守边界内，速度低于 0.025 m/s。边界根据已加载的 USD 资产确定。

       ``placement_validation`` 单独报告这些检查结果，与原生成功判定分开记录。仍需结合视频确认物体实际落在篮内。跌倒或达到步数上限会结束执行，重置会清除此模式。
   * - 实验笔记
     - ``read_text_file``、``list_dir`` 和 ``write_text_file`` 沿用 RPent 的记忆访问权限。

腕部目标指向 ``wrist_yaw_link`` 原点，不代表指尖或标定后的抓取点。IK 求解前会核验腕部模型与 Isaac 是否一致。已测试的 task1 场景中，reset 后双腕 FK 偏差小于 0.03 毫米；URDF 躯干原点与 Isaac 相差 10 毫米。测量场景中的躯干位置时，应使用返回的原生位姿。

默认使用 ``--sim-controller-mode reference``。第一个动作工具查询 VLA，获取起始参考。连续调用参考工具时，后续工具接续上一工具已执行的 token 和动作窗口，编辑指定轨迹并重新编码，交给 SONIC 跟踪。

SONIC 控制全部身体关节，保留历史状态和执行器增益。身体运动工具保持双手开合不变。重置环境，或由其他控制器推进物理仿真后，保存的参考失效。

``set_gripper`` 和 ``release`` 在手指运动时继续使用参考控制。关节参考的剩余速度在 0.2 秒内平滑降为零，随后保持身体参考。执行后检查手腕和物体的实际运动；保持关节参考不能保证手腕在世界坐标中静止，也不能证明抓取成功。

参考控制需要将匹配的 ``model_kinematic.onnx`` 和 ``reference-manifest.json`` 放在当前 SONIC 编码器、解码器及观测配置所在目录。执行前校验资源哈希和关节顺序。仿真 Python 需要 ONNX Runtime 和 PyYAML。显式设置 ``--sim-controller-mode legacy`` 可使用独立的平衡控制器，此模式需要 ``--sim-walk-assets``。

``execute_upper_body`` 对所选关节的参考角度插值，最后 20% 的控制步保持请求角度。单次目标与实测角度之差最多为 0.35 rad。根部倾角超过 12°、高度下降超过 8 cm、水平漂移超过 15 cm，或速度超过 0.6 m/s 时停止。使用参考控制前，需关闭持续生效的手臂平滑。

结果报告实测关节误差和 ``balance.stop_reason``。所有指定关节误差均不超过 0.03 rad 且未触发稳定性停止，``target_reached`` 才为真。调用结束后仿真暂停。交回 VLA 时用 20 个控制步平滑过渡 token，SONIC 历史保持连续。

``servo_wrist`` 和 ``servo_wrist_path`` 限制每步电机目标角变化不超过 0.012 弧度，相邻步的角度增量之差不超过 0.0012 弧度。这两个工具的 IK 目标要求肘关节角不低于 0.12 弧度、腕关节角保持在 ±0.95 弧度内，同时遵守 URDF 限位；实际关节可能超出这些目标范围。受约束的 IK 无法满足误差要求或躯干倾角超过 12°，执行就会暂停。

这些纠正工具仍属实验性功能，不提供碰撞规避。每次纠正后，检查 ``target_reached``、实际关节位置、腕部位姿和跌倒指标。IK 收敛不代表机器人已到达目标。

交互记录
~~~~~~~~

每次会话保存 ``observation_NNNNNN.json``、三路 RGB 图像，以及包含网格深度、世界坐标和相机标定的 NPZ 文件。Gaussian Splatting（GS）第一人称画面的背景与网格图像不同，像素到世界坐标的查询只能使用配套的网格相机图像。

每个 ``attempt_NNNN/`` 下的动作目录保存实际电机目标、物理状态，以及执行前后的观测编号。参考控制报告 ``control_mode=sonic_reference_tracking``、``post_decoder_overrides=false`` 和实测稳定性。

第一个参考工具报告 ``seed_vla_queries=1`` 和 ``reference_seed_source=vla``。连续调用的后续工具报告 ``seed_vla_queries=0`` 和 ``reference_seed_source=previous_tool``。\ ``references.npz`` 保存参考窗口和编码后的 token；``reference_seed_directory`` 在查询 VLA 时指向起始策略输入和 token，接续已有参考时为 null。

``commands.jsonl`` 保存工具请求与响应路径。未启用 ``--sim-record-analysis`` 时，视频沿用原生录制间隔。交互记录标记为 ``interactive_intervention``，仍需单独的数据转换才能用于训练，因此保留 ``training_ready=false``。

启用 ``--sim-record-analysis`` 后，每次 GR00T 请求还会在动作目录中保存 ``query_NNNN/``。打开 ``request.json`` 可查看控制步、动作覆盖设置、请求状态和图像路径。

PNG 无损保存输入 RGB 像素，``state.npz`` 保存数值状态输入。这些内容是传入推理客户端的数据，尚未经过服务端预处理。

``returned`` 表示客户端调用已返回，不代表任务成功。录制会增加磁盘读写；录制失败会停止该次请求。

尚未迁移的能力
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 未实现能力
     - 缺少的接口或资源
   * - Lingbot/WAM 执行
     - G1 使用 GR00T/SONIC token；RoboTwin 的权重和双臂动作格式不能直接复用。
   * - 精确的世界坐标腕部跟踪
     - legacy 模式的关节覆盖未补偿移动基座的动态影响。该模式的有限步测试中，移腕后误差约 13.4 cm，转腕后偏移约 6.8 cm。参考模式的到位情况单独测量。
   * - 带碰撞和平衡约束的 IK
     - 需要 G1 碰撞模型、接触约束，以及与全身轨迹控制器的集成。
   * - 稳定的导航和落脚点控制
     - ``move_root`` 支持有界的平面调整，尚不支持导航和落脚点规划。
   * - 精确恢复中间状态
     - Task 1 可以重建记录的物理状态和 SONIC 历史；无法保证隐藏的接触状态及后续随机运动完全一致。
   * - GS 背景深度与腕部相机
     - 网格深度不能覆盖完整 GS 场景，当前适配也没有腕部相机传感器和标定。
   * - 语义分割工具
     - 尚未接入 SAM3 类对象定位，几何查询需要先选定像素。
   * - 因果验证与学习
     - Task 1 支持事件分析和姿态参考检索；因果验证、训练格式导出和 RL 更新仍需单独实现。
   * - Dashboard 控制
     - 交互工具和探索模式通过 CLI 规划器运行；Dashboard 控制尚未接入。

GPU 冒烟测试使用 RTX 5090、task1 第 9 行初始条件和已有的 ``walk_pick_place_20k`` checkpoint，检查有限步执行、同进程 reset、记录保存与进程清理。task2 和 task3 尚未完成交互 GPU 验证。这些检查验证了上述交互流程，不代表任务成功率。

采集 Task 1 轨迹
----------------

沿用首次运行示例中的部署路径，并选择 Task 1 checkpoint。在 RPent 环境中安装分析依赖，然后采集 1,000 条策略轨迹。此命令无需规划器，也不调用外部语言模型 API。

.. code-block:: bash

   uv pip install -e ".[g1-analysis]"
   python -m robots.g1_sim.collect_task1 \
     --zerohlm-root "$ZEROHLM_ROOT" --sim-python "$SIM_PYTHON" \
     --policy-python "$POLICY_PYTHON" --checkpoint "$G1_CHECKPOINT" \
     --sim-task task1 --sim-interactive --sim-record-analysis \
     --sim-timeout-s 3600 --count 1000 --episodes-per-session 5 \
     --output-dir logs/task1-collection

采集器对 manifest 中的 100 个初始条件各运行 10 次。GR00T 使用原生随机采样，无法为每条轨迹指定随机种子。采集过程不施加动作修正。每条轨迹记录全部控制步和双视角视频，视频第 0 帧对应控制步 1。

``collection-status.json`` 显示进度和原生成功、失败数量。\ ``episodes.jsonl`` 分别记录完成样本与运行错误。每条完整采集的轨迹保存视频，以及 \ ``analysis-meta.json``、\ ``trajectory.jsonl`` 和 \ ``recording-complete.json``。

元数据包含初始场景、checkpoint 哈希值、控制频率和启动协议。轨迹包含关节位置、根节点与物体状态、腕部位姿、策略 token、手部命令和实际执行的关节目标。接触测量尚未接入，数据保留 \ ``training_ready=false`` 标记。

采集器遇到运行错误或剩余磁盘空间低于 30 GiB 时停止。创建 \ ``logs/task1-collection/STOP`` 可请求在当前有步数上限的命令结束后停止。恢复时删除此文件，并重新运行相同命令。采集器先校验完成轨迹的哈希值和采集计划，再继续采集；中断的轨迹不计入完成数量。

每个仿真会话受配置的实际运行时间上限；若会话无法在期限内完成，可使用新的采集计划和输出目录，并减小 \ ``--episodes-per-session``。

分析 Task 1 轨迹
----------------

先为 Task 1 LeRobot 数据集建立参考索引。下面沿用 Zero-HLM 部署变量，并分析第一条采集轨迹。

.. code-block:: bash

   python -m robots.g1_sim.analysis index \
     --sources "$ZEROHLM_ROOT/data/task1" \
     --output logs/task1-demo-index.json
   python -m robots.g1_sim.analysis diagnose \
     --source logs/task1-collection/session_00001/episode_0001/attempt_0001 \
     --index logs/task1-demo-index.json \
     --output logs/task1-diagnosis.json

索引也可接收采集目录，并纳入其中原生判定成功的轨迹。Demo 缺少逐条原生成功结果和物体世界位姿，因此参考标签保留为 \ ``demonstration_unverified``。

规划器可调用 \ ``inspect_episode``、\ ``segment_task1``、\ ``find_reference_segments``、\ ``compare_segments`` 和 \ ``diagnose_episode``，JSON 报告保存到运行目录的 \ ``analysis/`` 下。输入可以是 Task 1 Parquet 文件，或启用 \ ``--sim-record-analysis`` 后生成的 attempt 目录。使用 Python 分析命令时无需运行仿真。

选择修正动作前，可用 \ ``compare_grasp_dynamics`` 比较实际手部运动。将两条记录的 attempt 目录传给 \ ``source`` 和 \ ``reference``，再把 \ ``segment_task1`` 中的闭手帧传给 \ ``closure_frame`` 和 \ ``reference_closure_frame``。两条记录的控制频率必须相同。

默认比较右手闭合前 0.32 秒至闭合后 3 秒；可用 \ ``side``、\ ``before_s`` 和 \ ``after_s`` 调整手侧和时间范围。

工具比较实际手指关节、腕部运动和物体抬升，将逐帧对照保存到 \ ``analysis/``，返回最多一个供画面复核的 \ ``key_review_window``。在两条记录都保持闭手指令的时段内，首次持续 0.12 秒的手指关节差达到 15 度或物体抬升差达到 3 cm，会触发窗口选择。

这些阈值是启发式规则。手指差异也可能是抓空后的结果，应结合画面判断原因。缺失的手指测量保留为未知，超出记录范围的窗口会标为不完整。

阶段切分识别手部开合、物体持续抬升、物体下降、跌倒和原生成功事件。

检索按事件前的关节与手部姿态匹配，尚未匹配画面和场景布局。片段对比使用有采样数量上限的动态时间规整，返回差异和对应帧号。

诊断检查从闭手指令到再次松手或原生终止之间是否出现物体持续抬升，并记录闭手到持续抬升的延迟。闭手后未出现持续抬升时，报告会标记该事件；闭手时间短于持续抬升的判定时长时，则标记为观测不足。

诊断还会标记物体持续抬升后在目标审阅区域外持续下降的事件。审阅区域以目标为中心，沿世界坐标 X 轴向两侧各延伸 0.15 m，沿 Y 轴向两侧各延伸 0.10 m。可能的解释包括支撑丢失、目标外松手和有意的中间调整动作。

报告包含可能的原因、证据、建议尝试纠正的时间段和启发式阈值。暂停轨迹的任务结果保持未知，成功轨迹也可能包含被标记的中间事件。原生结果为失败但没有找到候选原因时，\ ``diagnosis_status`` 为 \ ``unresolved_failure``。

因果干预实验、自动执行修正、视觉检索、基于接触信息的抓取诊断和训练数据导出仍需后续实现。

选择重点审阅片段
----------------

使用前面安装的分析依赖，从已录制轨迹中选出值得检查的片段。以下命令最多选择 3 个片段，每段 2 秒：

.. code-block:: bash

   python -m robots.g1_sim.critical_regions \
     --source logs/task1-collection/session_00001/episode_0001/attempt_0001 \
     --method events --top-k 3 --window-s 2 \
     --output logs/task1-critical-regions.json

规划器也可调用 \ ``judge_critical_regions``，传入相同的轨迹、方法、片段数量和时长。报告保存帧号、时间范围、观测证据、源文件哈希和所选片段占整条轨迹的比例。

.. list-table:: 选择方法
   :header-rows: 1
   :widths: 20 45 35

   * - 方法
     - 选择依据
     - 如何理解
   * - ``events``
     - 闭手后未持续抬升、目标审阅区域外持续下降或掉落、抬升、松手、跌倒
     - 与任务相关的观测和修正假设
   * - ``waypoints``
     - 重建关节、手部和已有几何状态所需的关键点
     - 描述动作结构
   * - ``pelt``
     - 对同一组信号按 10 Hz 采样后寻找变化
     - 使用上游 \ ``ruptures`` 库划分阶段
   * - ``chunk_disagreement``
     - 对齐相邻预测中相同动作时刻，再比较差异
     - 单次采样的策略不一致性，需要已保存的预测
   * - ``ensemble``
     - 合并各方法内部排名，优先考虑附近有多种方法支持的片段
     - 探索性排序，多种方法一致仍不能证明因果关系

``waypoints`` 借鉴了 `AWE <https://proceedings.mlr.press/v229/shi23b.html>`_ 的轨迹重建思路，先缩放状态坐标，再按时间做线性插值。工具逐帧验证这些坐标中的误差不超过 0.5；误差定义、控制器和训练方法均有别于原论文。\ ``pelt`` 使用 `ruptures PELT <https://centre-borelli.github.io/ruptures-docs/user-guide/detection/pelt/>`_，代价函数为 L2，惩罚参数为 12。

``chunk_disagreement`` 借鉴 `Sentinel/STAC <https://proceedings.mlr.press/v270/agia25a.html>`_ 对预测重叠时段的比较。当前每次查询只有一份预测；完整 STAC 使用动作分布，并在成功轨迹上校准。因此报告中的差异分数尚不能解释为失败概率。

接受修正假设前，应结合第一人称视频和状态证据复核。所选帧可能早于症状得到确认的时刻；延迟确认的事件会记录 \ ``available_at_frame``。验证因果关系仍需受控干预和新的 rollout。融合排序可能让幅度较大的动作变化挤掉任务事件，因此应先分别比较各方法，再为数据集选择默认方法。

为保证比较可复现，将 \ ``episodes.jsonl`` 中已完成的条目固定保存为 JSON 文件，顶层包含 \ ``selection`` 和 \ ``episodes``。每条保留样本编号、场景行号、重复编号、attempt 路径、原生结果和轨迹哈希。比较命令会校验轨迹哈希和录制完成标记：

.. code-block:: bash

   python -m robots.g1_sim.critical_evaluation \
     --cohort logs/task1-cohort.json \
     --output-dir logs/task1-comparison --top-k 3 --window-s 2

``comparison.json`` 和各方法报告包含上述 5 种方法、均匀取窗、100 次使用固定随机种子的分层随机取窗结果。部分方法返回较少片段，轨迹边缘也可能截短窗口，因此报告会列出实际覆盖比例。可选参数 \ ``--annotations`` 接收带有 \ ``episodes`` 映射的文件：键为样本编号字符串，值为包含 \ ``label``、\ ``start_frame`` 和 \ ``end_frame`` 的列表。与标注事件重叠只表示覆盖到了待审阅区域；未标注时段不会被算作负样本。训练或校准选择器前，同一场景的重复运行应放入同一个数据划分。

回看动作与后续症状
------------------

事件报告会关联建议检查的动作时段，以及后续确认症状的时段。物体掉落事件还会关联前 10 秒内最多 3 个手部开合或抬升事件。这些关联表示时间上的前后关系，不能据此确定哪段动作导致了结果。\ ``coverage_including_context_fraction`` 包含这些额外片段的审阅时间。

确保 PATH 中有 \ ``ffmpeg`` 和 \ ``ffprobe``，然后将上面的报告导出到尚不存在的目录：

.. code-block:: bash

   python -m robots.g1_sim.critical_review \
     --report logs/task1-critical-regions.json \
     --output-dir logs/task1-critical-review

打开 \ ``logs/task1-critical-review/index.html``，可播放第一人称片段，查看由每段首帧、中间帧和末帧组成的拼图，以及对应的事件证据。\ ``review.json`` 保存源文件哈希和准确的帧号映射。导出时会校验视频帧率和帧数：rollout 视频第 0 帧对应控制步 1，示范视频则从状态帧 0 开始。录制必须已经完成，已有输出目录会被保留。

规划器可把 \ ``judge_critical_regions`` 返回的 \ ``report_path`` 传给 \ ``export_critical_review``。工具将相同的审阅文件保存到本次运行的分析目录，并返回 HTML、清单和图片路径。

恢复到失败前
------------

在开启 ``--sim-record-analysis`` 的交互会话中，调用 ``restore_to_frame(source, frame)`` 可恢复到 Task 1 记录中的某个控制步并暂停。\ ``source`` 指向已完成的 attempt 目录，``frame`` 必须早于原轨迹的终止帧。每次恢复计入 ``--sim-max-episodes`` 限制的 episode 数量。源轨迹从开始到目标帧只能包含原生策略动作，checkpoint、配置和 manifest 必须与当前会话一致。

工具恢复场景、机器人和物体的动力学状态以及 SONIC 历史，随后返回新观测图像和状态对比。执行修正前，检查 ``physical_state_matches`` 和 ``controller.controller_targets_match``。如果重放提前终止，工具返回实际到达的帧，不会写入目标帧状态。\ ``restore-progress.json`` 保存写入记录状态前后的误差，``restored-state.json`` 单独记录状态写入，保留重放轨迹。

轨迹分析核验 ``restore-progress.json`` 后，从 ``restored-state.json`` 开始读取后续动作，排除重放前缀，并保留原控制步编号。原始文件保持不变。恢复记录缺失或校验失败时，停止分析该次恢复尝试。

``exact_restore`` 始终为 false：源记录没有保存 GR00T 随机数状态，物理引擎内部的接触求解状态也无法精确恢复。背景变换与 manifest 核对，但不检查渲染图像逐像素一致。校验通过只表示暂停处的测量状态匹配，后续运动仍需实测。可以调用 ``groot_act`` 或动作干预工具继续执行，并记录修正结果。

Pink 末端移动
-------------

交互模式下调用 ``move_eef_to(arm, xyz, quat_wxyz=None, steps=120)``。目标点是 ``wrist_yaw_link`` 原点，位置使用世界坐标，单位为米，姿态使用 wxyz 四元数。省略姿态时保持起始姿态。执行期间保持双手当前开合指令。每次接受 20–160 个控制步，位移不超过 0.15 米，旋转不超过 45 度。

在 Isaac Python 环境中安装可选依赖，并遵守现有部署的包版本约束：

.. code-block:: bash

   uv pip install --python "$SIM_PYTHON" -e '.[g1-pink]'

已验证的依赖版本为 Pink 3.1.0、Pinocchio 2.7.0、qpsolvers 4.13.0 和 quadprog 0.1.14。

参考模式下，Pink 计算关节轨迹，SONIC 负责跟踪。参考关节速度限制为 0.6 rad/s；有界的关节误差反馈在编码前修正参考。

检查 ``target_reached``、``achieved_position_error_m`` 和 ``achieved_rotation_error_rad``。到位容差为 5 mm 和 0.03 rad；``ik.qp_solved`` 只说明参考空间中的 IK 求解成功。

身体移动可能使固定参考偏离世界坐标目标，因此需要检查实测腕部位姿，必要时重新规划。工具没有避障或接触约束，交回 VLA 后也不持续保持腕部姿态。\ ``solve_ik`` 仍只计算不执行，``servo_wrist`` 保留独立的反馈后端。

需要在指定步数内补偿跟踪误差时，为 ``move_eef_to`` 设置 ``compensate_tracking=True``，传入希望实际到达的腕部位姿。工具最多调整 8 mm 的位置指令和 3 度的朝向指令，再按原定步数执行一段动作。关闭补偿时，原样发送请求的位姿。启用前需检查位置和朝向调整所需的净空。

默认模式 ``--sim-eef-experience-mode online`` 记录每段完成动作的起始状态、实际参考、发送指令和最终实测位姿。下一次调用及后续会话会从 ``--sim-eef-experience-path`` 检索匹配记录；默认数据库位于所选 G1 记忆目录下的 ``_internal/eef-responses.sqlite3``。工具用这些记录拟合响应模型。

工具按控制器版本、步数、参考、姿态、速度、手部开合和物体几何匹配记录，用较早的样本选择局部响应模型，留出近期样本测量预测误差。

样本必须充分覆盖位置和朝向指令，才允许补偿。考虑实测不确定性后，位置和朝向误差都应有望减小；否则保留原指令。

缺少实际参考的旧记录仅供分析。中断或失稳的动作会留档，但不参与拟合。这些检查不能保证每次补偿都能改善结果，也不能证明接触安全。

返回的 ``eef_response`` 列出期望、指令、预测和实测位姿，训练与校准证据，以及启用或拒绝补偿的原因。\ ``eef_response.goal_reached`` 判断是否到达期望目标；``target_reached`` 判断是否到达指令位姿，两者容差均为 5 mm 和 0.03 rad。

``--sim-eef-experience-mode frozen`` 在仿真进程启动时读取固定只读快照；``off`` 关闭存储和预测。

对比补偿前后的效果时，需在两次运行开始前冻结数据库，测试结果不得参与模型选择或补偿计算。两次恢复同一状态，并向 ``reference_seed_path`` 传入同一个已保存的 ``seed.npz``，即可重放参考 token，避免重新查询 VLA。恢复仍不包含隐藏接触状态，因此还需测量重复性。

``reach_eef`` 保留独立的多段反馈预算；其内部动作仍会记录响应，但不会再次应用这项补偿。

以下测量使用 ``--sim-controller-mode legacy``。

一次有界 Task 1 检查恢复了记录中的第 480 帧，并要求右腕上移 1 厘米。连续两次调用同一个世界坐标目标，每次 160 步，位置误差分别为 6.54 毫米和 1.36 毫米，最终姿态误差为 0.0079 rad，机器人没有跌倒。首次调用未满足 5 毫米阈值。另一次单次调用的误差为 8.18 毫米。这些结果只对应具体干预，不代表任务成功率或稳定性基准。再次调用前检查返回状态；细化同一个目标时，显式传入原目标姿态。

复盘介入效果
------------

对于包含 ``plan.json``、``started.json`` 和逐次试验 JSON 文件的 Task 1 实验，每次尝试结束后让规划器调用 ``review_intervention_attempt``。传入实验目录 ``experiment_dir``、原失败样本编号 ``failure_id`` 和从 1 开始的尝试编号 ``attempt``。工具保存实测变化、策略续跑结果、介入前后图像路径，以及同一样本、阶段和工具的累计成功率。

选择下一次修正前，用 ``find_intervention_experience`` 查询同一实验目录，可按 ``failure_id``、``phase`` 或 ``tool_name`` 筛选。结果包含成功和失败案例，以及全部匹配尝试的统计；``top_k`` 只限制每类返回的案例数，不改变统计分母。执行异常计入尝试次数，尚未结束的尝试不计入成功率。

两个工具也支持组合修复批次，批次记录包括 ``cohort.json``，以及每次尝试的 ``reserved.json``、``evidence.json``、``review-summary.json`` 和 ``completed.json``。结果分别统计已记录尝试的原生任务成功、局部抓持验证、策略交接和执行异常，并附上动作成本与复盘链接。已分配的尝试缺少完成标记时，仍记为待完成。

查询组合修复批次时，``phase`` 按计划目标筛选，例如 ``first_grasp``。``tool_name`` 匹配组合中实际执行过的任一干预工具。两个工具会核对 ``reserved.json`` 中记录的计划哈希，确认计划来源与 ``cohort.json`` 一致；校验使用已保存的记录，不重新读取原始轨迹。

判断视野是否改善，需要对比保存的图像。成功率反映观测到的结果；检验介入的因果收益还需要同状态下不介入的续跑对照。复盘工具读取已保存的记录，固定候选方案保持不变。

复用已审阅的经验
~~~~~~~~~~~~~~~~

在 G1 命令中加入 ``--memory-profile local --memory-dir /path/to/task1-memory``，将路径替换为已审阅的记忆目录。规划器会在选择修正前读取 ``MEMORY.md`` 和相关条目。多次运行使用同一目录，就能读取之前的经验；评估模式未指定 ``--memory-dir`` 时，使用本次运行输出下的 ``memory`` 目录；探索模式默认使用 G1 持久记忆。

执行期间，已发布的记忆只读。将本次试验笔记保存到运行输出目录，审阅证据后，按 :doc:`../guides/memory` 的维护流程发布。每条经验应保留成功次数、尝试总数、场景条件和来源记录。

对包含输入记录的介入实验，``review_intervention_attempt`` 关联介入前和策略接管后的输入，并校验文件完整性。缺少记录时，无法确认对应的输入。

判断介入后的好转是否源于视野改善前，先比较记录中的图像。服务端模型张量需要另行采集。

面向修复结果的流程
~~~~~~~~~~~~~~~~~~

默认目标是介入后交回原策略，由原策略完成任务。只有用户明确要求时才安排直接续跑或保持腕位的对照；若保持动作本身能够解决失败原因，仍可作为修复手段。旧实验记忆中要求必须安排对照的建议不再适用于默认流程。

经验查询返回的 ``repair_rates`` 和单次复盘返回的 ``repair_rates_after`` 统计修复结果。分母包含已结束的修复尝试和执行异常，排除未结束尝试与无介入对照；分情境汇总区分不同介入条件。历史统计仍保留。环境原生成功即为任务成功，放置几何检查仅用于诊断，不否决原生成功。

交回策略前，应检查实际运动、抓握保持、障碍物净空和机器人稳定性。对于篮沿碰撞，先定位更早的接触，再考虑抬升后跨越篮沿。执行满固定时长不能证明已经适合交接。这些是规划器的操作指引，复盘工具尚未实现自动交接门控。

归类失败原因
------------

选择修复动作前，调用 ``attribute_task1_failure`` 读取已有轨迹。用 ``source`` 指定尝试目录，用 ``start_frame`` 和 ``end_frame`` 指定包含首尾帧的审阅窗口；``side`` 默认为 ``right``。省略帧参数会检查整条可用记录。工具只读取数据，不推进仿真。

报告包含八类内置原因及记忆中已注册的新类别。内置原因包括：抓取对齐、目标可达性、目标可见性、运输滑落、运输碰撞、过早松手、闭手时机和放置对齐。每类记录支持证据、反证、缺失信息和下一步核查项，多个原因假设可以并存。证据状态包括有证据支持、候选原因、证据不足、证据冲突和当前证据不支持。“有证据支持”表示证据支持该假设，不代表已确认它导致最终失败。报告会列出后续再次抬升，便于检查中途异常是否已经恢复。

当前自动检查使用世界状态和手部命令，接触、可见性和可达性需要补充证据。目标外开手后下降可支持过早松手假设，保持闭手命令时的手物分离只列为滑落候选。成功或尚未结束的记录保留原生结果，不计入失败原因统计。

省略 ``review_path`` 可直接根据已记录的状态归类。补充画面或测量证据时，用 ``review_path`` 指定 JSON 文件，将 ``schema`` 填为 ``task1_attribution_review_v1``，并填写轨迹的 ``trajectory_sha256``、审阅者 ``reviewer`` 和 ``findings`` 列表。工具输出的 ``task1_failure_attribution_v2`` 是归因报告；后续补充证据仍需使用审阅文件格式。

每项填写原因编号 ``cause``、证据判断 ``assessment``\ （候选 ``candidate``、支持 ``supports`` 或反驳 ``contradicts``）、包含首尾帧的范围 ``frames``、说明 ``note``、相对该 JSON 文件且已存在的证据路径 ``evidence_path`` 和证据类型 ``evidence_kind``。类型可选 ``video``、``policy_input``、``contact_log`` 或 ``reachability``。可见性归因必须引用真实策略输入，可达性归因必须引用可达性检查；支持碰撞归因还需提供 ``event_frame`` 和 ``loss_frame``，确认碰撞早于失去支撑。

输出保留证据文件哈希及审阅者，冲突意见单独标记。

组合并复盘修复动作
------------------

先调用 ``find_task1_repair_skills(query)`` 查找内置和已有经验中注册的类别。结果返回完整目录，将文字匹配项排在前面；仍需比较适用条件。找到匹配项后，用 ``get_task1_repair_skill(cause)`` 读取方法，再选择修复计划。计划会加载该 skill 及最新改进记录。抓取对齐 skill 仅在样本 273 上做过验证；其余内置 skill 尚未验证。

失败类别描述原因，行为技能描述多个类别可以共用的动作流程。调用 ``get_task1_behavior_skills()``，查看首次抓取、让目标进入视野、保持净空搬运、放置并松手这四类流程的适用条件、禁用条件、参数、检查和失败处理；传入 ``cause`` 可筛选对应修复方法使用的行为技能。这些技能标记为 ``planner_procedure`` 和 ``proposed``，由规划器逐步执行并检查结果，没有独立的可执行程序。

使用不熟悉的工具前，调用 ``get_tool_contract(name)`` 查看注册的参数格式、说明和版本；省略 ``name`` 可列出当前模式可用的工具。查阅工具说明中的单位和范围，并核对本次运行使用的控制器模式和资源。工具调用完成或 IK 收敛，均不能证明机器人已达到请求的位姿。

调用 ``plan_task1_repair``，传入 ``attribution_path``、原因编号 ``cause`` 和可选的观测文件 ``snapshot_path``，获取带版本的修复方法。每个阶段列出可选工具、完成条件和未达预期时的处理方式。动作数值由最新状态决定；原策略已能继续时，可以提前交接。方法提供规划指引，不会自动执行动作或强制检查阶段条件。短程站位调整需配置行走后端，见 `调整机器人站位`_。

证据指向现有类别之外的原因时，原生 Explore 可在查找后调用 ``create_task1_repair_skill``。填写原因名称、适用条件、与已有类别的区别、证据、所需检查、组合动作和完成条件，动作阶段从现有规划阶段中选择。工具保存独立的 ``SKILL.md`` 和记忆提案，验证状态为 ``proposed``，保留已有定义。创建后需引用证据重新归因，再选择新类别的修复计划；注册本身不证明原因成立或方法有效。

每次 Explore 尝试记录原因和 skill 版本。复盘时，在 ``review_attempt`` 的 ``skill_refinement`` 中说明方法的适用条件、动作改进和待验证项；工具把这些建议与实际效果、原生结果及介入开销一起保存。调用 ``reset()`` 后重新读取匹配的 skill 并选择计划，即可使用本轮改进记录。

运行结束后，原生记忆合并发布新增定义和改进记录，供后续运行查找。设置 ``--no-auto-merge-memory`` 则保留为本轮草稿。改进建议仍需验证。从同一恢复点反复尝试，不能证明方法在其他场景中也有效。创建和更新 skill 均遵守本轮尝试额度、抓取交接条件及原生成功判据。

新的尝试记录方法、机器人代码、行为技能和工具接口的版本，分别保存观察事实与改进建议。重新读取经验可以更新规划器的上下文，方法版本可以保持不变。

证据摘要核对原始复盘档案的哈希，分别统计局部结果、策略交接、原生成功、失败和未知结果。不同恢复点按源轨迹哈希和恢复帧统计。缺失或被修改的记录、未绑定版本的旧记录及其他版本的记录会单独标记；这些统计不会提高技能的验证等级。

扩大适用范围前，记录具体方法版本、测试条件和全部结果。在独立选择的恢复点上测试，并在修改后复测此前成功的情况。出现反例后，重新审查适用范围。RPent 原生 Codex 规划器负责控制器探索及总结。

每步动作前后，调用 ``measure_task1_repair_state``，用 ``snapshot_path`` 指定观测 JSON 文件，读取物体、腕部和根部位姿、速度、相对距离、手部命令与原生结果。位置使用世界坐标系，单位为米。物体位置来自仿真真值，不代表策略已经看见物体；距离也不能直接证明抓持、障碍净空或已经适合松手。

查看连续运动时，调用 ``measure_task1_motion_window``，用 ``trace_path`` 指定 JSONL 记录，用 ``start_frame`` 和 ``end_frame`` 指定含首尾帧的范围。所选范围不能缺帧，结果包含根部、腕部、物体运动及源文件哈希。指定 ``joint_names`` 可在结果中加入实测关节角度。

位移均相对所选范围的首帧计算，报告只给出测量值。抓取验证使用 ``verify_grasp``，以闭手前的帧为位移基准。

调用 ``review_task1_repair_sequence``，用 ``record_path`` 指定一次组合介入的记录。JSON 包含 ``schema`` 值 ``task1_repair_sequence_v1``、非空 ``attempt_id``、``plan_path``、计划文件的 ``plan_sha256``、``status`` 和 ``steps``。状态可选 ``running``、``complete`` 或 ``error``。

每步记录 ``stage_id``、``tool``、``arguments``、``before_path``、``after_path`` 和 ``result_path``。路径相对记录文件，结果文件保存工具返回的原始数据。观测必须来自同一次会话、同一场景和同一轮仿真，并按时间排列。复盘比较实际运动，标出跟踪失败，保留证据文件哈希。

一次组合介入及后续策略执行合计一次尝试。比较结果时区分方法版本和参数。复盘独立记录原生成功、跟踪失败与执行异常；不会据此证明策略已经完整续跑、自动补跑或汇总成功率。已有单动作经验报告保留原格式。

探索失败修复
------------

使用 ``--explore`` 从同一失败前状态尝试修复，并在每次尝试后复盘。需要 Task 1、交互模式、分析录制，以及符合 `恢复到失败前`_ 要求的已完成 attempt 目录。沿用“运行一个任务”中填写的部署路径，下面的命令最多尝试修复两次：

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

第一轮会自动恢复到指定帧。同一轮可以组合多次移动、观测和计算。每轮结束后，规划器调用 ``review_attempt``，记录证据、实际效果、失败解释和下一轮改进；完成复盘后才能调用 ``reset()``，再次恢复到同一帧。默认情况下，任务原生成功后结束探索，局部抓取是否修好单独记录。

加入 ``--sim-post-success-steps 200`` 后，规划器须在成功后调用 ``continue_after_success``\，让 VLA 最多继续执行 200 个控制步，再复盘。结果保留首次成功帧，同时记录实际续跑步数；跌倒、执行异常或达到任务步数上限会提前停止。

加入 ``--sim-optimize-success`` 后，成功后仍可在原有尝试额度内探索更短的修复方案。这两个选项默认关闭。

``--sim-max-episodes`` 必须覆盖全部修复次数，并为每个规划器会话额外保留一次仿真初始化。初始化不计入修复尝试。仿真超时按每个仿真进程的实际耗时计算，包含启动和规划器思考时间。异常仍计入当前尝试，不额外补次数。

工具报错后，读取 ``next_action``。``adjust_current_attempt`` 表示本次调用未执行动作，规划器可以修改参数，在当前尝试中继续。``review_then_reset`` 允许继续观测和计算，但必须先调用 ``review_attempt``，再调用 ``reset()`` 开始下一轮尝试，编号随之递增。

恢复失败、执行状态不明、记录失败或仿真不可用都会停止执行。中断的运行不会自动重启。IK 正常返回但未收敛时，规划器可以在当前尝试中调整目标后继续求解。

默认的 ``--sim-repair-objective first_grasp`` 要求先通过 ``verify_grasp``，才能调用 ``groot_act``。``verify_grasp`` 按执行顺序合并单段动作与 ``move_root`` 的多段记录，拒绝缺帧、重复或不连续的证据。随后检查右手连续轨迹：只闭手一次，最后 40 帧物体持续抬高至少 3 厘米，相对手部位置保持稳定。

身体稳定性检查最近 40 个控制步（0.8 秒）：根部倾斜不超过 10°，相对闭手前位置的位移不超过 3 厘米，速度不超过 0.08 m/s。更早的短暂波动保留记录，最近窗口稳定后即可交接；闭手后曾跌倒仍会阻止交接。

若仅身体稳定性未通过，可在当前尝试中稳定身体后重新检查。

规划器还需提供当前帧图像及抓持判断。轨迹检查结果、视觉判断和任务原生成功分别记录。其他类别可以选择 ``--sim-repair-objective task``，由规划器判断局部修正是否完成。

查看 ``exploration.json``、``attempts/attempt_NNN_failed.json`` 或 ``attempt_NNN_success.json``，同名 Markdown 报告，以及每次的指令记录。失败调用保留异常原因、已执行步数、当前状态和下一步操作；Markdown 报告包含工具异常一节。指令创建动作目录后发生异常，还会保存 ``error.json``。后续尝试继续执行时，前一次的执行错误记录仍会保留。

工作笔记保存在记忆目录的 ``_internal/inbox/<run-tag>/wip/notes.md``。规划器将可复用经验写成草稿，运行结束后由原生记忆合并流程发布有效草稿；使用 ``--no-auto-merge-memory`` 可仅保留草稿。探索默认使用 G1 的持久记忆目录，也可通过 ``--memory-dir`` 指定。

成功且已复盘的尝试会导出审计记录和实际执行的指令序列；换场景后需重新计算目标。记忆格式见 :doc:`../guides/memory`。

根据仿真状态组合动作
~~~~~~~~~~~~~~~~~~~~

调用 ``get_scene_state(name_filter="table")``，读取物体、篮子、手腕和机器人根部的实时位姿及匹配几何。用 ``prim_path`` 精确指定 USD 根节点及其有界几何后代；名称筛选可能匹配多个对象。使用包围盒前，检查 ``query.ambiguous_name``、``matched_count`` 和 ``truncated``。

动态几何会标明实际刚体路径，将局部包围盒按 ``control_frame`` 同帧的物理位姿变换到世界坐标，保留旋转、缩放和网格变换。没有实时刚体映射就保留未知。包围盒覆盖的是模型几何，不能认证接触、碰撞余量或完整运动扫掠。结合当前图像与真实障碍物（包括另一只手），判断单段动作是否有足够间隙；每段结束后检查实测运动。

查询右手可调用 ``get_scene_state(name_filter="right", max_results=100)``。 ``robot_links`` 返回 ``state.steps`` 同帧的物理原点，位置采用世界坐标，单位为米，朝向为 wxyz 四元数。查询不推进仿真；定位指尖表面和抓取中心仍需局部标定偏移。

已有稳定抓持时，调用 ``plan_held_object_motion``，传入 ``arm``、以米为单位的世界坐标目标 ``object_goal`` 和目标腕部朝向 ``quat_wxyz``。工具测量物体在腕部坐标系中的偏移，再计算旋转后的手腕目标。每段后重新测量物体进展和旋转，再算下一段目标。向 ``reach_eef`` 传入期望目标，不额外叠加残差补偿。每次参考调用都有 20 步进入混合；反复短调用不能代表稳态跟踪，延长调用也不一定更好。

分别记录期望、指令和实际腕姿，以及任务阶段验收结果。 ``verify_grasp(mode="first_closure")`` 检查首次抓取；``mode="retained_grasp"`` 要求恢复点已闭手、没有重新抓取，并满足连续 40 帧、相对位移不超过 15 mm、相对旋转不超过 10 度及原有身体稳定性限制。提供当前图像证据和 ``clearance_observation``。已验证的功能性交接不能仅因 ``target_reached=false`` 被否决；腕姿误差小也不能证明抓住。不得让 VLA 重新抓取来掩盖失败的介入。

``find_intervention_experience`` 支持已封存的 RSI ``rounds/rNN/slots`` 布局，必须指定 ``before_round``，排除该轮、后续轮次和未提交结果。用 ``source_sha256`` 与 ``anchor_frame`` 匹配准确来源；``historical=True`` 只标记历史证据，不改变截止规则。历史阶段经验不能认证新的动作坐标。

``plan_grasp_approach`` 计算“竖直调整 → 水平接近 → 调整腕部朝向 → 下降”的候选路径。输入包括物体局部坐标中的抓取点、腕部坐标中的抓取中心偏移，以及目标腕部世界朝向；偏移需要来自几何或已验证的参考抓持。工具依据当前物体位姿计算手腕目标，将动作分段，并返回各路点的 IK 结果。显式指定 ``transit_z``，可以先降低抬得过高的手，再水平移动；高度需要结合桌面和整只手的间隙选择。

执行候选路径前，先按 `Pink 末端移动`_ 安装所需依赖。路径计算不执行动作。规划器选择一个路点，调用 ``move_eef_to``，检查实际到位和稳定性，再决定继续、调整或重新计算。IK 收敛不能证明路径无碰撞或一定抓住。短程站位调整见 `调整机器人站位`_。转腰动作保持双手的开合指令；执行后仍需检查抓持情况和身体稳定性。

调整机器人站位
~~~~~~~~~~~~~~

参考模式的行走需要在 SONIC 资源目录中放置匹配的 ``planner_sonic.onnx``。步态规划器根据实测根部误差生成腿部和根部的运动参考，SONIC 以 50 Hz 跟踪，增益和历史状态保持连续。

向前调整 10 cm 时，调用 ``move_root``，设置 ``offset_xy=[0.1, 0.0]``、``frame="body"`` 和 ``upper_body="hold"``。身体坐标以调用开始时的朝向为准；``frame="world"`` 使用世界 XY 坐标。``yaw_deg`` 指定相对转角。工具只支持平面位移。

``hold`` 在参考中保持起始实测双臂角度，腰部随步态调整；``natural`` 使用规划器生成的上身动作。两种模式都保持手部开合指令，实际关节角和世界坐标中的手部位置仍可能变化。

检查结果中的根部最大倾角、最大水平速度和最低高度。\ ``max_speed`` 限制请求速度，实测速度仍可能超过该值。显式使用 legacy 模式时，需要通过 ``--sim-walk-assets`` 配置包含 ``g1_gear_wbc.yaml`` 和 ``policy/GR00T-WholeBodyControl-{Walk,Balance}.onnx`` 的目录。

每次调用最多移动 0.5 m、转向 30°，执行 100–600 个控制步；参考模式的 ``max_speed`` 范围为 0.1–0.2 m/s，legacy 模式为 0.05–0.2 m/s。参考模式用有效规划速度短步推进，进入到位区域后切换站立。位置误差不超过 2 cm、转角误差不超过 3°，水平速度不超过 0.04 m/s、偏航角速度不超过 0.08 rad/s，并持续稳定 20 帧，才算到位。最后 60 步用于减速。规划下一步前检查 ``target_reached``、``stop_reason``、实际位移和录像记录。到位结果与任务原生成功分别统计。

工具没有避障规划和接触保证，需要留出通畅的行走空间。倾角、根部高度下降或速度超过限值后，仿真停止推进并返回停止原因。应在 Isaac 中验证计划使用的姿态模式和位移，再判断能否稳定行走并保持抓持。

保存成功修复配对数据
--------------------

SFT 配对导出默认关闭。在开启分析记录和参考控制的 Task 1 Explore 命令中加入 ``--sim-paired-sft-dir /absolute/path/to/paired-successes``，即可启用采集。默认以 Zero-HLM 根目录下的 ``data/task1`` 为格式模板，也可用 ``--sim-sft-template`` 指定原训练集的其他副本。仿真 Python 需要 PyArrow，系统需有支持 H.264 编码的 ``ffmpeg`` 和 ``ffprobe``。

每次任务原生成功后，导出独立的 LeRobot v2.1 数据集，包含 50 Hz 的 Parquet 数据、同步的 640×480 H.264 第一视角视频、34 维状态和 66 维动作。恢复校验通过后开始采集，每行观测与随后执行的动作配对。

恢复重放的帧不纳入训练片段，配置的成功后续跑仍保留在片段中。失败尝试清理临时训练数据。短于原训练配置 40 步动作窗口的片段仍会保存，但标记为 ``training_ready=false``。

``pair.json`` 保存原始失败 rollout 的路径、轨迹与录像哈希、恢复帧，以及成功片段的控制阶段、原控制步范围、模板哈希和导出校验结果。原失败文件保留在原处。后续运行不传采集参数即关闭训练记录，规划器不能用动作工具自行启用。

根据实测误差调整动作
--------------------

在有净空的空间中，用 ``reach_eef`` 指定希望腕部实际到达的姿态。工具根据相近姿态的历史响应估计小幅指令偏移，执行一段参考动作，再用实测误差调整下一段指令。整个过程保持实际目标不变，并受总步数限制。报告分别记录实际目标、每段发送的指令、最终误差和停止原因。

``reach_root`` 根据实测误差调整机器人根部在水平面内的位置。身体坐标偏移按起始朝向转为世界目标，后续修正仍朝向同一目标。两个工具都使用参考控制，并限制补偿幅度；达到目标、失稳、停滞、任务终止或步数耗尽均会结束。使用前确认补偿动作范围内有足够净空。靠近物体或接触区域时，先执行一段 ``move_eef_to``，重新观察几何关系后再继续。
