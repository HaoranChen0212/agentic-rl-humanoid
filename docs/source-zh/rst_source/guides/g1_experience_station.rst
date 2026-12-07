在独立机器上积累 G1 控制经验
============================

用另一台 GPU 机器运行有步数上限的 EEF／转腰实验，把发送指令和实际到达结果存入本地 SQLite 经验库。

准备机器
--------

需要 Linux x86-64、Python 3.11、兼容 Isaac Sim 5.1 的 NVIDIA GPU 和驱动、CUDA Toolkit 12.8、Git、rsync、C++ 编译器、FFmpeg，以及所选 Codex 规划模型的访问权限。GPU 需要同时容纳一个仿真进程和一个策略服务。部署清单采用已在 5090 上运行的软件版本。

仿真环境使用 Isaac Sim 5.1.0.0、IsaacLab 0.54.2 和 Torch 2.7.0+cu128；策略环境使用 Torch 2.7.1+cu128。两个环境独立安装。依赖清单记录实际部署版本，安装脚本按完整清单安装，不重新解析依赖，再安装固定版本的本地源码包。首次启动仿真前，按厂商要求接受 Isaac Sim 许可条款。

选择工作目录并拉取独立分支：

.. code-block:: bash

   mkdir -p ~/g1-experience
   cd ~/g1-experience
   git clone --branch eef-experience-station \
     https://github.com/HaoranChen0212/agentic-rl-humanoid.git RPent
   bash RPent/deployment/g1-experience/setup.sh sources "$PWD"

源码准备脚本固定 Zero-HLM 和 IsaacLab 版本，并应用现有部署中的相机、CUDA 头文件和依赖补丁。已有仓库版本不符时，脚本会报错并保留原目录。

传输资源
--------

外部资源从单独准备的传输目录复制。把 ``EEF_SOURCE`` 设为源机器的 SSH 地址和传输目录，格式为 ``user@host:/absolute/path``，然后在上述工作目录运行：

.. code-block:: bash

   rsync -aL --partial --info=progress2 "${EEF_SOURCE:?Set EEF_SOURCE}/" "$PWD/"
   python3 RPent/deployment/g1-experience/verify_assets.py "$PWD"

传输包共有 304 个文件，总计 8,743,781,746 字节，约 8.14 GiB，包含：

* Task1 资源、SONIC 模型、Task1 checkpoint，以及共用场景清单要求的全部文件，其中包括 Task3 场景。
* GR00T-WholeBodyControl 的 G1 URDF／网格、行走和平衡资源。
* 恢复第 350 帧所需的完整录制记录（共三个文件），以及回放用的 reference seed。
* 37 条旧经验的一致性快照、运行时依赖清单、补丁和 SHA-256 校验清单。

``-L`` 会复制源传输目录中资源链接指向的实际内容。模型和数据文件的许可声明随文件保留。传输包不包含凭据、规划器 trace、视频或整套运行环境。

安装并检查运行环境
------------------

把 ``CUDA_HOME`` 设为本机 CUDA 12.8 的安装目录，然后安装环境并复制配置：

.. code-block:: bash

   bash RPent/deployment/g1-experience/setup.sh envs "$PWD"
   cp RPent/deployment/g1-experience/station.example.json station.json

编辑 ``station.json``：``root`` 和 ``plan`` 相对配置文件所在目录解析，部署路径相对 ``root`` 解析。将 ``codex_bin`` 设为已安装并完成认证的规划器可执行文件路径，将 ``model`` 设为可用模型，再检查配置：

.. code-block:: bash

   source RPent/.venv/bin/activate
   python -m robots.g1_sim.experience_station station.json --prepare-only

准备检查会验证任务和场景清单、必要文件以及恢复记录，不启动 GPU。成功后会返回 ``ready: true``、``gpu_started: false`` 和规划器会话数。

运行一批采样
------------

准备检查通过、规划器认证就绪后，运行一批：

.. code-block:: bash

   python -m robots.g1_sim.experience_station station.json

默认计划包含 12 个位置试验和 6 个转腰试验，每个试验独立恢复到同一帧。EEF 每次固定执行 120 步；每个转腰试验先执行 120 步准备动作，再执行 80 步转腰，最后用 120 步将 EEF 移回世界坐标系中的固定目标。完整一批共 24 次 EEF 调用、6 次转腰调用，干预动作总计 3,360 步，恢复回放另计。规划器先检查净空和恢复结果；遇到跌倒、保护触发、错误或无效目标就停止。

启动器将默认计划拆成 5 个原生规划器会话，每个会话最多 4 个试验，控制对话长度。会话依次执行，共享 ``experience/eef-responses.sqlite3``。每次启动会在 ``experience/runs/`` 下创建独立队列目录，分别保存各会话的记录。启动器会锁住输出根目录，防止同一目录下同时启动另一批。

在队列目录的 ``collection.json`` 中查看本批采样进度。启动下一会话前，启动器核对动作数量、步数和 EEF 目标，并确认样本已保存、恢复成功、进程已清理。采集不完整时，队列停止并返回非零退出码。中断后用独立计划重跑未完成试验，保留原始记录。

规划器正常退出本身不能证明采样完成或原生任务成功。每台新增机器都先检查首批结果，再继续采样。重复运行相同计划可测量结果波动。增加计划中的有效目标可扩大采样覆盖范围。

采集使用 ``compensate_tracking=false``，记录 controller 的直接响应。后续开启补偿的 EEF 调用会自动读取匹配样本。样本记录 EEF 调用前实测的机器人状态，其中包含转腰后的状态变化，不单独训练转腰 controller。SFT 导出关闭，运行记忆保存在本地。

合并经验并验证精度
------------------

传输经验库前，先导出一致性快照；每次导出使用新的文件名：

.. code-block:: bash

   python -m robots.g1_sim.eef_store snapshot \
     experience/eef-responses.sqlite3 experience/export.sqlite3

把快照传到接收机器，再合并到接收端经验库：

.. code-block:: bash

   python -m robots.g1_sim.eef_store merge \
     experience/export.sqlite3 experience/eef-responses.sqlite3

合并会保留 controller 签名、跳过完全相同的记录；相同记录 ID 内容冲突会撤销整次合并。唯一运行目录用于区分各台机器独立采集的样本。controller 签名取决于运行时版本及源码、模型和 checkpoint 内容，不受机器目录变化影响；内容或版本改变后使用独立的兼容性分组。

旧经验快照作为独立档案保留。它采用旧版记录格式，无法合并到采样机经验库，controller 签名也保持原样。采样机的新记录使用新的兼容性分组。

增加样本可能改善已有采样范围内的预测，但不能保证精度单调提升或每条指令都更好。证据不足时，adapter 保留原指令。

Q0／Q1 是保留验证点，采集时不执行。验证前冻结经验库，再用相同的 120 步对比补偿指令和直接指令。

EEF 工具、恢复限制和 adapter 校准规则见 :doc:`../simulators/g1_sim`。
