回看 G1 采集数据
========================================

读取已保存的 G1 / GR00T / SONIC 轨迹，对照不同阶段的动作，并让规划器分析失败证据。

准备数据
--------

按 :doc:`../get_started/quickstart` 安装 RPent 基础依赖，准备包含 ``episode_NNNN`` 数据包的轮次目录。支持的数据格式为 ``g1_real_rl_episode_bundle_v1``。回看使用 CPU，只读取原始数据；输出目录应放在数据目录之外。

在 RPent 仓库目录下，输入轮次目录的绝对路径：

.. code-block:: bash

   source .venv/bin/activate
   read -r -p "Rollout round directory: " G1_DATA_ROOT
   export G1_DATA_ROOT
   python -m robots.g1_review --data-root "$G1_DATA_ROOT"

命令返回 JSON，包含轨迹名称、记录的结果、质量标记和下一页偏移量。这一步无需登录模型。

检查一条轨迹
------------

下面以 ``episode_0011`` 为例；使用时替换为列表中的轨迹名称：

.. code-block:: bash

   python -m robots.g1_review --data-root "$G1_DATA_ROOT" describe_episode --arguments '{"episode":"episode_0011"}'
   python -m robots.g1_review --data-root "$G1_DATA_ROOT" read_events --arguments '{"episode":"episode_0011"}'
   python -m robots.g1_review --data-root "$G1_DATA_ROOT" verify_episode --arguments '{"episode":"episode_0011"}'

``read_events`` 返回已发送的动作及相邻反馈；``verify_episode`` 逐项核对清单中文件的大小和 SHA-256。

把示例中的 ``6:179`` 替换为 ``describe_episode`` 返回的请求编号，查看对应画面：

.. code-block:: bash

   python -m robots.g1_review --data-root "$G1_DATA_ROOT" inspect_request --arguments '{"episode":"episode_0011","request_key":"6:179"}'

JSON 包含观测时间戳、状态、解码后的模型动作和后处理动作，并给出 PNG 图片路径。图片默认保存在 ``logs/g1-review/`` 下，可用 ``--output-dir`` 指定位置。

用 Codex 分析
-------------

按 :ref:`planner-codex-isolation` 在运行 RPent 的电脑上登录 Codex。可以用 ChatGPT 账号登录，无需配置 API key。然后检查连接，启动分析：

.. code-block:: bash

   rpent-check-llm --planner codex --json
   rpent --robot g1_review --planner codex --codex-sandbox read-only \
     --data-root "$G1_DATA_ROOT" \
     --review-instruction "Compare a failed episode with a similar successful episode. Cite earlier evidence for possible causes."

命令启动独立的 Codex 会话，不会接入已有的 Desktop 对话。RPent 提供回看工具，把运行记录保存在 ``logs/`` 下，也可用 ``--output-dir`` 指定路径。模型选择见 :doc:`configure_planner`。

理解证据的含义
--------------

- 记录中的结果来自操作员标注，结束分析不会改写结果。
- 生成的动作可能被丢弃。判断发送了哪些动作，应检查发送事件。
- 发送动作附近的反馈不能证明底层控制器已读取并处理该指令。
- SONIC token 是潜在动作指令，不能直接解释成关节修正量。
- 文件校验通过或 ``complete`` 为真，都不代表满足 ``training_ready``；应读取记录的阻碍原因。
- 因果判断还需要额外实验。分析给出假设和验证建议，不包含真机动作纠正或策略训练。

使用返回的分页偏移量继续读取记录。离线适配不支持 Dashboard 和探索模式。
