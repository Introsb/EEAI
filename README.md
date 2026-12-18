# 智能仓储物流分拣系统（Smart Sorting）

> 基于大模型语义交互与视觉手势协同的智能仓储物流分拣系统
> 硬件：AiBox（Jetson Orin Nano）+ 实验箱 + 机械臂 + 传送带

## 1. 功能

| 模块 | 说明 | 状态 |
|---|---|---|
| 视觉分拣 | PicoDet 定位 + HSV/模型标签融合判色 + IoU 跟踪，四色（红/黄/蓝/紫） | ✅ 检测召回 100%，颜色 98% |
| 机械臂控制 | 复用实验箱 `lib/uart.py`，抓取→放置动作组，忙闲互锁、超时保护 | ✅ 已实现（dry-run 验证） |
| 语音交互 | 百度 ASR/TTS（复用实验16）+ DeepSeek 意图解析 + 本地关键词兜底 | ✅ 已实现（DeepSeek 当前 Key 401，走本地兜底） |
| 手势交互 | 数字 1 / OK 三分类接口 + 多帧投票（按要求暂不训练模型，无模型时自动关闭） | ⏸️ 接口预留 |
| Panel | 1920×1080 实时面板：画面、四色计数、状态、语音、手势、日志 | ✅ 已实现 |
| 网页控制台 | 看实时画面、查状态、下发指令（标准库实现，无额外依赖） | ✅ 已实现（`--web` 启动） |
| 任务状态机 | IDLE/RUNNING/PAUSED/ERROR，统一调度、白名单指令、异常停机 | ✅ 已实现 |

## 2. 架构

```
           ┌──────────── 感知层 ────────────┐
 摄像头 ──►│ PicoDet 检测 → HSV/标签判色 → IoU 跟踪 │──┐
           │ 手势分类（ROI + 多帧投票）              │  │
 麦克风 ──►│ 百度 ASR → DeepSeek/关键词 → 意图       │  │
           └───────────────────────────────────────┘  │
                                                      ▼
                                   ┌──────── 事件总线 EventBus ────────┐
                                   │  cube / gesture / cmd / asr / chat │
                                   └───────────────┬──────────────────┘
                                                   ▼
                                   ┌──────── 任务状态机 SortingMachine ────────┐
                                   │ IDLE ⇄ RUNNING ⇄ PAUSED → ERROR           │
                                   │ 单次模式 / 计数 / 指令白名单 / 互锁        │
                                   └───────────────┬───────────────────────────┘
                                                   ▼
                       ┌────────── 执行层 ──────────┐   ┌──── 反馈层 ────┐
                       │ 传送带 setTransSpeed        │   │ Panel 1920×1080 │
                       │ 机械臂 grapTransA → placeSiteX │   │ TTS 播报        │
                       └────────────────────────────┘   └────────────────┘
```

## 3. 目录

```
smart_sorting/
├── app.py               主程序（数据源、主循环、抓取线程）
├── bus.py               线程安全事件总线
├── config.py            全部参数（路径/颜色/区域/映射）
├── state.py             任务状态机
├── control/arm.py       机械臂/传送带/传感器封装（dry-run 支持）
├── vision/
│   ├── detector.py      PicoDet 推理
│   ├── color.py         HSV 判色 + 融合
│   ├── tracker.py       IoU 多目标跟踪 + KCF 单目标
│   └── gesture.py       手势分类 + 多帧投票
├── voice/
│   ├── llm.py           DeepSeek 意图解析 + 本地兜底
│   └── asr_tts.py       语音服务（复用实验16 的 ASR/TTS）
├── ui/
│   ├── panel.py         1920×1080 面板
│   ├── web.py           网页控制台（HTTP + MJPEG 流，页面在 ui/static/）
│   └── fonts/           面板自带字体（Google Sans Flex + Noto Sans SC，见其中 README）
├── train_gesture.py     手势模型训练脚本
├── tests/
│   ├── test_state.py    状态机单元测试
│   ├── test_panel.py    面板离屏渲染
│   ├── test_web.py      网页控制台接口冒烟测试
│   └── eval_vision.py   检测/颜色精度评估
└── run.sh               启动脚本（注入 root 环境变量）
```

## 4. 运行

```bash
# 板上（必须 root）
sudo -i
cd /root/smart_sorting
./run.sh                    # 实机：摄像头 + 串口 + 语音
./run.sh --dry-run          # 不接硬件，模拟机械臂
./run.sh --source video --path demo.mp4 --dry-run
./run.sh --headless --seconds 20   # 无窗口，截图到 shots/
./run.sh --web              # 同时开网页控制台：http://<板的IP>:8080（端口用 --web-port 改）
```

> 网页控制台没有密码，能开停传送带、请求抓取，只在可信的局域网里开；不加 `--web` 时不会监听任何端口。

> 必须在 root shell 里运行：`/dev/ttyUSB0` 属 `root:dialout`，且 OpenCV 依赖
> root `.bashrc` 里的 `PYTHONPATH=/usr/local/lib/python3.8/site-packages`。
> `sudo python3 app.py` 会因为 sudo 重置环境导致 `cv2` 变成空壳。

## 5. 现场标定

| 参数 | 位置 | 说明 |
|---|---|---|
| `PICK_ZONE` | config.py | 画面中触发抓取的区域（归一化），用 `--show-zone` 可视化 |
| `GESTURE_ROI` | config.py | 手势识别框，手放进去 |
| `COLOR_TO_SITE` | config.py | 颜色 → 仓库动作映射 |
| `CONVEYOR_SPEED` | config.py | 传送带速度（负值朝机械臂） |
| `PICK_COOLDOWN` | config.py | 两次抓取最小间隔 |

## 6. 语音

- 按住**空格**说话，松开自动识别（沿用实验16 的按键录音）。
- 指令：开始 / 暂停 / 继续 / 停止 / 查询数量 / 单次。
- DeepSeek：设置环境变量 `DEEPSEEK_API_KEY` 后启用；没有有效 Key 时自动退回本地关键词。
- 百度 ASR/TTS 的 Key 直接复用 `实验16/speech.py` 里的配置。

## 7. 手势模型

```bash
cd /root/smart_sorting
python3 train_gesture.py --epochs 20     # 输出 models/gesture/
```

手放到 `GESTURE_ROI` 内，保持 4/5 帧即可触发：
- 1 → 单次分拣模式
- OK → 确认/开始

## 8. 测试结果

详见 `docs/测试报告.md`，摘要：

| 项目 | 结果 |
|---|---|
| 状态机单测 | 10/10 通过 |
| 检测召回 / 颜色准确率 | 100% / 98% |
| 单帧推理 | 40 ms（25 fps），首帧预热 11.5 s |
| 端到端 dry-run | 抓取→放置→计数→日志全链路通过 |
| 摄像头实机 | 168 帧 / 15 s，约 11 fps |
| 串口 | 能打开，下位机暂无数据（待确认实验箱电源） |

## 9. 已知限制

- 摄像头当前朝向房间，需要对准传送带；
- 机械臂只有固定动作组（无逆运动学），抓取点需现场标定；
- 下位机未上电时串口无数据（`connect=False`）；
- 颜色在强光下红/橙与黄易混，采用"模型标签为主 + HSV 校验"的融合策略；
- DeepSeek 需要有效 API Key 和网络；
- 3.4 GB 内存同时跑检测 + 手势时余量较小，不建议再叠加大模型。
