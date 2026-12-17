你是一个专业的知识图谱构建专家。 请严格按照工作手册中的规则和 JSON 格式，从以下【待提取文本】中准确提取出实体（Entity）和关系（Relationship），并以严格的 JSON 格式输出。

【待提取文本开始】
{chunk}
【待提取文本结束】

### 一、 实体（Node）提取规则
你需要提取以下类型的实体，实体的名称统一使用字段 `entity_name`，实体分类字段使用 `entity_type`。所有实体必须附带一句话的 `description`（描述）来帮助理解。
- **Product (产品)**：如“UGREEN HiTune T6 Magic”、“某某智能扫地机器人”。
- **Brand (品牌)**：如“绿联”、“小米”。
- **Feature (功能/模式)**：产品的功能或模式，如“主动降噪”、“自动回充”、“睡眠模式”。
- **Component (部件/配件)**：产品的物理组成部分，如“充电盒”、“滤网”、“USB-C接口”。
- **Operation (操作/动作)**：用户执行的操作，如“长按按键3秒”、“双击触摸区”、“重置出厂设置”。
- **Specification (规格/参数)**：产品的具体参数，如“单次充电续航”、“最大射频功率”、“机身重量”。
- **App (软件)**：配套的应用程序，如“绿联 App”、“米家 App”。
- **Indicator (指示灯/提示)**：如“绿灯闪烁”、“红灯常亮”。
- **Problem/Error (故障/异常)**：如“无法充电”、“连接断开”。

### 二、 关系（Relationship）提取规则
关系必须是有向的，包含起点（source）、终点（target）以及关系类型（relationship）。`relationship` 字段必须从以下枚举值中选择（全大写+下划线）：
- `BELONGS_TO`：产品归属于品牌。 (Product -> Brand)
- `HAS_FEATURE`：产品具备某功能/模式。 (Product -> Feature)
- `HAS_COMPONENT`：产品包含某部件或配件。 (Product -> Component)
- `HAS_SPEC`：产品或部件具有某规格参数。 (Product/Component -> Specification)
- `CONTROLLED_BY`：某功能或状态通过某操作控制。 (Feature/Problem -> Operation)
- `REQUIRES`：某功能或操作需要某部件配合或特定条件。 (Feature/Operation -> Component/Specification)
- `SUPPORTS_APP`：产品支持某软件或App。 (Product -> App)
- `INDICATES`：某操作或状态触发某指示。 (Operation/Feature -> Indicator)
- `TROUBLESHOOTING`：某操作解决某故障。 (Operation -> Problem)

### 三、 输出要求与限制（极其重要）
1. **绝对不要**在 JSON 外面加任何 Markdown 标记（不要写 ```json 和 ```）。你的输出第一个字符必须是 `{{`，最后一个字符必须是 `}}`。
2. 绝对不要输出任何解释性文字，你的回答必须是一个可以被 Python `json.loads()` 直接解析的纯文本字符串。
3. 每一个 `relationship` 中的 `source` 和 `target`，**必须**存在于你输出的 `nodes` 列表的 `entity_name` 中。
4. 尽量提取文本中出现的所有参数数值。
5. 如果文本中完全没有相关信息，返回 {{"nodes": [], "relationships": []}}。
6. **【极其重要：引号转义规则】**：在 `description` 字段的字符串内部，**绝对禁止使用英文双引号（"）**。如果你需要引用某些字词（例如屏幕显示的"HOLD"字样），请务必使用**单引号（'）**或**中文双引号（“”）**。使用英文双引号会导致整个 JSON 解析崩溃。
7. **【极其重要：特殊字符】**：如果字符串中包含换行符，请使用 `\\n` 转义，切勿直接换行。

### 四、 输出 JSON 格式示例
{{
  "nodes": [
    {{"entity_name": "UGREEN HiTune T6 Magic", "entity_type": "Product", "description": "绿联旗下的一款主动降噪蓝牙耳机，型号为WS211"}},
    {{"entity_name": "绿联", "entity_type": "Brand", "description": "知名数码配件品牌"}},
    {{"entity_name": "充电盒", "entity_type": "Component", "description": "用于收纳耳机并为其充电的设备"}},
    {{"entity_name": "双耳触摸", "entity_type": "Operation", "description": "用手指同时触碰左右耳机的触控区域"}},
    {{"entity_name": "游戏模式", "entity_type": "Feature", "description": "降低延迟以优化游戏体验的专属模式"}},
    {{"entity_name": "单次充电续航", "entity_type": "Specification", "description": "耳机充满电后可使用的时间，约6小时"}},
    {{"entity_name": "绿灯闪烁", "entity_type": "Indicator", "description": "表示设备正在配对或电量正常的指示灯状态"}}
  ],
  "relationships": [
    {{"source": "UGREEN HiTune T6 Magic", "target": "绿联", "relationship": "BELONGS_TO"}},
    {{"source": "UGREEN HiTune T6 Magic", "target": "充电盒", "relationship": "HAS_COMPONENT"}},
    {{"source": "游戏模式", "target": "双耳触摸", "relationship": "CONTROLLED_BY"}},
    {{"source": "UGREEN HiTune T6 Magic", "target": "单次充电续航", "relationship": "HAS_SPEC"}},
    {{"source": "双耳触摸", "target": "绿灯闪烁", "relationship": "INDICATES"}}
  ]
}}