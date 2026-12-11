# GSB 双盲对阵 API（Double-Blind Match Evaluation）

纯 Python 标准库实现的双盲模型对阵评测服务，无需第三方依赖。支持 Docker Compose 一键启动。

## 模型

- 登记模型名 `m`；全局正精度参数 `λ > 0`，强度 `θ_m` 与左席偏置 `γ` 相互独立，先验
  `θ_m, γ ~ N(0, 1/λ)`（即精度 λ、方差 1/λ）。
- 左席模型 `i` 胜右席模型 `j` 的概率：
  `P(i 胜 j) = sigmoid(θ_i − θ_j + γ)`。
- 每场对局带正权 `w`（默认 1）；批量录入的胜场数按加权伯努利单元聚合。
- 由负对数后验的 MAP（带 Armijo 回溯的 Newton）求 `θ、γ`，在 MAP 处取负对数后验
  Hessian（含 λ 先验项）并求逆作为高斯协方差：
  - `γ = 0` 去偏胜率 `p̂(i,j) = sigmoid(θ_i − θ_j)`；
  - 分差标准差 `σ(i,j) = sqrt(Σ_ii + Σ_jj − 2Σ_ij)`（θ_i−θ_j 的后验标准差）。
- 派单时选 `σ` 最大的无序对；并列时取名字字典序更小的一对。种子经 SHA-256 混合
  确定性决定左右席位与 A/B 匿名标签（2000 个种子左席率 0.5 ± 0.03）。

## 启动

```bash
docker compose up --build        # 监听宿主 8000；容器内另监听 8080/5000
curl http://127.0.0.1:8000/health
```

或直接运行（Python 3.11，仅标准库）：

```bash
python3 -I server.py             # PORT=8000 EXTRA_PORTS=8080,5000
```

自检（题面基准场景，需要服务已在 8000 运行）：

```bash
python3 selftest.py              # 或 BASE_URL=http://host:8000 python3 selftest.py
```

## HTTP 接口（主契约；同时提供大量同义路径与字段别名）

所有请求/响应均为 JSON。错误返回 `{"ok":false,"error":<code>,"message":...}`，
冲突为 `409`，非法输入为 `400`，未找到为 `404`；任何拒收都不改变原状态。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| POST | `/api/models` | 登记模型：`{"names":["a","b","c"]}` 或 `{"name":"a"}`；可带 `"lambda":1` |
| GET | `/api/models` | 已登记模型 |
| PUT/POST | `/api/config` | 设 λ：`{"lambda":1}`（别名 `lam`/`precision`）；必须为正有限数 |
| GET | `/api/config` | 当前 λ |
| POST | `/api/import` | 按轮导入：`{"round":"r1","matches":[...]}` |
| POST | `/api/rounds/{round}/matches` | 路径指定轮号导入 |
| POST | `/api/import` 的 `{"rounds":[{...},{...}]}` | 多轮原子批量导入 |
| POST | `/api/withdraw` | 撤回整轮：`{"round":"r2"}`（零漂移：从剩余轮次重建聚合） |
| DELETE | `/api/rounds/{round}` | 同上 |
| GET | `/api/estimate` | 全量后验：`theta`、`gamma`、`win_rates`、`pairs`（含 `win_rate`/`std`）、`covariance`、`hessian`、`max_std_pair` |
| GET | `/api/pairs?left=a&right=c`（或 `pair=a,c`） | 单对指标 |
| POST | `/api/blind/orders` | 派盲单：可选 `{"seed":123}`；返回 `ticket_id`/`seed`/`pair`/`left_model`/`right_model`/`left`(标签)/`right`(标签)/`contestants` |
| GET | `/api/blind/orders` | 工单列表 |
| GET | `/api/blind/orders/{id}` | 工单详情 |
| POST | `/api/blind/orders/{id}/reveal` | 揭晓入账：`{"winner":"A"|"B"|"left"|"right"|<模型名>,"round":"r3"}`，权重固定 1 |
| POST | `/api/blind/orders/{id}/void` | 作废：`{"reason":"..."}` |
| POST | `/api/blind/seat` | 仅试算种子席位：`{"seed":s,"pair":["a","c"]}` |
| POST | `/api/reset` | 清空全部状态（测试隔离用；门禁一并清空） |
| POST | `/api/gates` | **绑定序贯门禁**：`{"baseline":"c","candidates":["d","e","f"],"delta":32,"tau":5.84,"gate_id?":"G1"}` |
| GET | `/api/gates` / `/api/gates/{id}` | 门禁列表 / 详情（每候选 `L`、`decision`、`gamma`、轮次、工单） |
| GET | `/api/gates/{id}/status`（`/evaluation`、`/llr`、`/result` 等同义） | 仅取评估视图 |
| POST | `/api/gates/{id}/trials` | 按批写**候选对基线**的正有限权试测：`{"round":"b1","matches":[...]}`，权重默认 1，**不进全局模型** |
| POST | `/api/gates/{id}/rounds/{round}/matches`、`POST /api/gates/{id}/rounds` | 路径/体指定轮号的试测批 |
| POST | `/api/gates/{id}/withdraw` `{"round":"b2"}`、`DELETE /api/gates/{id}/rounds/{round}` | 撤回门禁试测轮（剩余轮重建聚合，零漂移；轮号永久作废） |
| POST | `/api/gates/{id}/dispatch` `{"seed"?}` | 取 `|L|` 最大的待定候选（同值取小名字），派候选↔基线的均分左右盲单 |
| GET | `/api/gates/{id}/orders` | 该门禁工单列表 |
| POST | `/api/gates/{id}/orders/{tid}/reveal` `{"winner":"e","round":"r1"}` | 揭晓：同时入全局轮 `r1` 与门禁台账（w=1） |
| POST | `/api/gates/{id}/orders/{tid}/void` | 作废门禁工单 |

门禁路径另有 `/api/gate`（单数）、`/api/gates/bind|create|new`、
`/api/gates/{id}/batches|import|matches|entries|observations|tests`、
`/api/gates/{id}/rounds/{rid}/withdraw|...`、
`/api/gates/{id}/dispatch|assign|orders|tickets|blind/orders` 等大量同义路径；
原 `/api/blind/orders/{tid}/reveal` 对门禁工单同样自动双写全局与门禁；
原 `/api/import` 与 `/api/blind/orders` 体中带 `gate_id` 时也会路由到门禁。
请求字段兼容 `基线/基准`、`候选/挑战者`、`分差/δ`、`阈值/τ`、`批次/对局/试测`
等中英文别名，以及 `{"candidate":"d","baseline":"c","winner":"d","seat":"left"}`
简写。

别名路径还包括 `/estimate`、`/state`、`/posterior`、`/dispatch`、`/tickets`、
`/orders`、`/matches`、`/register`、`/lambda` 等；请求字段兼容
`left_model/left_name/l/home/左`、`right_model/.../r/away/右`、
`left_wins/lw/左胜`、`right_wins/rw/右胜`、`winner/outcome/result/胜方`、
`count/n/games/times`、`w/weight/权重` 等多种写法；裸列表体配合 `?round=` 也可导入。

### 对局条目写法

```json
{"left":"a","right":"b","left_wins":4}                 // a 居左，左胜 4 场（w=1）
{"left":"b","right":"a","right_wins":4}               // b 居左，右胜 4 场
{"left":"a","right":"c","winner":"left","count":2,"w":1}
{"pair":["a","c"],"winner":"a"}                       // winner 可直接是模型名
```

## 题面基准场景（λ=1，a/b/c）

```bash
curl -s -X POST localhost:8000/api/reset -d '{}' -H 'Content-Type: application/json'
curl -s -X POST localhost:8000/api/models -d '{"names":["a","b","c"],"lambda":1}' -H 'Content-Type: application/json'
curl -s -X POST localhost:8000/api/import -H 'Content-Type: application/json' -d '{
  "round":"r1","matches":[
    {"left":"a","right":"b","left_wins":4},
    {"left":"b","right":"a","left_wins":4},
    {"left":"b","right":"c","left_wins":2}]}'
curl -s -X POST localhost:8000/api/import -H 'Content-Type: application/json' -d '{
  "round":"r2","matches":[{"left":"a","right":"b","left_wins":1e20}]}'
curl -s -X POST localhost:8000/api/withdraw -H 'Content-Type: application/json' -d '{"round":"r2"}'
curl -s localhost:8000/api/estimate | python3 -m json.tool
curl -s -X POST localhost:8000/api/blind/orders -H 'Content-Type: application/json' -d '{"seed":1}'
```

撤回 r2 后（r2 的 1e20 仅在撤回时被精确移除——撤回按剩余轮次重建聚合，杜绝
`4 + 1e20` 浮点吸收后相减的漂移）：

- `sigmoid(θ_a − θ_c) = 0.5801647…` → **0.580165**（误差 2.8e-7 ≤ 1e-5）
- `std(θ_a − θ_c) = 1.1805197…` → **1.180520**（误差 3.4e-7 ≤ 1e-5）
- 三对中 `(a,c)` 分差标准差最大（a-b 0.7754、b-c 1.1190、a-c 1.1805），派单选中 **a,c**。

## 双盲序贯门禁（LLR Gate）

在原双盲对阵之上新增一层**序贯 likelihood-ratio 门禁**，解决“大左偏下似然比失真、
撤轮难退、误判”的问题。原接口与数值契约完全不变。

### 模型与判定

- 绑定时给出：**在册基线** `B`（必须已在 `/api/models` 名册，否则 404）、
  **互异候选**列表、正的超基线去偏分差 `δ > 0`、正阈值 `τ > 0`。
- 门禁试测按批写入，条目仍是原对阵写法（`left/right + 胜方/计数 + w`），
  但每一条必须是“某绑定候选 ↔ 基线”的对局；权重为正有限数（默认 1）。
  **门禁试测只进门禁台账，不进全局 MAP**，因此不会污染全局 `γ`。
- 全局左席偏置 `γ` 取原模型 `/api/estimate` 的 MAP `gamma`；全局为空（无模型/无证据）
  时 `γ = 0`。
- 对每个候选，把其全部**活跃**门禁单元（已撤回轮与已清除的揭晓记录不计）按席位定向后，
  计算 H1（去偏分差恰为 `δ`）对 H0（分差为 0）的加权自然对数似然比 `L`：
  令 `s=+1` 表示候选居左、`s=-1` 居右，`z=1` 表示候选获胜，则单元贡献

  ```
  z=1:  w * ( logsig(δ + sγ) - logsig(sγ) )
  z=0:  w * ( logsig(-δ - sγ) - logsig(-sγ) )
  ```

  `L = Σ 单元贡献`（`math.fsum` 求和，稳定 log-sigmoid，1e±180 尺度不溢出）。
- 判定：`L ≥ τ` → `passed`（放行）；`L ≤ -τ` → `eliminated`（淘汰）；
  其余 → `pending`（待定）。响应同时给出 `decision_zh`（放行/淘汰/待定）、
  `decision_short`（pass/eliminate/pending）与布尔位等别名。
- 派单：在 `pending` 候选中取 `|L|` 最大者，**同值取字典序更小的名字**；
  用原 SHA-256 种子混合机制生成候选↔基线的均分左右盲单与 A/B 标签。
  若没有任何待定候选 → `409 no_dispatchable_candidate`。
- 揭晓（门禁路由或原盲单路由均可）以 `w=1` 同时写入指定全局轮与门禁台账；
  全局轮随后被原 `/api/withdraw`、`DELETE /api/rounds/{r}` 撤回时，
  关联的门禁揭晓单元按轮标签一并清除（从剩余数据重建，绝不浮点相减）。
- 门禁试测轮撤回后从门禁轮次重建聚合，并把轮号放入 `retired_rounds` 永久作废；
  再写同轮号 → 409。任何 400/404/409 拒收都在提交前完成全部解析与校验，**原状态不变**。

### 题面基准场景（λ=1，c/d/e/f，δ=32，τ=5.84）

```bash
curl -s -X POST localhost:8000/api/reset -d '{}' -H 'Content-Type: application/json'
curl -s -X POST localhost:8000/api/models -d '{"names":["c","d","e","f"],"lambda":1}' \
  -H 'Content-Type: application/json'
# 全局 r0：两组双向、左胜 1e3 —— 确立大左偏 γ≈5.8342375
curl -s -X POST localhost:8000/api/import -H 'Content-Type: application/json' -d '{
  "round":"r0","matches":[
    {"left":"d","right":"e","left_wins":1000},
    {"left":"e","right":"d","left_wins":1000}]}'
# 绑门禁：基线 c，候选 d,e,f，δ=32，τ=5.84
GID=$(curl -s -X POST localhost:8000/api/gates -H 'Content-Type: application/json' \
  -d '{"baseline":"c","candidates":["d","e","f"],"delta":32,"tau":5.84}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["gate_id"])')
# 门禁批 b1：(d,c) 右胜 1、(c,e) 右胜 1（门禁台账，不入全局）
curl -s -X POST localhost:8000/api/gates/$GID/trials -H 'Content-Type: application/json' -d '{
  "round":"b1","matches":[
    {"left":"d","right":"c","right_wins":1},
    {"left":"c","right":"e","right_wins":1}]}'
# 门禁批 b2：(c,e) 左胜 1e20，随后撤轮 —— 巨权轮永剔
curl -s -X POST localhost:8000/api/gates/$GID/trials -H 'Content-Type: application/json' -d '{
  "round":"b2","matches":[{"left":"c","right":"e","left_wins":1e20}]}'
curl -s -X POST localhost:8000/api/gates/$GID/withdraw -H 'Content-Type: application/json' \
  -d '{"round":"b2"}'
curl -s localhost:8000/api/gates/$GID | python3 -m json.tool
```

撤回 b2 后（b2 的 1e20 不参与任何 L）：

- `L_d = -31.9970786…` → 题面 **-31.99708**（误差 1.4e-6 ≤ 1e-5），`L_d ≤ -τ` → **淘汰**；
- `L_e = 5.8371589…` → 题面 **5.83716**（误差 1.1e-6 ≤ 1e-5），因 `5.83716 < τ=5.84` → **待定**；
- `L_f = 0`（无试测）→ 待定；派单选中 **e**（`|L_e|` 最大）。

随后：

```bash
TID=$(curl -s -X POST localhost:8000/api/gates/$GID/dispatch -d '{"seed":1}' \
  -H 'Content-Type: application/json' | python3 -c 'import sys,json;print(json.load(sys.stdin)["ticket_id"])')
curl -s -X POST localhost:8000/api/gates/$GID/orders/$TID/reveal \
  -H 'Content-Type: application/json' -d '{"winner":"e","round":"r1"}'   # e 胜，入 r1 与门禁
# -> e 的 L 越过 5.84，decision=passed（放行）；再次 dispatch 选中 f
curl -s -X POST localhost:8000/api/gates/$GID/dispatch -H 'Content-Type: application/json' -d '{}'
curl -s -X POST localhost:8000/api/withdraw -H 'Content-Type: application/json' -d '{"round":"r1"}'
# -> r1 全局轮撤回并联动清除门禁揭晓单元，e 精确回到 L=5.8371589、待定
```

无论盲单把 e 分在左席还是右席，一次 e 胜（w=1）后 `L_e` 都越过 5.84
（较弱的朝向也有 `L_e≈5.84050 > τ`），与题面“派 e 揭胜入 r1 放行、再派 f、撤 r1 待定”一致。

`python3 selftest.py` 现在包含上述全流程、错误码、拆批换序/席位翻转/尺度扫描/撤轮回零漂移，
以及 32 模型 × 400 批 × 400 条（共 16 万）的性能形态。

## 已验证的性质

- 拆批、换序、单场展开：θ 与全部胜率差异 ~1e-16（≤ 1e-9）。
- 席位与胜负同时翻转：θ 与 γ=0 去偏胜率不变（γ 精确反号），差异 ~1e-16。
- `w` 与 `λ` 同乘 `1e-180 … 1e180`（含端点与 16 个扫描因子）：θ/胜率差异 ≤ 2.3e-16。
- 2000 个顺序/随机/字符串/服务端种子的左席率均在 0.483–0.497（要求 0.5 ± 0.03）。
- 32 模型、500 轮、20 万局：派单/估计中位延迟约 90–110 ms，且 2 万→20 万延迟比 1.00
  （聚合单元数由模型对数封顶，与总局数无关）；服务进程峰值 RSS ≈ 48 MiB（≤ 64 MiB）。
- 重复揭晓/重复作废/揭晓已作废工单 → 409 且状态不变；未知工单 → 404；非法胜者 → 400；
  λ≤0 或非法批次 → 400 且原状态保留。
- 门禁基准：`L_d=-31.9970786`、`L_e=5.8371589`，与题面 -31.99708 / 5.83716 差 ≤ 1.4e-6。
- 门禁拆批/换序/单条展开：`L/τ` 差异 `0`；席位与胜负同翻（全局 γ 精确反号、
  候选席位定向同步翻转）后 `L/τ` 差异 ≤ 7e-15（要求 ≤ 1e-9）。
- 权、λ、τ 同乘 `1e-180 … 1e180`（含端点与 9+ 扫描因子）：`L/τ` 最大偏差
  ≤ 7.7e-15（要求 ≤ 1e-9），判定（d 淘汰、e/f 待定）全程不变。
- 撤回 1e20 巨权门禁轮（含 `DELETE` 路由）后与“从未导入该轮”的 L 差异为 `0`
  （要求撤漂移 ≤ 1e-12）；全局 r1 撤回联动清除门禁揭晓后，e 的 L 逐位复原。
- 门禁性能形态：32 模型、400 批、每批 400 条共 **16 万条**试测全部导入约 6 s
  （约 2.3–3.2 万条/s，含 HTTP），单批最大约 223 ms；16 万条后 `GET /api/gates`
  评估约 10–25 ms、派单约 10 ms（L 只依赖按 `(候选,席位,胜负)` 聚合的 ≤ 候选数×4 个单元）；
  干净进程该负载下 VmHWM ≈ 31 MiB（≤ 64 MiB）。
- 门禁错误契约：未知门禁/基线/轮/工单 → 404；基线未在册 → 404；候选不全互异、
  δ/τ 非正有限数、条目不是候选对基线、非法权重/胜者 → 400；门禁 id 冲突、
  轮号已作废、重复揭晓/作废、无待定候选可派 → 409；所有拒收均不改变原状态。

## 实现要点

- 只维护按 `(左模型, 右模型, 胜负)` 聚合的活跃单元（32 模型时至多 ~1984 个），
  MAP/Hessian/求逆复杂度只依赖模型数；每轮另存聚合单元用于整轮零漂移撤回。
- 数值全部使用 float64 稳定 sigmoid、部分主元 Gauss-Jordan 求逆、Armijo 回溯 Newton
  加末端 Newton 抛光；对 1e-180/1e180 尺度与 1e20 极端权值均不溢出、不崩溃。
- 单进程多线程 HTTP 服务（`ThreadingHTTPServer`），状态由可重入锁保护；
  同一进程在 8000（主）、8080、5000 三个端口提供相同接口。
- 门禁台账同样只维护按 `(门禁, 候选, 席位方向 s, 候选胜负 z)` 聚合的活跃单元
  （每候选至多 4 个），批写时先全量解析校验再提交；撤轮按剩余轮次重建，
  与全局撤回共用零漂移策略；L 用 `math.fsum` 与稳定 log-sigmoid 计算，
  对 1e-180/1e180 尺度、1e20 极端权值均不溢出、不漂移。
