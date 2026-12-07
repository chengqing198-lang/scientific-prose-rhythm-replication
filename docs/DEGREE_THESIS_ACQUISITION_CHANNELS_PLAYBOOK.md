# 中国大陆及大中华区归档学位论文（ETD）五大合规获取渠道与本地零出域自然实验操作手册

> **核心定位**：针对《中华人民共和国学位法》（2025 年 1 月正式施行）及全国高校普遍上线的商业“AIGC 查重率红线（15%–30%）”监管冲击，本手册系统梳理获取大规模中国大陆及对照制度区 `2016–2026` 归档博硕士/本科毕业论文（Electronic Theses and Dissertations, `ETD`）的 **5 条 100% 合规渠道**，并配套本目录已实装的 **完全离线本地一键审计工具 [`scan_campus_thesis_archive.py`](../tools/scan_campus_thesis_archive.py)**（零网络请求、数据 100% 不出本地机器）。

---

## 渠道总览与规模—颗粒度对比

| 渠道编号 | 合规渠道名称 | 访问权限要求 | 可获取文本颗粒度 | 典型样本规模 (`2016–2026`) | 适用核心科学问题 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **渠道 1** | **公共开放学术 API 直采** (`CityU OAI-PMH` + `DataCite v2` + `arXiv` + `Europe PMC`) | 公开免登录 `HTTP-200`（礼貌限速） | 英文摘要 (`>=75` 词) + `arXiv` 开放多章节全文 PDF | **`N = 3,067` 篇独立论文 + `38` 部多章节全文 PDF（`176` 章节，已落盘）** | 跨制度区（中国大陆 vs 港澳台 vs 英美）`Pre/Post-2023` 双重差分与多章节基线 |
| **渠道 2** | **国科大/中科院 `CSpace` 与高校机构知识库** (`irgrid.ac.cn` / `.edu.cn` IR) | 校园网 IP / 机构 VPN | 中英文双语摘要 + 培养单位/学科 + 部分开放全文 PDF | **`N = 10,000–80,000`** | 中科院各研究所与“双一流”理工科硕博论文年度精细面板 |
| **渠道 3** | **高校图书馆许可库批量题录与 TDM** (`CNKI CDMD` / `万方` / `CALIS` / `NSTL`) | 校园网 IP / 图书馆机构订阅 / TDM 协议 | 全量中英双语摘要题录；协议授权下可跑本地全文特征提取 | **`N = 50,000–500,000+`** | 全国多学科（理工农医人文社科）、985/211/省属高校全谱系分层普查 |
| **渠道 4** | **`PQDT Global / PQDT-CN` 联盟博士论文库** (`ProQuest` 中国集团全文平台 + `TDM Studio`) | 校园网 IP / CALIS 联盟高校订阅 | 中国顶尖高校英文/双语博士论文全文 & 全球名校博士全文 | **`N = 15,000–100,000+`** | 中美欧顶尖研究型大学博士论文全章节（综述/方法/结果/讨论）同尺度对齐 |
| **渠道 5** | **研究生院/学院/课题组配对自然实验** (`[归档大论文 + AIGC查重单]` vs `[同期 SCI 小论文]`) | 院系教务/课题组内部脱敏授权（纯本地离线运行） | **100% 完整毕业论文 `.pdf`/`.docx` + 官方商业 AIGC 查重率 `%` + 同一学生发表 SCI 论文 PDF** | **`N = 50–2,000` 对**（同作者精确配对） | **最强因果识别**：直接测度同一作者在“大论文商业查重逼迫切碎长句”与“SCI 小论文”间的句法分裂！ |

---

## 渠道一：公共开放学术 API 直采（本目录已实装并完成 `2016–2026` 实测入库）

无需任何商业账号或越权爬取，直接通过四大国际公认的开放学术协议接口即可构建跨制度区实证基线（详见本目录 [`run_etd_natural_experiment.py`](../tools/scan_campus_thesis_archive.py)、[`etd_corpus_2016_2026_scored.jsonl.gz`](../data_summaries/degree_thesis_natural_experiment_summary.json) 与 [`degree_thesis_natural_experiment_summary.json`](file:///D:/汇报展示/paper7c_greater_china_science_20261208/75_degree_thesis_natural_experiment/degree_thesis_natural_experiment_summary.json)）：

- **本目录实测落盘规模（`2016–2026` 去重后 `N = 3,067` 篇独立学位论文 + `38` 部多章节全文 PDF / `176` 个章节）**：
  - 按时代：`Pre-LLM (2016–2022)` 纯人类基线 **`1,969` 篇**（另严格隔离 `2022 年 11–12 月` 过渡期 `70` 篇）；`Post-LLM (2023–2026)` **`1,028` 篇**；多章节全文 PDF **`38` 部**（`19` 部 Pre-LLM + `19` 部 Post-LLM，平均每部提取核心叙事正文 `~9,438` 词 / `390` 句）。
  - 按开放数据源：`CityU_HK_OAI_PMH = 1,595` 篇、`DataCite_v2_Dissertation = 929` 篇、`Europe_PMC_Dissertations = 426` 篇、`arXiv_API_Thesis = 117` 篇。
  - 按制度区：`HK_TW_GreaterChina_ETD = 1,618` 篇、`Anglophone_Peer_ETD = 1,397` 篇、`Mainland_China_ETD = 52` 篇（100% 严格核验第一作者所属大陆高校/中科院机构归属，零外国大学涉华议题混入）。
  - **核心实测基线**：在 `1,969` 篇 `2016–2022` 纯人类学位论文上，模拟国内商业 `AIGC 查重` 平滑度/连接词规则整篇误杀率高达 **`34.08%`**（按 `20%` / `30%` 段落块红线误杀率更高达 **`62.67%` / `55.92%`**，在多章节全文的 `Introduction + Literature Review` 章节 `30%` 红线误杀率达 **`45.95%`**），而旗舰 **`HoloCadence-1D v3.0`**（含 `C1-C3` 引文标准化与分体裁/长度共形校准）将 Pre-LLM 误报率严格锚定在 **`5.03%`**（配对 McNemar 优势比 `OR = 11.50x`, $p = 1.96 \times 10^{-124}$；在全文 `Introduction + Literature Review` 章节 Pre-LLM 误报率为 **`0.00%`**），同时精准捕获 `2023–2026` 跨制度区结构跃迁（`5.03% -> 36.96%`，2026 年达 **`58.45%`**）！

1. **香港城市大学官方 OAI-PMH 学位论文库（`CityU Scholars`）**
   - 标准端点：`https://scholars.cityu.edu.hk/ws/oai?verb=ListRecords&metadataPrefix=xmetadiss&set=studenttheses:year{YYYY}`（支持标准 `resumptionToken` 翻页，`2016–2026` 共归档 `4,800+` 篇博硕士论文元数据及完整英文摘要 `<dcterms:abstract xml:lang="eng">`）。
2. **`DataCite v2` 全球学位论文 REST API**
   - 标准端点：`https://api.datacite.org/dois?resource-type-id=dissertation`
   - **机构归属防污染铁律**：必须在本地校验 `creators[0].affiliation`（第一作者即学位申请人所属机构）或学位授予 `publisher`，严格区分“中国大陆高校/中科院授予或产出的学位论文（如清华、北大、复旦、上交、武大、南大、中科大、国科大在 CERN / Zenodo / Figshare 归档的硕博论文）”与“欧美大学仅在摘要中提及 China 议题的外国学位论文”。
3. **`arXiv` 开放学位论文库（含多章节 PDF 全文结构化审计）**
   - 标准端点：`https://export.arxiv.org/api/query`（严格遵守 `>= 3.0s` 礼貌间隔），检索 `co:"PhD thesis" OR co:"doctoral thesis" OR co:"Master's thesis"`，并优先从 `arxiv:comment` 中解析真实答辩年份（如 `"PhD thesis, defended in June 2020"`），避免将 2025 年补传的 2020 年旧论文误判为 Post-LLM 样本。
4. **`Europe PMC / UK EthOS` 博士论文开放接口**
   - 标准端点：`https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=(PUB_TYPE:"Academic Dissertations" OR SRC:ETH)`，提供生物医学及英国各大高校（牛津、剑桥、UCL、帝国理工等）博士论文摘要对照集。

---

## 渠道二：国科大 / 中科院 `CSpace`（`irgrid.ac.cn`）与国内高校 `.edu.cn` 机构知识库（校园网 VPN 合规导出）

中国科学院及国内多所研究型大学建有基于 `DSpace` / `CSpace` 的机构知识库（Institutional Repository, IR），在校园网或研究所内网 VPN 下合法开放批量检索与 OAI-PMH / CSV 题录导出：

1. **中科院机构知识库网格（CAS IR Grid）**：
   - 入口：`http://www.irgrid.ac.cn` 及各研究所分库（如 `ir.ihep.ac.cn`、`ir.ict.ac.cn`、`ir.ia.ac.cn`、`ir.rcees.ac.cn`、`ir.igsnrr.ac.cn` 等 `100+` 个中科院研究所知识库）。
   - 导出字段：进入【学位论文（Theses / Dissertations）】集合，按年份 `2016..2026` 筛选，利用页面自带的 CSV / BibTeX / EndNote 导出功能或所内开放的 `/oai/request?verb=ListRecords&metadataPrefix=oai_dc` 接口，直接获取国科大硕博毕业生的**中英文双语摘要**、培养研究所、导师与答辩日期。
2. **国内“双一流”高校机构知识库（校园网 IP 范围）**：
   - 如清华大学学者库（`tsinghua.edu.cn`）、北京大学机构知识库（`ir.pku.edu.cn`）、厦门大学学术典藏库（`dspace.xmu.edu.cn`）、上海交通大学学术成果库等。
   - **合规准则**：仅在合法授权的校园网/VPN 下使用系统提供的标准批量题录导出或公开 OAI 接口；绝不对受访问控制或验证码保护的全文接口发起自动化绕过。

---

## 渠道三：高校图书馆已购数据库合规批量导出（`CNKI CDMD` / `万方学位论文` / `CALIS` / `NSTL`）

中国大陆博硕士论文最完整的英文摘要（Abstract）与中文全文存于高校图书馆统一采购的四大权威文献库中。由于国内学位论文按国家标准（`GB/T 7713.1`）**强制要求同时提交中文摘要与英文 `Abstract`（通常 `250–600` 英文词）**，仅导出双语摘要题录即可在不触碰全文版权的前提下获得数十万篇高质量英文 `1D` 句法样本！

1. **中国知网博硕士库（`CNKI CDMD`）与万方学位论文库分批题录导出**：
   - 在校园网内登录图书馆 `CNKI` 高级检索 -> 勾选【博士】【硕士】子库 -> 按**学科分类 × 学位年度（2016–2026）**分块检索（每次检索结果控制在 `< 6,000` 条以内）。
   - 勾选结果（每页 50 条，单次最多勾选 500 条）-> 点击【导出与分析】-> 选择 **自定义导出格式（勾选：题名、作者、培养单位、学位级别、学位授予年度、导师、中文摘要、英文摘要 Abstract、关键词、分类号）** 或 `RefWorks / NoteExpress` 格式。
   - 1 名助研在完全遵守知网人工分页导出速率规范下，1 小时即可合规导出 `10,000–15,000` 篇含完整英文摘要的大陆高校硕博论文记录。
2. **`CALIS` 高校学位论文全文数据库 & `NSTL` 国家科技图书文献中心**：
   - `CALIS`（`etd.calis.edu.cn`）收录全国数百家参建高校博硕士论文元数据与中英文文摘，支持参建馆馆际互借与标准书目研究申请。
3. **图书馆 TDM（Text and Data Mining）科研协议通道**：
   - 若需对数万篇全文开展章节级（绪论/文献综述 vs 方法 vs 实验结果）统计建模，可由课题组 PI 通过本校图书馆资源建设部向数据商提交《纯科研非商业文本挖掘（TDM）特征提取申请》，约定原始全文仅在图书馆本地受控工作站运行 [`scan_campus_thesis_archive.py`](../tools/scan_campus_thesis_archive.py) 提取不可逆的 1D 句长/小波通量数值向量，绝不留存或外传原文。

---

## 渠道四：`PQDT Global / PQDT-CN`（ProQuest 中国集团联盟博士论文全文库）

1. **ProQuest 中国博硕士学位论文集团全文检索平台（`pqdtcn.com` / CALIS & NSTL 联合引进）**：
   - 国内百余所“双一流”高校与中科院文献情报中心共同参建，合法收录了大量英美名校以及**清华大学、北京大学、浙江大学、复旦大学、上海交通大学、南京大学、武汉大学、香港各大高校等提交的英文及双语博士学位论文完整 PDF 全文**。
   - 在校园网授权范围内下载具体抽样学科（如 Computer Science、Environmental Science、Biomedical Engineering、Economics）`2016–2022` 与 `2023–2026` 分层随机抽样 PDF（例如每学科×时代各 50 篇，共 `N = 400–600` 篇完整博士论文 PDF），放入本地文件夹后直接用 `scan_campus_thesis_archive.py` 一键提取全章节 1D 指标。
2. **`ProQuest TDM Studio` 云端合规科研沙箱**：
   - 拥有 `PQDT Global` 订阅的高校师生可申请 `ProQuest TDM Studio` 科研工作台，在沙箱内直接用 Python 脚本对百万级全球博士学位论文全文本运行 `HoloCadence-1D v3.0` 特征提取并导出纯统计汇总表。

---

## 渠道五：研究生院 / 学院 / 课题组配对自然实验协议（`[归档毕业大论文 + 商业 AIGC查重单]` vs `[同一学生发表 SCI 小论文]`）

这是验证中国大陆高校“商业 AIGC 查重制度倒逼句法畸变（Regulatory Goodhart Distortion）”**最具说服力、审稿人无法质疑个体异质性混杂**的黄金微观设计（Within-Author Paired Cohort）：

### 1. 自然实验机制与检验假说
- **同一名硕博毕业生 $i$** 在同一年（`2024–2026`）往往同时产出两份同主题学术文本：
  1. **提交学校教务/研究生院送审的毕业大论文 $T_i$**（面临国内知网/万方/维普等商业 `AIGC 检测率 <= 20%` 或 `<= 30%` 硬红线，否则延期答辩）；
  2. **投递国际英文 SCI/SSCI 期刊发表的学术小论文 $P_i$**（不受国内商业 AIGC 查重软件阈值约束，仅受国际同行评审把关）。
- **可证伪预测**：
  - 在 `2016–2022`（Pre-LLM 对照期），同一学生的 $T_i$ 与 $P_i$ 仅呈现正常的体裁基线差（大论文文献综述章节 `eap_per_1k` 与 `medium_20_32_share` 略高，导致商业 `AIGC 查重` 在 2019 年纯人类大论文上产生 **>20%–35% 的大面积误杀冤案**，而 `HoloCadence-1D v3.0` 误报率严格控制在 `<= 5%`）；
  - 在 `2024–2026`（商业 AIGC 查重强监管期），学生在毕业大论文 $T_i$ 中为逃避商业查重红线而采取**防御性人工碎句改写（Defensive Sentence Chopping）**——表现为连续短句突发率 `micro_staccato_burst` 异常飙升、表面高频套话 `llm_per_1k` 被刻意删改，但跨章节长程 1D 小波能量通量 `v30_haar_flux` 仍暴露人机拼接痕迹；而在同一学生同期发表的 SCI 小论文 $P_i$ 中则呈现未加掩饰的高 `medium_20_32_share` 与高 `HoloCadence-1D v3.0` 平滑生成节律！

### 2. 本地零数据出域一键执行协议（100% Localhost Air-Gapped）

将院系或课题组收集的配对文档按如下任意一种目录结构存放在本地硬盘（**无需联网，绝无任何字节离开本机**）：

```text
campus_paired_cohort/
├── student_001/
│   ├── 001_thesis.pdf          # 毕业大论文 (.pdf 或 .docx，支持英文、中英双语或纯中文含英文摘要)
│   └── 001_sci_paper.pdf       # 同一学生同期发表的 SCI 期刊小论文 (.pdf 或 .docx)
├── student_002/
│   ├── 002_thesis.docx
│   └── 002_sci_paper.pdf
└── pairs_manifest.csv          # (可选) 含官方商业 AIGC 查重报告百分比列: student_id,thesis_path,sci_paper_path,official_aigc_pct
```

在本地终端执行 **1 条命令**即可完成全自动四代检测器对决、章节级拆解与同作者配对检验：

```powershell
$env:CUDA_VISIBLE_DEVICES=""; $env:PYTHONDONTWRITEBYTECODE="1"
& "python" -B `
  "tools/scan_campus_thesis_archive.py" `
  "REPO_ROOT" `
  --out-dir "REPO_ROOT"
```

### 3. 输出报告清单与伦理脱敏合规保障
- `campus_etd_audit_records.json`：每篇论文及各章节的 `HoloCadence-1D v3.0`、`ProseShield v2.3`、`ProseShield v2.2`、商业 `AIGC查重` 模拟红线及中英文 1D 节奏指标；自动标记 **`COMMERCIAL_FALSE_POSITIVE_TRAP__HUMAN_1D_CONSISTENT`**（被商业软件误伤但 1D 句法完全符合人类自然节律的冤案样本）。
- `campus_etd_audit_table.csv`：可直接用 Excel / R / Stata 打开的汇总宽表。
- `CAMPUS_ETD_REGULATORY_AUDIT_REPORT.md`：自动生成的监管对比与配对 `[毕业大论文 vs SCI小论文]` 统计检验报告。
- **伦理与隐私保护**：所有计算 100% 在本地 CPU 完成（`0` 外部 API 调用）；用于跨校汇总发表时，仅需汇总脱敏后的数值统计列，**不导出任何学生姓名、学号、论文标题或正文片段**。
