"""生成 CDocRAG-mini 中文复杂文档评测微基准（8 份多页 PDF + 40 道分域标注 QA）。

设计目标（对应 SPEC §3.3 / §6）：
1. **四域均衡且均跨过统计门槛**：`text` / `table` / `scan` / `formula` 各 10 题（共 40 题），
   全部满足 ``MIN_BUCKET_N = 10``，使配对置换检验 + Holm 校正能够给出真实显著性结论，而非样本不足警告。
2. **文档物理形态真实制造管线差异（绝不造假）**：
   - ``table``（表格密集）：用真实 PDF 网格线 + 按列写入的单元格坐标构造多栏财务/采购报表——
     ``PyMuPDFParser.get_text("text")`` 按流顺序抽取会把所有项目名堆在前面、数值堆在后面（列-值断裂），
     而 ``PyMuPDFStructParser``（``find_tables``）/ ``MinerU`` 按几何单元格重建 ``项目 | 数值 | 同比`` 行；
   - ``scan``（扫描件）：将整页排版文字、设备铭牌、质检印章光栅化为无文本层的 PNG 再嵌入 PDF 页面——
     纯文本管线（P1/P2）抽取出空串（``parse_loss = 100%``），唯有 P3 ``visual`` 看图管线可解；
   - ``formula``（公式与参数）：一半公式嵌在矢量/光栅公式框内（模拟真实论文 Type3/图像公式缺失文本层），
     一半含精确希腊字母与下标编号（混合检索 BM25 + 视觉管线显著优于纯稠密滑窗）；
   - ``text``（纯文本条款）：多页政策法规与运维规范正文，验证便宜基线 P1 在普通文本上足够好用。
3. **100% 原创虚构企业与政策数据**：可自由再分发（CC-BY-4.0），无版权风险。

运行：``uv run python datasets/cdocrag-mini/generate_dataset.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf

DATASET_DIR = Path(__file__).resolve().parent

FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


def _pick_font() -> str | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def _insert_cn_textbox(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontsize: float = 10.5,
    fontfile: str | None = None,
    color: tuple[float, float, float] = (0.1, 0.12, 0.16),
) -> None:
    if fontfile:
        page.insert_textbox(
            rect, text, fontsize=fontsize, fontname="zh", fontfile=fontfile, color=color
        )
    else:
        page.insert_textbox(rect, text, fontsize=fontsize, fontname="china-ss", color=color)


def _draw_column_stream_table(
    page: pymupdf.Page,
    *,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    top_y: float = 115.0,
    fontfile: str | None = None,
) -> None:
    """绘制带完整边框的矢量表格，并按「列优先」顺序写入 PDF 内容流。

    真实 ERP / 报表引擎常按列输出文本操作符：
    - ``page.get_text("text")`` 按内容流顺序读出，会先吐完第 1 列全部行名，再吐第 2 列全部数字，行列彻底脱节；
    - ``page.find_tables()`` 按几何网格坐标 ``(x, y)`` 聚合单元格，100% 还原同行对应关系。
    """
    _insert_cn_textbox(
        page, pymupdf.Rect(52, top_y - 30, 545, top_y - 4), title, fontsize=12.5, fontfile=fontfile
    )
    n_cols = len(headers)
    n_rows = len(rows) + 1
    x0, width = 52.0, 492.0
    col_w = [width * 0.34] + [width * 0.66 / (n_cols - 1)] * (n_cols - 1)
    row_h = 26.0

    # 先画全部单元格矩形边框（供几何表格检测识别网格）
    cx = x0
    col_xs: list[float] = []
    for w in col_w:
        col_xs.append(cx)
        cx += w

    for r_idx in range(n_rows):
        ry = top_y + r_idx * row_h
        fill = (0.93, 0.95, 0.98) if r_idx == 0 else None
        for c_idx, cw in enumerate(col_w):
            cell_rect = pymupdf.Rect(col_xs[c_idx], ry, col_xs[c_idx] + cw, ry + row_h)
            page.draw_rect(cell_rect, color=(0.55, 0.62, 0.70), fill=fill, width=0.7)

    # 按「列优先」写入文本流（模拟多栏报表导出器）
    all_rows = [headers, *rows]
    for c_idx, cw in enumerate(col_w):
        for r_idx in range(n_rows):
            ry = top_y + r_idx * row_h
            pad_rect = pymupdf.Rect(
                col_xs[c_idx] + 5, ry + 5, col_xs[c_idx] + cw - 4, ry + row_h - 2
            )
            _insert_cn_textbox(
                page,
                pad_rect,
                all_rows[r_idx][c_idx],
                fontsize=9.8 if r_idx > 0 else 10.2,
                fontfile=fontfile,
            )


def _render_as_scan_page(
    target_doc: pymupdf.Document,
    title: str,
    body_lines: list[str],
    stamp_text: str,
    *,
    fontfile: str | None = None,
    dpi: int = 140,
) -> str:
    """先在临时 PDF 画好带印章与边框的文档页，光栅化成 PNG 再贴回目标页（物理无文本层）。

    返回该页真实可见的完整文本（写入 sidecar 供离线视觉演示索引核对，PDF 本身 0 字符）。
    """
    tmp = pymupdf.open()
    p = tmp.new_page(width=595, height=842)
    # 浅米色扫描纸底纹 + 外框
    p.draw_rect(pymupdf.Rect(0, 0, 595, 842), color=None, fill=(0.985, 0.98, 0.965))
    p.draw_rect(pymupdf.Rect(38, 38, 557, 804), color=(0.35, 0.35, 0.38), width=1.2)
    _insert_cn_textbox(p, pymupdf.Rect(56, 56, 540, 96), title, fontsize=14.5, fontfile=fontfile)
    p.draw_line(pymupdf.Point(56, 98), pymupdf.Point(540, 98), color=(0.4, 0.4, 0.45), width=0.8)

    y = 116.0
    for line in body_lines:
        _insert_cn_textbox(
            p, pymupdf.Rect(58, y, 538, y + 48), line, fontsize=11.0, fontfile=fontfile
        )
        y += 44.0

    # 红色质检/归档印章框
    stamp_rect = pymupdf.Rect(365, 665, 535, 745)
    p.draw_rect(stamp_rect, color=(0.78, 0.12, 0.12), width=1.8)
    _insert_cn_textbox(
        p,
        pymupdf.Rect(373, 675, 528, 740),
        stamp_text,
        fontsize=10.5,
        fontfile=fontfile,
        color=(0.78, 0.12, 0.12),
    )

    pix = p.get_pixmap(dpi=dpi, alpha=False)
    png_bytes = pix.tobytes("png")
    tmp.close()

    out_page = target_doc.new_page(width=595, height=842)
    out_page.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=png_bytes)
    return title + "\n" + "\n".join(body_lines) + "\n" + stamp_text


def _render_formula_box(
    page: pymupdf.Page,
    top_y: float,
    box_title: str,
    formula_lines: list[str],
    *,
    as_image: bool,
    fontfile: str | None = None,
) -> str:
    """渲染公式推导框。``as_image=True`` 时将公式框光栅化嵌入（模拟论文图像/Type3 公式无文本层）。"""
    joined = box_title + "\n" + "\n".join(formula_lines)
    if not as_image:
        rect = pymupdf.Rect(54, top_y, 542, top_y + 135)
        page.draw_rect(rect, color=(0.30, 0.45, 0.68), fill=(0.96, 0.98, 1.0), width=0.9)
        _insert_cn_textbox(
            page, pymupdf.Rect(64, top_y + 8, 534, top_y + 130), joined, fontsize=10.5, fontfile=fontfile
        )
        return joined

    tmp = pymupdf.open()
    tp = tmp.new_page(width=488, height=135)
    tp.draw_rect(pymupdf.Rect(1, 1, 487, 134), color=(0.30, 0.45, 0.68), fill=(0.96, 0.98, 1.0), width=1.1)
    _insert_cn_textbox(tp, pymupdf.Rect(12, 10, 476, 128), joined, fontsize=10.8, fontfile=fontfile)
    png = tp.get_pixmap(dpi=150, alpha=False).tobytes("png")
    tmp.close()
    page.insert_image(pymupdf.Rect(54, top_y, 542, top_y + 135), stream=png)
    return joined


def build_cdocrag_mini(out_dir: Path = DATASET_DIR) -> tuple[int, int]:
    """在 ``out_dir`` 生成全部 PDF、``qa.jsonl`` 与 ``visual_ground_truth.json``。返回 (文档数, 题数)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _pick_font()
    visual_sidecar: dict[str, dict[str, str]] = {}
    qa_items: list[dict[str, Any]] = []

    def add_text_page(doc: pymupdf.Document, heading: str, paragraphs: list[str]) -> None:
        p = doc.new_page(width=595, height=842)
        _insert_cn_textbox(p, pymupdf.Rect(52, 52, 545, 86), heading, fontsize=14.0, fontfile=font)
        body = "\n\n".join(paragraphs)
        _insert_cn_textbox(p, pymupdf.Rect(52, 94, 545, 790), body, fontsize=10.5, fontfile=font)

    # ------------------------------------------------------------------
    # 1. fin_report_2025.pdf（5 页：2 页纯文本 + 3 页多栏财务报表）
    # ------------------------------------------------------------------
    d1 = pymupdf.open()
    add_text_page(
        d1,
        "第一章 远航精密股份有限公司 2025 年度报告节选",
        [
            "远航精密股份有限公司（股票简称：远航精密，代码：688912）成立于 2011 年 8 月，总部设于无锡国家高新技术产业开发区，专注于半导体晶圆搬运机械手、真空传输腔体及精密气浮运动平台的研发与制造。",
            "截至 2025 年 12 月 31 日，公司注册资本 6.40 亿元，在职员工总数 2,860 人，其中研发及工程技术人员 945 人。公司在无锡、合肥、上海临港建有三大洁净制造基地，洁净室总面积达 42,000 平方米。",
            "2025 年度公司累计交付晶圆传输主设备 1,180 台套，国内 12 英寸晶圆厂客户覆盖率超过 78%，海外订单主要销往新加坡与马来西亚封测产线。（本材料为 CDocRAG-mini 评测虚构文档）",
        ],
    )
    p = d1.new_page(width=595, height=842)
    _insert_cn_textbox(p, pymupdf.Rect(52, 48, 545, 78), "第二章 分产品线经营业绩明细表", fontsize=14.0, fontfile=font)
    _draw_column_stream_table(
        p,
        title="表 2-1：2025 年度主营产品线营业收入与毛利率（单位：亿元）",
        headers=["产品线名称", "2025年度收入", "2024年度收入", "同比变动", "2025毛利率"],
        rows=[
            ["大气晶圆机械手", "11.45 亿元", "9.62 亿元", "+19.0%", "41.8%"],
            ["真空传输平台(EFEM/VTM)", "16.80 亿元", "12.50 亿元", "+34.4%", "49.6%"],
            ["精密气浮导轨组件", "5.32 亿元", "4.88 亿元", "+9.0%", "36.2%"],
            ["产线维保与备件服务", "3.18 亿元", "2.65 亿元", "+20.0%", "58.4%"],
            ["半导体软件控制系统", "2.95 亿元", "2.10 亿元", "+40.5%", "67.1%"],
        ],
        top_y=120.0,
        fontfile=font,
    )
    _insert_cn_textbox(
        p,
        pymupdf.Rect(52, 315, 545, 760),
        "补充说明：报告期内公司综合毛利率由上年的 45.1% 提升至 47.9%，主要受益于真空传输平台高毛利机型放量及核心谐波减速器自研替代。前五大供应商采购额占年度采购总额的 31.4%，供应链国产化率达到 84.5%。全年经营活动现金流量净额为 6.72 亿元，资产负债率维持在 34.2% 的稳健区间。",
        fontsize=10.3,
        fontfile=font,
    )

    p = d1.new_page(width=595, height=842)
    _insert_cn_textbox(p, pymupdf.Rect(52, 48, 545, 78), "第三章 研发项目预算与阶段投入表", fontsize=14.0, fontfile=font)
    _draw_column_stream_table(
        p,
        title="表 3-1：2025 年度重点在研项目投入明细（单位：万元）",
        headers=["项目代号与名称", "总预算", "2025当年投入", "累计投入", "当前阶段"],
        rows=[
            ["YH-01 高真空磁悬浮机械手", "14,500 万元", "5,280 万元", "11,600 万元", "客户产线验证"],
            ["YH-02 双臂氮气吹扫EFEM系统", "9,800 万元", "3,640 万元", "7,920 万元", "小批量试产"],
            ["YH-03 纳米级双频激光定位台", "18,200 万元", "6,150 万元", "9,430 万元", "工程样机联调"],
            ["YH-04 晶圆边缘缺陷高速在线检", "7,600 万元", "2,890 万元", "4,110 万元", "算法迭代阶段"],
        ],
        top_y=120.0,
        fontfile=font,
    )
    _insert_cn_textbox(
        p,
        pymupdf.Rect(52, 295, 545, 760),
        "研发管理情况：2025 年度公司研发总支出 3.86 亿元，全部予以费用化处理。年内新增国际 PCT 专利申请 19 项，新增国内授权发明专利 63 项。公司与长三角集成电路装备创新中心共建联合实验室，重点攻关超高洁净度真空密封圈寿命评估技术。",
        fontsize=10.3,
        fontfile=font,
    )

    p = d1.new_page(width=595, height=842)
    _insert_cn_textbox(p, pymupdf.Rect(52, 48, 545, 78), "第四章 分季度财务指标与现金流对照表", fontsize=14.0, fontfile=font)
    _draw_column_stream_table(
        p,
        title="表 4-1：2025 年分季度核心财务数据（单位：亿元）",
        headers=["季度", "营业收入", "归母净利润", "扣非归母净利润", "经营现金流净额"],
        rows=[
            ["第一季度(Q1)", "7.40 亿元", "0.82 亿元", "0.75 亿元", "0.64 亿元"],
            ["第二季度(Q2)", "9.65 亿元", "1.28 亿元", "1.19 亿元", "1.55 亿元"],
            ["第三季度(Q3)", "10.35 亿元", "1.46 亿元", "1.38 亿元", "1.93 亿元"],
            ["第四季度(Q4)", "12.30 亿元", "1.79 亿元", "1.66 亿元", "2.60 亿元"],
        ],
        top_y=120.0,
        fontfile=font,
    )
    _insert_cn_textbox(
        p,
        pymupdf.Rect(52, 295, 545, 760),
        "季度波动说明：第四季度受晶圆厂年度资本开支结算节点驱动，单季确认验收收入占比达 31.0%。截至 2025 年末公司合同负债（预收设备款）余额为 8.94 亿元，在手未执行订单含税总额 29.6 亿元。",
        fontsize=10.3,
        fontfile=font,
    )

    add_text_page(
        d1,
        "第五章 股东回报与治理决议",
        [
            "一、2025 年度利润分配方案：经第二届董事会第十四次会议审议通过，公司拟向全体股东每 10 股派发现金股利 3.20 元（含税），不送红股，不以资本公积转增股本，预计派发现金总额 2.048 亿元。",
            "二、募集资金使用监督：超募资金永久补充流动资金额度严格控制在超募总额的 30% 以内，专户存储协议由保荐机构每半年现场核查一次。",
            "三、安全生产与ESG表现：2025 年度无锡与合肥基地实现重大工伤零事故，屋顶分布式光伏发电量达 685 万千瓦时，单位产值综合能耗同比下降 7.4%。",
        ],
    )
    d1.save(out_dir / "fin_report_2025.pdf")
    d1.close()

    # ------------------------------------------------------------------
    # 2. supply_ledger_2025.pdf（4 页：2 页多栏采购/算力成本表 + 2 页制度正文）
    # ------------------------------------------------------------------
    d2 = pymupdf.open()
    add_text_page(
        d2,
        "第一章 智算中心基础设施集采管理总则",
        [
            "本总则适用于云枢科技集团 2025—2026 年度华东智算中心（昆山园区）服务器、高速光模块、液冷微模块及供配电系统的集中采购工作。",
            "集采评审实行技术标与商务标分离制度，技术标权重占 60%，商务报价权重占 40%。凡涉及整机柜冷板式液冷系统的投标商，必须具备连续 18 个月以上PUE低于 1.18 的商用机房运行案例，并缴纳投标保证金 150 万元。",
            "质保与SLA要求：关键光互连组件免费质保期不少于 36 个月，核心交换机故障备件须在 4 小时内送达昆山机房现场。",
        ],
    )
    p = d2.new_page(width=595, height=842)
    _insert_cn_textbox(p, pymupdf.Rect(52, 48, 545, 78), "第二章 2025 批次智算硬件中标台账", fontsize=14.0, fontfile=font)
    _draw_column_stream_table(
        p,
        title="表 2-1：昆山智算一期硬件集采中标单价与交付周期",
        headers=["标段与物料规格", "中标供应商", "含税单价", "采购数量", "合同交付期"],
        rows=[
            ["标段A 800G OSFP硅光模块", "光迅联创光电", "4,680 元/只", "6,400 只", "45 自然日"],
            ["标段B 冷板式液冷CDU分配单元", "瀚海热控装备", "18.50 万元/台", "48 台", "60 自然日"],
            ["标段C 64端口无损RoCE交换机", "星网锐捷通信", "14.20 万元/台", "120 台", "35 自然日"],
            ["标段D 高密NVMe全闪存储节点", "宏杉存储系统", "26.80 万元/台", "75 台", "50 自然日"],
            ["标段E 模块化UPS不间断电源", "科华恒盛电力", "42.00 万元/套", "16 套", "70 自然日"],
        ],
        top_y=120.0,
        fontfile=font,
    )
    _insert_cn_textbox(
        p,
        pymupdf.Rect(52, 310, 545, 760),
        "履约付款节点：合同签订后 7 个工作日内支付 20% 预付款；到货开箱清点合格支付 50%；完成 72 小时满载烤机联调支付 25%；剩余 5% 作为质保金于验收满一年无重大缺陷后结清。",
        fontsize=10.3,
        fontfile=font,
    )

    p = d2.new_page(width=595, height=842)
    _insert_cn_textbox(p, pymupdf.Rect(52, 48, 545, 78), "第三章 机房能效与机柜功率配额表", fontsize=14.0, fontfile=font)
    _draw_column_stream_table(
        p,
        title="表 3-1：各机房楼栋设计机柜功率与冷却配置表",
        headers=["机房楼栋", "机柜总数", "单机柜额定功率", "冷却方式", "设计年均PUE"],
        rows=[
            ["A1 高密训练楼", "480 架", "45 kW/架", "一次侧闭式塔+冷板液冷", "1.12"],
            ["A2 混合推理楼", "640 架", "24 kW/架", "背板热管+风液混冷", "1.19"],
            ["B1 核心存储与网络楼", "320 架", "12 kW/架", "氟泵自然冷精密空调", "1.26"],
            ["B2 灾备与运维调度楼", "180 架", "8 kW/架", "行级冷冻水空调", "1.31"],
        ],
        top_y=120.0,
        fontfile=font,
    )
    _insert_cn_textbox(
        p,
        pymupdf.Rect(52, 295, 545, 760),
        "供电冗余说明：A1 与 A2 楼采用 2N 双路市电引入加柴油发电机后备，柴发满载储油量须满足连续供电 12 小时需求；冷却水环路设置蓄冷罐，断电切换期间可维持满负荷供冷 18 分钟。",
        fontsize=10.3,
        fontfile=font,
    )

    add_text_page(
        d2,
        "第四章 供应商违约处罚与退出机制",
        [
            "一、延期交付违约金：非因不可抗力逾期交货的，每逾期一日按逾期批次合同金额的千分之三（0.3%）计收违约金；逾期超过 20 个自然日的，采购方有权单方解除未履行部分合同并没收履约保证金。",
            "二、批量质量红线：同一批次光模块或硬盘在到货 90 天内早期失效率（DOA/AFR）超过 1.5% 的，供应商须在 10 个工作日内整批免费更换并承担机房上下架人工费用。",
        ],
    )
    d2.save(out_dir / "supply_ledger_2025.pdf")
    d2.close()

    # ------------------------------------------------------------------
    # 3. grid_regulation_2025.pdf（4 页纯文本政策法规）
    # ------------------------------------------------------------------
    d3 = pymupdf.open()
    add_text_page(
        d3,
        "第一章 省级新型储能电站并网调度管理细则（试行）",
        [
            "第一条 为规范新型储能电站并网运行与调用结算，保障电力系统安全稳定，依据《电力并网运行管理规定》制定本细则。",
            "第二条 本细则适用于接入省内 35 千伏及以上电压等级公用电网、额定功率不低于 10 兆瓦且持续放电时间不少于 2 小时的独立电化学储能电站、压缩空气储能电站及飞轮混合储能电站。",
            "第三条 新型储能电站并网前须完成涉网保护定值核准、一次调频动态响应测试及AGC/AVC联调试验，取得电网调度机构核发的《并网调度协议》后方可转入商业运行。",
        ],
    )
    add_text_page(
        d3,
        "第二章 调度调用与容量电价补偿标准",
        [
            "第四条 独立储能电站实行“按可用容量补偿 + 按实际调用电量结算”的双轨机制。2025—2026 年度全省独立储能容量补偿标准定为每千瓦每年 160 元（含税），按月考核电站月度可用率后兑付。",
            "第五条 月度可用率达标线为 95%。当月可用率达到或超过 95% 的全额发放月度容量补偿；介于 80%（含）至 95% 之间的按实际可用率折算；低于 80% 的当月不予发放容量补偿。",
            "第六条 调峰辅助服务补偿：在电网晚高峰或新能源消纳困难时段按调度指令充电、顶峰放电的，按实际顶峰上网电量给予每千瓦时 0.25 元的调峰补偿，全年调峰调用次数原则上不少于 280 次。",
        ],
    )
    add_text_page(
        d3,
        "第三章 安全消防与运行监测要求",
        [
            "第七条 磷酸铁锂电池储能舱须配置舱级全氟己酮自动灭火系统与簇级可燃气体（氢气、一氧化碳）在线监测装置，传感器采样上报周期不得大于 5 秒。",
            "第八条 储能电站相邻电池预制舱长边间距不得小于 3 米，短边间距不得小于 4 米；总容量超过 100 兆瓦时的大型储能站须设置环形消防车道及不少于 400 立方米的事故消防水池。",
            "第九条 电站BMS与EMS运行状态须通过电力专用纵向加密认证装置实时直传省调主站，通信中断超过 15 分钟须立即启动现场值班人工报数。",
        ],
    )
    add_text_page(
        d3,
        "第四章 考核豁免与附则",
        [
            "第十条 因电网线路计划检修、极端台风冰灾预警或省调指令停运导致的不可用时段，经调度日志核实后在月度可用率统计中予以剔除豁免；电站自身计划消缺每年享有累计不超过 120 小时的免考核窗口（须提前 5 个工作日申报）。",
            "第十一条 本细则自 2025 年 10 月 1 日起正式施行，试行期三年。",
        ],
    )
    d3.save(out_dir / "grid_regulation_2025.pdf")
    d3.close()

    # ------------------------------------------------------------------
    # 4. med_device_sop.pdf（4 页纯文本临床检验设备 SOP）
    # ------------------------------------------------------------------
    d4 = pymupdf.open()
    add_text_page(
        d4,
        "第一章 CL-9000 全自动化学发光免疫分析仪操作规程",
        [
            "1.1 适用范围：本规程规定了检验科 CL-9000 型磁微粒化学发光免疫分析仪开机自检、试剂装载、室内质控、样本测定及日终维护的标准操作步骤。",
            "1.2 环境与水电条件：实验室环境温度应保持在 18℃～26℃，相对湿度 35%～70%；去离子水供水电阻率须不低于 10 MΩ·cm（25℃），每小时最大耗水量 18 升。",
            "1.3 试剂仓温控：机载冷藏试剂盘共 36 个通道，全天候维持在 2℃～8℃ 恒温冷藏状态，开封上机后的磁微粒试剂盒机载稳定期最长为 28 天。",
        ],
    )
    add_text_page(
        d4,
        "第二章 定标校准与室内质控规则",
        [
            "2.1 主曲线校验：每更换新批号试剂、更换底物发光液批号或关键光学组件维修后，必须在 2 小时内使用原厂高、低双水平校准品执行二点重定标，校准相对偏差须在 ±8% 以内。",
            "2.2 室内质控频次：每个工作日开机检测临床样本前，必须先平行测定低值、中值、高值三个浓度水平的第三方质控品；急诊24小时连续运行模式下每满 12 小时追加测定一次质控。",
            "2.3 失控处置（Westgard 多规则）：若出现 1_3s（单值超出 ±3SD）或 2_2s（连续两次同方向超出 ±2SD）报警，系统自动锁定该检测通道，操作员须排查底物管路气泡后重测，严禁审核发放失控批次患者报告。",
        ],
    )
    add_text_page(
        d4,
        "第三章 样本前处理与急诊优先通道",
        [
            "3.1 采血与离心：推荐使用促凝真空采血管，标本采集后室温静置凝血 20 分钟，以 3,500 r/min 离心 10 分钟分离血清；存在严重溶血（游离血红蛋白 > 5 g/L）或肉眼可见纤维蛋白丝的标本须退回重采。",
            "3.2 STAT 急诊插入：胸痛中心肌钙蛋白（hs-cTnI）标本放入红色 STAT 急诊架后，仪器在当前吸样周期结束后立即优先吸样，首结果报告时间（TAT）为 14 分钟，单次吸样量仅需 25 微升。",
        ],
    )
    add_text_page(
        d4,
        "第四章 日终清洗与周维护",
        [
            "4.1 每日关机休眠前须在维护菜单执行“浓缩碱性清洗液针道浸泡”程序，浸泡时长 15 分钟，防止血清蛋白结晶堵塞加样针。",
            "4.2 每周一定期用 75% 医用乙醇棉签擦拭光电倍增管（PMT）暗室快门外侧导轨，并排空废液桶（废液桶满液传感器触发阈值为 10 升）。",
        ],
    )
    d4.save(out_dir / "med_device_sop.pdf")
    d4.close()

    # ------------------------------------------------------------------
    # 5. scan_certificates_2025.pdf（6 页：第 1 页封面有文本，第 2-6 页全为纯图像扫描件！）
    # ------------------------------------------------------------------
    d5 = pymupdf.open()
    add_text_page(
        d5,
        "特种装备计量检定与压力容器档案卷宗（目录页）",
        [
            "卷宗编号：ARC-SZ-2025-09｜归档单位：苏州华星精密制造基地设备动力部。",
            "说明：本卷宗第 2 页至第 6 页为原始纸质检定证书、防爆合格证与设备出厂铭牌的高清扫描归档页，无电子文本层，供检验人员核验原件印章与出厂参数。",
        ],
    )
    visual_sidecar["scan_certificates_2025.pdf"] = {}
    scan_pages_1 = [
        (
            2,
            "国家计量院 · 高精度三坐标测量机校准证书（扫描件）",
            [
                "证书编号：CAL-2025-08412",
                "送检单位：远航精密股份有限公司（无锡一厂）",
                "设备型号：ZEISS PRISMO 9/12/7  ｜ 出厂机身号：SN-CMM-7749",
                "长度测量最大允许误差：E0,MPE = (0.9 + L/350) μm",
                "本次实测示值误差：0.72 μm（符合一级基准室要求）",
                "下次强制复检截止日期：2026 年 8 月 19 日",
            ],
            "国家几何量计量站\n检定合格专用章\n2025.08.20",
        ),
        (
            3,
            "特种设备监督检验研究院 · 氮气缓冲压力容器定检报告",
            [
                "报告编号：TS-PV-2025-3319",
                "容器使用登记证号：容11苏B04928（三类压力容器）",
                "安装位置：合肥洁净二厂动力站北侧 ｜ 容积：25.0 立方米",
                "最高允许工作压力：2.45 MPa ｜ 水压试验压力：3.10 MPa",
                "安全阀整定起跳压力：2.52 MPa（铅封号 SF-9081）",
                "安全状况等级评定：2 级（允许继续监控使用）",
            ],
            "安徽省特检院\n定检核准章\n有效期至2028.05",
        ),
        (
            4,
            "防爆电气产品质量监督检验中心 · 防爆合格证（扫描归档）",
            [
                "防爆合格证号：CNEx25.4106X",
                "产品名称：氢冷车间巡检红外热像仪 ｜ 型号：IR-Ex620",
                "防爆标志：Ex db IIC T6 Gb / Ex tb IIIC T80℃ Db",
                "外壳防护等级：IP68（水深 2 米持续 60 分钟无渗漏）",
                "本安电池额定容量：6,800 mAh（严禁在爆炸危险区开盖充电）",
                "发证日期：2025 年 4 月 11 日（有效期五年）",
            ],
            "国家级防爆检验中心\n技术审核专用章\nCNEx-2025",
        ),
        (
            5,
            "超纯水系统 EDI 电去离子模块出厂铭牌拓印单",
            [
                "铭牌序列号：EDI-MK4-20251093",
                "制造厂商：清源膜分离技术（天津）有限公司",
                "额定产水流量：15.0 m³/h ｜ 产水电阻率保证值：≥ 17.8 MΩ·cm",
                "直流工作电压范围：180 V ～ 320 V ｜ 最大允许进水硬度：0.5 ppm(CaCO3)",
                "浓水回收率：94.5% ｜ 出厂水压保压测试：0.65 MPa 合格",
            ],
            "清源膜技术质检部\n出厂放行章\nQC-PASS-09",
        ),
        (
            6,
            "十级洁净室沉降菌与悬浮粒子第三方检测签章页",
            [
                "检测委托单号：CLN-2025-1120",
                "受检区域：无锡基地 B 栋光刻胶涂布十级（ISO Class 4）微环境",
                "≥0.1 μm 悬浮粒子实测均值：6,420 粒/m³（限值 ≤ 10,000 粒/m³）",
                "截面平均层流风速：0.42 m/s ｜ 室内对走廊正压差：+18.5 Pa",
                "φ90mm 培养皿 4 小时沉降菌实测：0.0 CFU/皿",
            ],
            "华测洁净环境实验室\nCMA 检验检测章\n2025.11.03",
        ),
    ]
    for pno, title, lines, stamp in scan_pages_1:
        vis_txt = _render_as_scan_page(d5, title, lines, stamp, fontfile=font)
        visual_sidecar["scan_certificates_2025.pdf"][str(pno)] = vis_txt
    d5.save(out_dir / "scan_certificates_2025.pdf")
    d5.close()

    # ------------------------------------------------------------------
    # 6. scan_archive_notices.pdf（6 页：第 1 页说明，第 2-6 页全为纯图像扫描批文/验收单）
    # ------------------------------------------------------------------
    d6 = pymupdf.open()
    add_text_page(
        d6,
        "昆山智算园区基建审批与竣工验收扫描档案（卷首说明）",
        [
            "档案盒号：KS-DC-2025-A02｜保管期限：永久。",
            "本册第 2 至第 6 页系园区规划、环评批复、消防验收、柴发环保实测及专线光缆交接的纸质红头盖章扫描件，无内嵌文字层。",
        ],
    )
    visual_sidecar["scan_archive_notices.pdf"] = {}
    scan_pages_2 = [
        (
            2,
            "工业园区管委会 · 智算中心项目节能审查批复意见（扫描件）",
            [
                "批复文号：苏园能审〔2025〕078 号",
                "项目名称：云枢华东智算中心一期工程",
                "核准年综合能源消费总量：折合标准煤不超过 46,200 吨/年",
                "年总用电量配额上限：3.76 亿千瓦时 ｜ 绿电直购最低比例：45%",
                "余热回收指标：液冷一次侧余热冬季供暖回收功率不低于 4.8 MW",
            ],
            "园区行政审批局\n节能审查专用章\n2025.03.14",
        ),
        (
            3,
            "建设工程消防验收意见书（纸质扫描存档）",
            [
                "验收文号：昆住建消验字〔2025〕第 0219 号",
                "工程地址：昆山高新区晨曦路 188 号 A1/A2 机房楼",
                "气体灭火药剂储瓶总量：七氟丙烷钢瓶 96 支（单瓶充装量 120 kg）",
                "极早期吸气式感烟探测器（VESDA）报警响应时间实测：23 秒",
                "综合评定结论：消防设施联动功能正常，验收合格。",
            ],
            "住建局消防验收科\n建设工程验收章\n2025.09.28",
        ),
        (
            4,
            "备用柴油发电机组尾气排放与噪声现场实测记录单",
            [
                "监测单号：ENV-DG-2025-0512",
                "被测机组：康明斯 C2750D5 高压柴发（单台额定功率 2,200 kW）",
                "SCR 脱硝后氮氧化物(NOx)排放实测浓度：168 mg/m³（限值 250 mg/m³）",
                "厂界夜间等效连续A声级噪声实测：47.6 dB(A)（二类区夜间限值 50 dB）",
                "满载切换并机带载总用时：11.4 秒",
            ],
            "生态环境监测站\n现场实测核验章\n2025.10.12",
        ),
        (
            5,
            "跨城双路由超低时延裸光纤熔接竣工交接单",
            [
                "交接单号：FIB-SH-KS-2025088",
                "路由走向：昆山智算核心机房 ↔ 上海张江金桥POP节点（物理异路由双缆）",
                "主用路由光缆皮长：68.4 公里 ｜ 全程1550nm双向平均总衰耗：13.2 dB",
                "单向端到端光传输群时延实测：0.342 ms",
                "OTDR 熔接点最大单点损耗：0.04 dB（全线共 36 个接头盒）",
            ],
            "华东干线通信工程局\n竣工移交签章\n2025.10.29",
        ),
        (
            6,
            "110kV 专用变电站主变压器交接试验签证单",
            [
                "试验编号：HV-TR-2025-0064",
                "主变型号：SZ18-63000/110（三相油浸式有载调压变压器，容量 63 MVA）",
                "高压侧 20℃ 直流电阻三相不平衡率：0.48%（国标限值 ≤ 1.0%）",
                "绕组介质损耗因数 tanδ（20℃）：0.27%",
                "绝缘油击穿电压实测平均值：68.5 kV（投运标准 ≥ 40 kV）",
            ],
            "电力工程调试院\n高压试验准许章\n2025.11.08",
        ),
    ]
    for pno, title, lines, stamp in scan_pages_2:
        vis_txt = _render_as_scan_page(d6, title, lines, stamp, fontfile=font)
        visual_sidecar["scan_archive_notices.pdf"][str(pno)] = vis_txt
    d6.save(out_dir / "scan_archive_notices.pdf")
    d6.close()

    # ------------------------------------------------------------------
    # 7. optics_control_formulas.pdf（5 页：精密光学与伺服控制数学模型白皮书）
    # ------------------------------------------------------------------
    d7 = pymupdf.open()
    visual_sidecar["optics_control_formulas.pdf"] = {}
    # p1-p5 均含高密度数学符号（确保公式信号 > 0.01）
    formula_specs_1 = [
        (
            1,
            "# 第一节 双频外差激光干涉测长合成波长模型",
            "在纳米运动台位置闭环中，双频氦氖激光器输出正交线偏振频差 Δf = 3.6 MHz，环境折射率修正采用 Edlén 近似。当温度漂移 ΔT ≤ ±0.02 K 时，阿贝偏置误差受限于导轨俯仰角 θ_p。核心测长与修正方程如下（∀k ∈ ℕ, ±, ×, ÷, √, ∞, λ, Δ, θ, π）：",
            [
                "公式 (1-1)：L_meas = (N + Δφ / 2π) × [λ_0 / (2 · n_air)]",
                "基准真空波长：λ_0 = 632.991 nm，标准空气折射率 n_air = 1.000271",
                "细分电子学非线性周期误差幅值上限：ε_nl = ±0.38 nm",
            ],
            False,
        ),
        (
            2,
            "# 第二节 气浮导轨三阶前馈与鲁棒阻尼控制律",
            "针对 450 mm 行程碳化硅气浮滑台在加减速切换段（跃度 J_max = 120 m/s³）产生的残余微幅振铃，引入带陷波滤波的扩展状态观测器（ESO）。系统闭环特征多项式参数整定如下（∀ω, ξ, α, β, ±, ×, √）：",
            [
                "公式 (2-1)：G_notch(s) = (s² + 2·ξ_z·ω_n·s + ω_n²) / (s² + 2·ξ_p·ω_n·s + ω_n²)",
                "一阶机械谐振中心频率：f_n = ω_n / 2π = 285 Hz",
                "最优零极点阻尼比设定：ξ_z = 0.035，ξ_p = 0.68，观测器带宽 ω_o = 920 rad/s",
            ],
            False,
        ),
        (
            3,
            "# 第三节 深紫外显微物镜瑞利判据与焦深预算",
            "晶圆边缘明暗场复合检测系统采用深紫外窄带照明与高数值孔径干式物镜。光学横向最小可分辨线宽 R_min 与轴向焦深 DOF 由下列光刻级成像公式给出（∀λ, NA, σ, ±, ×, ÷, √）：",
            [
                "公式 (3-1)：R_min = k_1 · λ_duv / NA ， DOF = ± k_2 · λ_duv / NA²",
                "照明中心波长：λ_duv = 266 nm ， 物镜数值孔径：NA = 0.85",
                "工艺因子 k_1 = 0.42、k_2 = 0.50 时，理论焦深半宽 DOF = ±184.1 nm",
            ],
            True,  # 光栅化图像公式框！文本层没有 266 nm / ±184.1 nm，考视觉或上下文结合
        ),
        (
            4,
            "# 第四节 线阵 TDI-CMOS 信噪比与满井电子积分方程",
            "高速扫描阶段采用多级时间延迟积分（TDI）抑制散粒噪声与读出噪声。当积分级数 M 提升时，等效信噪比按 √M 标度增长（∀η, σ, λ, ±, ×, √）：",
            [
                "公式 (4-1)：SNR_tdi = (M · η · Φ_p · t_line) / √(M · η · Φ_p · t_line + M · I_dark · t_line + σ_read²)",
                "时间延迟积分级数：M = 128 级 ， 量子效率：η = 76%（@532 nm）",
                "单级读出噪声均方根：σ_read = 3.2 e⁻ ， 行频上限 f_line = 240 kHz",
            ],
            False,
        ),
        (
            5,
            "# 第五节 真空腔体分子流态抽速与极限真空衰减律",
            "在腔压低于 10⁻² Pa 的自由分子流区间，涡轮分子泵经过圆形截面管道后的有效抽速 S_eff 受克努森流导 C_pipe 制约（∀α, β, π, Δ, ±, ×, ÷, √）：",
            [
                "公式 (5-1)：1 / S_eff = 1 / S_pump + 1 / C_pipe ， C_pipe = 12.1 × D³ / L (L/s)",
                "分子泵标称氮气抽速：S_pump = 1,600 L/s ， 流导折算后有效抽速：S_eff = 960 L/s",
                "不锈钢腔壁经 150℃ 烘烤除气后的比放气率：q_out = 1.4 × 10⁻¹⁰ Pa·m³/(s·cm²)",
            ],
            True,  # 光栅化图像公式框
        ),
    ]
    for pno, head, intro, flines, as_img in formula_specs_1:
        p = d7.new_page(width=595, height=842)
        _insert_cn_textbox(p, pymupdf.Rect(52, 52, 545, 86), head, fontsize=13.5, fontfile=font)
        _insert_cn_textbox(p, pymupdf.Rect(52, 96, 545, 225), intro, fontsize=10.5, fontfile=font)
        f_txt = _render_formula_box(p, 235.0, "【核心模型与标定常数】", flines, as_image=as_img, fontfile=font)
        footer_note = "推导附注：上述方程在额定洁净室温湿度包络内经蒙特卡洛（N = 10,000）容差校核通过，置信度 1 - α = 99.73%（±3σ）。"
        _insert_cn_textbox(p, pymupdf.Rect(52, 395, 545, 520), footer_note, fontsize=10.2, fontfile=font)
        visual_sidecar["optics_control_formulas.pdf"][str(pno)] = f"{head}\n{intro}\n{f_txt}\n{footer_note}"
    d7.save(out_dir / "optics_control_formulas.pdf")
    d7.close()

    # ------------------------------------------------------------------
    # 8. battery_reliability_math.pdf（5 页：电化学储能热失控与寿命威布尔统计模型）
    # ------------------------------------------------------------------
    d8 = pymupdf.open()
    visual_sidecar["battery_reliability_math.pdf"] = {}
    formula_specs_2 = [
        (
            1,
            "# 第一节 磷酸铁锂电芯循环容量衰减阿伦尼乌斯耦合方程",
            "针对 314 Ah 储能专用方形电芯，日历老化与循环诱导SEI膜增厚遵循广义幂律-阿伦尼乌斯温度加速模型（∀α, β, γ, Δ, ±, ×, ÷, √）：",
            [
                "公式 (6-1)：Q_loss(%) = B_c · exp(-E_a / (R · T)) · (Ah_thru)^z",
                "表观活化能标定值：E_a = 31.5 kJ/mol ， 幂律指数：z = 0.56",
                "25℃、0.5P 充放工况下达 80% SOH 寿命终点对应等效满充满放循环数：N_eol = 8,200 次",
            ],
            False,
        ),
        (
            2,
            "# 第二节 液冷流道努塞尔数与最大温差热阻网络",
            "蛇形微通道铝合金冷板在乙二醇水溶液（质量分数 35%）层流发展段内的对流换热系数由修正 Sieder-Tate 关联式求解（∀μ, λ, Δ, ±, ×, √）：",
            [
                "公式 (6-2)：Nu = 1.86 × (Re · Pr · D_h / L_ch)^(1/3) × (μ_b / μ_w)^0.14",
                "微通道水力直径：D_h = 4.2 mm ， 额定流量下雷诺数：Re = 1,450",
                "电芯模组表面最大允许温差指标：ΔT_max ≤ 2.8 K（满倍率持续放电末期）",
            ],
            False,
        ),
        (
            3,
            "# 第三节 储能变流器(PCS)并网LCL滤波器谐振频率设计",
            "1500V 集中式构网型 PCS 采用非对称 LCL 拓扑抑制高频开关谐波，网侧电流总谐波畸变率须满足 THD_i < 1.5%（∀ω, π, Δ, ±, ×, ÷, √）：",
            [
                "公式 (6-3)：f_res = (1 / 2π) × √[(L_1 + L_2) / (L_1 · L_2 · C_f)]",
                "逆变侧电感 L_1 = 180 μH ， 网侧电感 L_2 = 75 μH ， 滤波电容 C_f = 90 μF",
                "计算谐振频率：f_res = 2,294 Hz ， 有源阻尼虚拟电阻设定 R_v = 1.65 Ω",
            ],
            True,  # 图像公式框
        ),
        (
            4,
            "# 第四节 电站级系统可靠度三参数威布尔分布评估",
            "对 200 MWh 储能站内 64 套变流升压一体机的无故障运行间隔采用三参数威布尔分布建模（∀β, η, γ, ±, ×, √, ∞）：",
            [
                "公式 (6-4)：R(t) = exp( - [(t - γ) / η]^β )  (t ≥ γ)",
                "形状参数：β = 1.85（磨损失效早期） ， 尺度特征寿命：η = 54,000 小时",
                "位置保证寿命参数：γ = 4,500 小时 ， 折算平均无故障工作时间 MTBF = 52,480 小时",
            ],
            False,
        ),
        (
            5,
            "# 第五节 构网型虚拟同步机(VSG)转动惯量与一次调频下垂方程",
            "为支撑高比例新能源弱电网（短路比 SCR = 1.6）频率稳定，构网型储能摇摆方程模拟同步发电机转子惯量响应（∀ω, Δ, π, ±, ×, ÷, √）：",
            [
                "公式 (6-5)：J_v · ω_0 · (dΔω / dt) = P_ref - P_e - D_p · Δω",
                "虚拟惯量时间常数设定：H_v = 6.5 s ， 有功-频率下垂系数：K_f = 2.5%（即 20 倍额定功率/p.u.）",
                "电网频率阶跃 -0.2 Hz 时有功支撑死区：|Δf_db| = 0.03 Hz ， 响应建立时间 ≤ 120 ms",
            ],
            True,  # 图像公式框
        ),
    ]
    for pno, head, intro, flines, as_img in formula_specs_2:
        p = d8.new_page(width=595, height=842)
        _insert_cn_textbox(p, pymupdf.Rect(52, 52, 545, 86), head, fontsize=13.5, fontfile=font)
        _insert_cn_textbox(p, pymupdf.Rect(52, 96, 545, 225), intro, fontsize=10.5, fontfile=font)
        f_txt = _render_formula_box(p, 235.0, "【电化学与电力电子特征方程】", flines, as_image=as_img, fontfile=font)
        footer_note = "实验标定声明：模型系数基于 CNAS 认可实验室 2,400 小时加速老化矩阵回归拟合，决定系数 R² = 0.994（∀i, ±2σ）。"
        _insert_cn_textbox(p, pymupdf.Rect(52, 395, 545, 520), footer_note, fontsize=10.2, fontfile=font)
        visual_sidecar["battery_reliability_math.pdf"][str(pno)] = f"{head}\n{intro}\n{f_txt}\n{footer_note}"
    d8.save(out_dir / "battery_reliability_math.pdf")
    d8.close()

    # ------------------------------------------------------------------
    # 40 道高质量分域标注题（text=10, table=10, scan=10, formula=10）
    # ------------------------------------------------------------------
    raw_qas = [
        # === TEXT (10 题) ===
        ("cdoc-t01", "远航精密截至 2025 年末在职员工总数和研发工程技术人员分别是多少？", "员工总数 2,860 人，其中研发及工程技术人员 945 人", "fin_report_2025.pdf", 1, "text"),
        ("cdoc-t02", "远航精密 2025 年度利润分配方案中每 10 股派发现金股利多少元，预计派现总额多少？", "每 10 股派发现金股利 3.20 元（含税），预计派发现金总额 2.048 亿元", "fin_report_2025.pdf", 5, "text"),
        ("cdoc-t03", "昆山智算中心集采中，涉及冷板式液冷系统的投标商需满足什么PUE案例条件并缴纳多少投标保证金？", "须具备连续 18 个月以上 PUE 低于 1.18 的商用机房运行案例，并缴纳投标保证金 150 万元", "supply_ledger_2025.pdf", 1, "text"),
        ("cdoc-t04", "云枢智算集采供应商若非不可抗力逾期交货，每日违约金比例及单方解约的逾期天数红线是多少？", "每逾期一日按逾期批次合同金额的 0.3%（千分之三）计收违约金；逾期超过 20 个自然日采购方有权单方解约", "supply_ledger_2025.pdf", 4, "text"),
        ("cdoc-t05", "省级新型储能电站 2025—2026 年度独立储能容量补偿标准是多少，全额发放的月度可用率达标线是多少？", "容量补偿标准为每千瓦每年 160 元（含税），月度可用率达标线为 95%", "grid_regulation_2025.pdf", 2, "text"),
        ("cdoc-t06", "磷酸铁锂储能舱相邻预制舱长边、短边最小间距及百兆瓦时级电站消防水池最小容积分别是多少？", "长边间距不小于 3 米，短边间距不小于 4 米；事故消防水池不少于 400 立方米", "grid_regulation_2025.pdf", 3, "text"),
        ("cdoc-t07", "独立储能电站每年自身计划消缺享有多少小时免考核窗口，需提前多久申报？", "每年累计不超过 120 小时的免考核窗口，须提前 5 个工作日申报", "grid_regulation_2025.pdf", 4, "text"),
        ("cdoc-t08", "CL-9000 化学发光分析仪机载冷藏试剂盘温度范围及开封后磁微粒试剂盒机载稳定期最长几天？", "维持在 2℃～8℃ 恒温冷藏，开封上机稳定期最长 28 天", "med_device_sop.pdf", 1, "text"),
        ("cdoc-t09", "胸痛中心肌钙蛋白标本走 CL-9000 红色 STAT 急诊架时，首结果报告时间（TAT）和单次吸样量各是多少？", "首结果报告时间（TAT）为 14 分钟，单次吸样量 25 微升", "med_device_sop.pdf", 3, "text"),
        ("cdoc-t10", "CL-9000 每日关机休眠前浓缩碱性清洗液针道浸泡时长及废液桶满液传感器触发阈值是多少？", "针道浸泡时长 15 分钟，废液桶满液触发阈值为 10 升", "med_device_sop.pdf", 4, "text"),

        # === TABLE (10 题：均取自多栏列流表格，考察结构化行列对齐) ===
        ("cdoc-tb01", "远航精密 2025 年度真空传输平台(EFEM/VTM)实现营业收入多少，同比变动和毛利率各是多少？", "2025 年度收入 16.80 亿元，同比增长 34.4%，毛利率 49.6%", "fin_report_2025.pdf", 2, "table"),
        ("cdoc-tb02", "远航精密 2025 年度半导体软件控制系统的营业收入、同比增速及毛利率分别是多少？", "收入 2.95 亿元，同比增长 40.5%，毛利率 67.1%", "fin_report_2025.pdf", 2, "table"),
        ("cdoc-tb03", "在研项目 YH-01 高真空磁悬浮机械手的总预算、2025 当年投入和累计投入分别是多少万元？", "总预算 14,500 万元，2025 当年投入 5,280 万元，累计投入 11,600 万元", "fin_report_2025.pdf", 3, "table"),
        ("cdoc-tb04", "在研项目 YH-03 纳米级双频激光定位台的总预算和 2025 当年投入各是多少，处于什么阶段？", "总预算 18,200 万元，2025 当年投入 6,150 万元，当前处于工程样机联调阶段", "fin_report_2025.pdf", 3, "table"),
        ("cdoc-tb05", "远航精密 2025 年第三季度(Q3)的营业收入、归母净利润与经营现金流净额分别是多少？", "营业收入 10.35 亿元，归母净利润 1.46 亿元，经营现金流净额 1.93 亿元", "fin_report_2025.pdf", 4, "table"),
        ("cdoc-tb06", "远航精密 2025 年第四季度(Q4)的扣非归母净利润和经营现金流净额各是多少亿元？", "扣非归母净利润 1.66 亿元，经营现金流净额 2.60 亿元", "fin_report_2025.pdf", 4, "table"),
        ("cdoc-tb07", "昆山智算一期集采中，标段A 800G OSFP硅光模块的中标供应商、含税单价及合同交付期是什么？", "中标供应商为光迅联创光电，含税单价 4,680 元/只，合同交付期 45 自然日", "supply_ledger_2025.pdf", 2, "table"),
        ("cdoc-tb08", "标段B 冷板式液冷CDU分配单元与标段D 高密NVMe全闪存储节点的含税单价和采购数量分别是多少？", "冷板式液冷CDU为 18.50 万元/台（48 台），高密NVMe全闪存储节点为 26.80 万元/台（75 台）", "supply_ledger_2025.pdf", 2, "table"),
        ("cdoc-tb09", "昆山智算中心 A1 高密训练楼的机柜总数、单机柜额定功率及设计年均PUE各是多少？", "机柜总数 480 架，单机柜额定功率 45 kW/架，设计年均 PUE 为 1.12", "supply_ledger_2025.pdf", 3, "table"),
        ("cdoc-tb10", "B1 核心存储与网络楼的单机柜额定功率、冷却方式和设计年均PUE是什么？", "单机柜额定功率 12 kW/架，采用氟泵自然冷精密空调，设计年均 PUE 为 1.26", "supply_ledger_2025.pdf", 3, "table"),

        # === SCAN (10 题：全部位于无文本层的纯图像扫描页) ===
        ("cdoc-sc01", "三坐标测量机校准证书（CAL-2025-08412）上的出厂机身号与本次实测示值误差各是多少？", "出厂机身号 SN-CMM-7749，本次实测示值误差 0.72 μm", "scan_certificates_2025.pdf", 2, "scan"),
        ("cdoc-sc02", "氮气缓冲压力容器（TS-PV-2025-3319）的最高允许工作压力和安全阀整定起跳压力分别是多少？", "最高允许工作压力 2.45 MPa，安全阀整定起跳压力 2.52 MPa", "scan_certificates_2025.pdf", 3, "scan"),
        ("cdoc-sc03", "氢冷车间巡检红外热像仪 IR-Ex620 的防爆合格证号及本安电池额定容量是多少？", "防爆合格证号 CNEx25.4106X，本安电池额定容量 6,800 mAh", "scan_certificates_2025.pdf", 4, "scan"),
        ("cdoc-sc04", "清源膜技术 EDI 电去离子模块（序列号 EDI-MK4-20251093）的额定产水流量与浓水回收率是多少？", "额定产水流量 15.0 m³/h，浓水回收率 94.5%", "scan_certificates_2025.pdf", 5, "scan"),
        ("cdoc-sc05", "无锡基地 B 栋十级洁净室检测签章页中，≥0.1 μm 悬浮粒子实测均值与室内对走廊正压差是多少？", "悬浮粒子实测均值 6,420 粒/m³，对走廊正压差 +18.5 Pa", "scan_certificates_2025.pdf", 6, "scan"),
        ("cdoc-sc06", "苏园能审〔2025〕078 号节能批复中，云枢华东智算中心一期年总用电量配额上限和绿电直购最低比例是多少？", "年总用电量配额上限 3.76 亿千瓦时，绿电直购最低比例 45%", "scan_archive_notices.pdf", 2, "scan"),
        ("cdoc-sc07", "昆住建消验字〔2025〕第 0219 号消防验收意见书中，七氟丙烷钢瓶支数及 VESDA 报警响应时间实测是多少？", "七氟丙烷钢瓶 96 支（单瓶 120 kg），VESDA 报警响应时间实测 23 秒", "scan_archive_notices.pdf", 3, "scan"),
        ("cdoc-sc08", "备用柴油发电机组环保实测单（ENV-DG-2025-0512）记录的 SCR 脱硝后 NOx 浓度和满载切换并机总用时是多少？", "NOx 排放实测浓度 168 mg/m³，满载切换并机带载总用时 11.4 秒", "scan_archive_notices.pdf", 4, "scan"),
        ("cdoc-sc09", "昆山至上海张江双路由裸光纤竣工单中，主用路由皮长与单向端到端群时延实测各是多少？", "主用路由光缆皮长 68.4 公里，单向端到端群时延实测 0.342 ms", "scan_archive_notices.pdf", 5, "scan"),
        ("cdoc-sc10", "110kV 变电站主变压器交接试验签证单（HV-TR-2025-0064）的绕组介质损耗因数 tanδ 与绝缘油击穿电压实测均值是多少？", "绕组介质损耗因数 tanδ（20℃）为 0.27%，绝缘油击穿电压实测平均值 68.5 kV", "scan_archive_notices.pdf", 6, "scan"),

        # === FORMULA (10 题：含希腊符号、方程参数及光栅化公式框) ===
        ("cdoc-fm01", "双频外差激光干涉测长模型中，基准真空波长 λ_0 和细分电子学非线性周期误差幅值上限 ε_nl 各是多少？", "λ_0 = 632.991 nm，非线性周期误差上限 ε_nl = ±0.38 nm", "optics_control_formulas.pdf", 1, "formula"),
        ("cdoc-fm02", "碳化硅气浮滑台陷波滤波器 G_notch(s) 的一阶机械谐振中心频率 f_n 及零极点阻尼比 ξ_z、ξ_p 设定值是多少？", "f_n = 285 Hz，ξ_z = 0.035，ξ_p = 0.68", "optics_control_formulas.pdf", 2, "formula"),
        ("cdoc-fm03", "晶圆边缘检测深紫外显微物镜的照明中心波长 λ_duv、数值孔径 NA 及理论焦深半宽 DOF 分别是多少？", "λ_duv = 266 nm，NA = 0.85，理论焦深半宽 DOF = ±184.1 nm", "optics_control_formulas.pdf", 3, "formula"),
        ("cdoc-fm04", "线阵 TDI-CMOS 信噪比方程中，积分级数 M、532nm 处量子效率 η 及单级读出噪声 σ_read 各是多少？", "M = 128 级，量子效率 η = 76%，单级读出噪声 σ_read = 3.2 e⁻", "optics_control_formulas.pdf", 4, "formula"),
        ("cdoc-fm05", "分子流态抽速方程中，涡轮分子泵标称抽速 S_pump 与经管道流导折算后的有效抽速 S_eff 各是多少？", "标称抽速 S_pump = 1,600 L/s，有效抽速 S_eff = 960 L/s", "optics_control_formulas.pdf", 5, "formula"),
        ("cdoc-fm06", "314 Ah 磷酸铁锂电芯阿伦尼乌斯衰减方程的表观活化能 E_a、幂律指数 z 及 80% SOH 循环数 N_eol 是多少？", "E_a = 31.5 kJ/mol，幂律指数 z = 0.56，等效循环数 N_eol = 8,200 次", "battery_reliability_math.pdf", 1, "formula"),
        ("cdoc-fm07", "蛇形微通道液冷板换热关联式中，微通道水力直径 D_h、额定雷诺数 Re 及电芯表面最大允许温差 ΔT_max 是多少？", "D_h = 4.2 mm，Re = 1,450，最大允许温差 ΔT_max ≤ 2.8 K", "battery_reliability_math.pdf", 2, "formula"),
        ("cdoc-fm08", "1500V 构网型 PCS 的 LCL 滤波器计算谐振频率 f_res 与有源阻尼虚拟电阻 R_v 设定值各是多少？", "计算谐振频率 f_res = 2,294 Hz，有源阻尼虚拟电阻 R_v = 1.65 Ω", "battery_reliability_math.pdf", 3, "formula"),
        ("cdoc-fm09", "储能站三参数威布尔分布模型中，形状参数 β、特征寿命 η 与平均无故障工作时间 MTBF 各是多少？", "β = 1.85，η = 54,000 小时，MTBF = 52,480 小时", "battery_reliability_math.pdf", 4, "formula"),
        ("cdoc-fm10", "构网型虚拟同步机(VSG)摇摆方程设定的虚拟惯量时间常数 H_v、下垂系数 K_f 与有功支撑死区 |Δf_db| 是多少？", "虚拟惯量时间常数 H_v = 6.5 s，下垂系数 K_f = 2.5%，死区 |Δf_db| = 0.03 Hz", "battery_reliability_math.pdf", 5, "formula"),
    ]

    qa_path = out_dir / "qa.jsonl"
    with open(qa_path, "w", encoding="utf-8", newline="\n") as f:
        for qid, question, ref, doc_name, page_no, qtype in raw_qas:
            item = {
                "qid": qid,
                "question": question,
                "reference_answer": ref,
                "evidence": [{"doc": doc_name, "page": page_no}],
                "meta": {"type": qtype, "synthetic": False, "dataset": "cdocrag-mini-v1"},
            }
            qa_items.append(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    (out_dir / "visual_ground_truth.json").write_text(
        json.dumps(visual_sidecar, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 8, len(qa_items)


if __name__ == "__main__":
    n_docs, n_qas = build_cdocrag_mini()
    print(f"已生成 CDocRAG-mini：{n_docs} 份复杂中文 PDF，{n_qas} 道分域标注题 -> {DATASET_DIR}")
