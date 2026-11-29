"""
解析器单测的公共 fixture：程序化生成六种格式的微型样例文件
"""
import base64
import io

import pytest
from PIL import Image
from docx import Document
from docx.shared import Inches
from openpyxl import Workbook
from pptx import Presentation
from pptx.util import Inches as PptxInches


def _make_png_bytes(color=(200, 60, 60), size=(60, 40)) -> bytes:
    """生成一张纯色小 PNG（当测试图片用）"""
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def png_bytes() -> bytes:
    return _make_png_bytes()


@pytest.fixture(scope="session")
def sample_docx(tmp_path_factory, png_bytes):
    """带标题/列表/表格(含跨行合并)/图片的 docx"""
    path = tmp_path_factory.mktemp("docx") / "产品手册.docx"
    doc = Document()
    doc.add_heading("系统概述", level=1)
    doc.add_paragraph("本产品用于测量电压与电流。")
    doc.add_heading("操作步骤", level=2)
    doc.add_paragraph("第一步打开电源。", style="List Bullet")
    doc.add_paragraph("普通段落说明注意事项。")

    # 表格：2 列 3 行，A2:A3 跨行合并（值应复制到每一行）
    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "参数"
    table.cell(0, 1).text = "数值"
    table.cell(1, 0).text = "量程"
    table.cell(1, 1).text = "0-600V"
    table.cell(2, 1).text = "0-10A"
    table.cell(1, 0).merge(table.cell(2, 0))  # 跨行合并

    # 图片
    doc.add_paragraph().add_run().add_picture(io.BytesIO(png_bytes), width=Inches(1))
    doc.save(str(path))
    return path


@pytest.fixture(scope="session")
def sample_xlsx(tmp_path_factory):
    """两个可见 sheet（一个 60 行触发分块 + 合并单元格）+ 一个隐藏 sheet"""
    path = tmp_path_factory.mktemp("xlsx") / "价格表.xlsx"
    wb = Workbook()

    ws = wb.active
    ws.title = "规格"
    ws.append(["参数", "数值"])
    for i in range(2, 62):  # 60 行数据 -> 超过 50 行阈值
        ws.append([f"参数{i}", i])
    ws.merge_cells("A2:A3")  # 跨行合并
    ws["A2"] = "公共参数"

    ws2 = wb.create_sheet("说明")
    ws2.append(["条目", "内容"])
    ws2.append(["保修", "两年"])

    ws_hidden = wb.create_sheet("内部计算")
    ws_hidden.append(["x", "y"])
    ws_hidden.sheet_state = "hidden"

    wb.save(str(path))
    return path


@pytest.fixture(scope="session")
def sample_pptx(tmp_path_factory, png_bytes):
    """两页：标题+文本+图片 / 标题+备注"""
    path = tmp_path_factory.mktemp("pptx") / "产品介绍.pptx"
    prs = Presentation()

    slide1 = prs.slides.add_slide(prs.slide_layouts[1])  # 标题+内容版式
    slide1.shapes.title.text = "产品亮点"
    body = slide1.placeholders[1].text_frame
    body.text = "高精度测量"
    slide1.shapes.add_picture(io.BytesIO(png_bytes), PptxInches(1), PptxInches(4))

    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "总结"
    slide2.placeholders[1].text_frame.text = "谢谢观看"
    slide2.notes_slide.notes_text_frame.text = "记得强调保修政策"

    prs.save(str(path))
    return path


@pytest.fixture(scope="session")
def sample_txt(tmp_path_factory):
    """gb18030 编码的中文 txt（utf-8 解码必然失败，验证编码 try 链）"""
    path = tmp_path_factory.mktemp("txt") / "说明书.txt"
    path.write_bytes("万用表使用说明：先归零，再测量。".encode("gb18030"))
    return path


@pytest.fixture(scope="session")
def sample_html(tmp_path_factory, png_bytes):
    """含本地图片/远程图片/data URI 图片/script 的 html"""
    base = tmp_path_factory.mktemp("html")
    figs = base / "figs"
    figs.mkdir(exist_ok=True)
    (figs / "local.png").write_bytes(png_bytes)  # 本地图片

    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode()
    html = f"""<html><head><title>仪表说明</title>
    <script>alert("应该被移除");</script></head>
    <body>
    <h1>仪表介绍</h1>
    <p>本仪表用于工业测量。</p>
    <img src="./figs/local.png" alt="本地图">
    <img src="https://example.com/remote.png" alt="远程图">
    <img src="{data_uri}" alt="内嵌图">
    </body></html>"""
    path = base / "页面.html"
    path.write_text(html, encoding="utf-8")
    return path
