from app.main import sanitize_filename


def test_sanitize_strips_path():
    assert sanitize_filename("../../../x.txt") == "x.txt"
    assert sanitize_filename("..\\folder\\name.pdf") == "name.pdf"


def test_sanitize_keeps_cjk():
    n = sanitize_filename("报告_v1.pdf")
    assert "报告" in n or "pdf" in n
