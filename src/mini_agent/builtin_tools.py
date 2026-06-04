"""Örnek araçlar — soyut değil, işe yarar.

Burada @tool decorator'ının nasıl kullanıldığını gösteriyoruz. Kendi
araçlarını eklemek için: bir fonksiyon yaz, type hint koy, docstring yaz,
üstüne @tool ekle, registry'ye register et. Hepsi bu.
"""

from __future__ import annotations

import ast
import operator
import urllib.request
from datetime import date

from .tools import ToolRegistry, tool

# --------------------------------------------------------------------------- #
# Güvenli hesap makinesi (eval YOK — AST ile sınırlı operatörler)
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("İzin verilmeyen ifade")


@tool
def hesapla(ifade: str) -> str:
    """Matematik ifadesini hesaplar. Örn: '1250 * 1.20' veya '(45+5)/2'.

    Sadece + - * / ** ve parantez destekler. eval kullanmaz (güvenli)."""
    result = _safe_eval(ast.parse(ifade, mode="eval").body)
    return f"{result:g}"


@tool
def bugun() -> str:
    """Bugünün tarihini ISO formatında (YYYY-AA-GG) döndürür."""
    return date.today().isoformat()


@tool(name="doviz_kuru")
def doviz_kuru(para_birimi: str) -> str:
    """TCMB güncel döviz kurunu (TL karşılığı, satış) döndürür.

    para_birimi: 'USD', 'EUR', 'GBP' gibi 3 harfli kod."""
    code = para_birimi.strip().upper()
    url = "https://www.tcmb.gov.tr/kurlar/today.xml"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:  # noqa: S310
            xml = resp.read().decode("latin-1")
    except Exception as exc:  # noqa: BLE001
        return f"TCMB'ye ulaşılamadı: {exc}"

    # Basit XML parse — bağımlılık eklemeden.
    marker = f'CurrencyCode="{code}"'
    if marker not in xml:
        return f"'{code}' kuru bulunamadı (geçerli: USD, EUR, GBP, CHF...)."
    block = xml.split(marker, 1)[1]
    sell = block.split("<ForexSelling>", 1)[1].split("</ForexSelling>", 1)[0]
    return f"1 {code} = {sell.strip()} TL (TCMB satış)"


def build_default_registry() -> ToolRegistry:
    """Hazır araçlarla dolu bir registry döndürür."""
    reg = ToolRegistry()
    for t in (hesapla, bugun, doviz_kuru):
        reg.register(t)
    return reg
