"""Rule-based extraction of business-card fields from OCR lines.

Input is a list of :class:`Line` (text + bounding box, in reading order).
Output is a dict of fields. Nothing here is perfect: every card also keeps its
raw OCR text, and the raw text is searchable, so a field the rules miss is
still findable and can be corrected in the review screen.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from .normalize import ascii_ratio, cjk_ratio, clean_line, is_cjk, nfkc, phone_digits


@dataclass
class Line:
    text: str
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 20.0


def reading_order(lines: list[Line]) -> list[Line]:
    """Top-to-bottom; lines sharing a row go left-to-right."""
    lines = sorted(lines, key=lambda l: (l.y + l.h / 2, l.x))
    rows: list[list[Line]] = []
    for ln in lines:
        if rows and abs((rows[-1][0].y + rows[-1][0].h / 2) - (ln.y + ln.h / 2)) < 0.4 * min(ln.h, rows[-1][0].h):
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda l: l.x)]


TEXT_FIELDS = (
    "name", "name_en", "company", "company_en", "department", "title", "title_en",
    "address", "address_en", "website", "line_id", "tax_id", "extra",
)


def empty_result() -> dict:
    r: dict = {k: "" for k in TEXT_FIELDS}
    r["phones"] = []  # [{"kind": mobile|office|fax, "number": str, "ext": str}]
    r["emails"] = []
    return r


# ---------------------------------------------------------------- vocabularies

SURNAMES_2 = {
    "歐陽", "張簡", "范姜", "司馬", "諸葛", "上官", "東方", "皇甫", "司徒", "夏侯",
    "公孫", "慕容", "長孫", "宇文", "令狐", "尉遲", "軒轅", "端木", "西門", "南宮",
}
SURNAMES_1 = set(
    "陳林黃張李王吳劉蔡楊許鄭謝洪郭邱曾廖賴徐周葉蘇莊呂江何蕭羅高潘簡朱鍾游彭詹胡施沈余"
    "盧梁趙顏柯翁魏孫戴范方宋鄧杜傅侯曹薛丁卓阮馬董温溫唐藍石蔣古紀姚連馮歐程湯田康姜白"
    "汪鄒尤巫鐘黎涂凃龔嚴韓袁金童陸夏柳邵錢伍倪于譚駱熊任甘秦顧毛章史官萬俞雷粘饒黃岳"
    "易龍麥賀包安孔崔祝區池車武辛殷左尹莫邢褚房齊牛關談管華霍符聶蒲魯景喬宮韋申包欒閻"
    "曲裴寇蘭冉焦艾鄔應利樊鮑賈單商段苗葛瞿荊鄢鄞鄺勞衛闕力花常向"
)

TITLE_KW_ZH = [
    "董事長", "副董事長", "執行董事", "董事", "監察人", "總經理", "副總經理", "執行長", "營運長",
    "技術長", "財務長", "行銷長", "資訊長", "策略長", "總裁", "副總裁", "總監", "副總", "協理",
    "經理", "副理", "襄理", "處長", "部長", "主任", "課長", "組長", "科長", "股長", "主管",
    "專員", "管理師", "工程師", "設計師", "研究員", "助理", "秘書", "祕書", "特助", "顧問",
    "業務代表", "業務", "代表", "店長", "負責人", "創辦人", "共同創辦人", "合夥人", "律師",
    "會計師", "建築師", "醫師", "藥師", "護理師", "教授", "講師", "老師", "院長", "校長",
    "理事長", "會長", "秘書長", "主委", "委員", "經紀人", "規劃師", "分析師", "架構師",
    "企劃", "採購", "主廚", "技師", "督導", "所長", "廠長", "館長", "團長", "隊長", "社長",
    "專案", "顧問師", "營業員", "客服", "行政", "業務員", "執行秘書", "總幹事", "幹事",
    # Japanese cards
    "代表取締役", "取締役", "執行役員", "役員", "専務", "常務", "会長", "次長", "係長", "主査",
    "担当", "室長", "支店長", "本部長", "部長代理", "課長代理", "マネージャー", "マネジャー",
    "リーダー", "ディレクター", "エンジニア", "コンサルタント", "プロデューサー", "デザイナー",
]
TITLE_RE_EN = re.compile(
    r"\b(?:ceo|cto|cfo|coo|cmo|cio|cso|cpo|president|vice|vp|director|manager|engineer|"
    r"sales|specialist|consultant|officer|assistant|designer|founder|co-founder|partner|lead|"
    r"head|chief|supervisor|representative|executive|analyst|architect|developer|coordinator|"
    r"administrator|secretary|chairman|chairwoman|chairperson|owner|attorney|lawyer|"
    r"accountant|cpa|professor|researcher|advisor|adviser|planner|agent|associate|senior|"
    r"principal|account|intern|technician|chef|doctor|dr|md|pharmacist|nurse|teacher|"
    r"lecturer|dean|controller|treasurer|auditor|buyer|merchandiser|producer|editor|"
    r"photographer|marketing|pm|ae|gm|avp|svp|evp)\b",
    re.I,
)

ZH_COMPANY_STRONG = [
    "股份有限公司", "有限公司", "有限責任", "公司", "集團", "事務所", "銀行", "基金會", "協會",
    "學會", "公會", "大學", "學院", "醫院", "診所", "工作室", "企業社", "商行", "工廠", "合作社",
    "研究院", "出版社", "旅行社", "控股", "農會", "漁會", "信用合作社", "商會", "高中", "國小",
    "國中", "幼兒園", "補習班", "藥局", "銀樓", "餐廳", "飯店", "酒店", "旅館", "民宿",
    "株式会社", "有限会社", "合同会社", "(株)", "財団法人", "社団法人", "協会", "大学", "病院",  # Japanese
]
ZH_COMPANY_WEAK = [
    "科技", "實業", "國際", "企業", "工業", "電子", "生技", "建設", "開發", "資訊", "貿易",
    "光電", "半導體", "精密", "材料", "電機", "機械", "化工", "製藥", "傳播", "媒體", "文化",
    "物流", "運通", "營造", "工程行", "設計",
]
EN_COMPANY_STRONG = re.compile(
    r"\b(?:co\.?\s*,?\s*ltd|ltd|limited|inc|incorporated|corp|corporation|company|llc|l\.l\.c|"
    r"plc|gmbh|s\.a|pte|pty|group|holdings?|bank|university|college|hospital|clinic|studio|"
    r"foundation|association|institute|firm)\b\.?",
    re.I,
)
EN_COMPANY_WEAK = re.compile(
    r"\b(?:technology|technologies|tech|international|enterprise|enterprises|industries|"
    r"industrial|electronics|systems|solutions|consulting|labs?|software|semiconductor|"
    r"logistics|media|trading|pharma|biotech|optoelectronics|materials|precision)\b",
    re.I,
)

DEPT_END = re.compile(r"(?:事業群|事業部|事業處|部門|中心|部|處|課|組|室|科|センター|グループ|チーム)$")
DEPT_TITLE_SPLIT = re.compile(
    r"^(.{1,12}?(?:事業群|事業部|事業處|部門|中心|部|處|課|組|室|科|センター|グループ|チーム))(.+)$")
DEPT_RE_EN = re.compile(r"\b(?:department|dept|division|div|bu|business unit|office of|team|unit|center|centre)\b\.?", re.I)

ZH_ADDR_CHARS = "市縣區鄉鎮村里路街段巷弄號樓"
# Japanese addresses: 〒141-0022 東京都品川区東五反田1-6-3 (Windows OCR reads 〒 as 亍)
JA_POSTCODE = re.compile(r"^[〒亍]\s*(?:\d\s*){3}[-一]?\s*(?:\d\s*){4}")
# prefecture + city (神奈川県藤沢市, 東京都港区); 県 is Japanese only, 都 / 道 / 府 only in the four
# names below (Chinese: 成都市, 國道, 府前路)
JA_ADDR = re.compile(r"(?:東京都|北海道|大阪府|京都府|\S{1,3}県)[^\n]{1,8}?[市区町村郡]|丁目|番地")
# a Japanese card: two kana on a line (a lone ー is a misread dash), or words only Japanese cards
# use. Turns on the Japanese name rules.
JA_CARD = re.compile(r"[ぁ-ヺ][^\n]*?[ぁ-ヺ]|株式会社|有限会社|合同会社|取締役|[〒亍]\s*\d{3}")
# common Japanese surnames of two or three characters (one-character ones clash with Chinese)
JA_SURNAMES = set("""
佐藤 鈴木 高橋 田中 伊藤 渡辺 渡邊 渡邉 山本 中村 小林 加藤 吉田 山田 佐々木 山口 松本 井上 木村 斎藤 齋藤
斉藤 清水 山崎 池田 橋本 阿部 石川 山下 中島 石井 小川 前田 岡田 長谷川 藤田 後藤 近藤 村上 遠藤
青木 坂本 福田 太田 西村 藤井 金子 岡本 藤原 中野 三浦 原田 中川 松田 竹内 小野 田村 中山 和田 石田
森田 上田 内田 柴田 酒井 宮崎 横山 高木 安藤 宮本 大野 小島 谷口 今井 工藤 高田 増田 丸山 杉山 村田
大塚 新井 小山 平野 藤本 河野 上野 野口 武田 松井 千葉 岩崎 菅原 木下 久保 佐野 野村 松尾 市川 菊地
杉本 古川 大西 島田 水野 桜井 櫻井 高野 渡部 吉川 山内 西田 飯田 菊池 西川 小松 北村 安田 五十嵐 川口
平田 中田 久保田 服部 岩田 土屋 川崎 福島 本田 樋口 秋山 田口 永井 山中 中西 吉村 川上 石原 大橋
松岡 馬場 浜田 森本 星野 矢野 浅野 大久保 松下 吉岡 小池 野崎 片山 荒木 大谷 堀内
内藤 黒田 尾崎 望月 須藤 鎌田 小西 北川 大島 藤川 宮田 川村 野田 早川 竹田 本間 熊谷 長田 関口
""".split())
EN_ADDR_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"\bno\.?\s*\d",
        r"\b(?:rd|road|st|street|ave|avenue|blvd|boulevard|ln|lane|aly|alley|sec|section)\b\.?",
        r"\b(?:dist|district|city|county|township|town|village|hsiang|chiu|li)\b\.?",
        r"\btaiwan\b",
        r"r\.?\s?o\.?\s?c\b",
        r"\b\d+\s?f\b|\b(?:floor|fl|bldg|building|suite|ste|room|rm)\b",
        r"\b(?:taipei|taoyuan|taichung|tainan|kaohsiung|hsinchu|keelung|chiayi|changhua|"
        r"yunlin|pingtung|yilan|hualien|taitung|miaoli|nantou|penghu|kinmen|tokyo|osaka|"
        r"shanghai|beijing|shenzhen|hong kong|singapore)\b",
    )
]

EMAIL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._%+\-]*\s?@\s?[A-Za-z0-9\-]+(?:\s?\.\s?[A-Za-z0-9\-]+)+")
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s,，、]+"
    r"|(?<![A-Za-z0-9.\-@])[a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)*\."
    r"(?:com|net|org|tw|cn|jp|hk|io|co|biz|info|me|asia|edu|gov|ai|app|dev|shop|store)"
    r"(?:\.[a-z]{2})?(?:/[^\s]*)?(?![A-Za-z0-9])",
    re.I,
)
PHONE_RE = re.compile(
    r"(?<![0-9])(\+?\s?\(?\+?\d[\d\s\-.()]{5,}\d)(\s*(?:分機|轉|ext\.?|ex\.?|x|#)\s*(\d{1,6}))?",
    re.I,
)
PHONE_LABEL = re.compile(
    r"tel|phone|mobile|mob|cell|fax|direct|office|電話|傳|手機|行動|總機|專線|直撥|免付費|携[帯带]|直通|"
    r"(?<![a-z])[tfmpodc](?![a-z])",
    re.I,
)
TRAILING_LABEL = re.compile(
    r"(?:(?<![A-Za-z])(?:tel|phone|mobile|mob|cell|fax|direct|office)|電話|傳\S?|手機|行動|總機|專線|直撥|"
    r"携[帯带](?:番号|電話)?|直通|"
    r"(?<![A-Za-z])[tfmpodc](?=\s*[.:：]))\s*[.:：]?\s*$",
    re.I,
)
TAX_RE = re.compile(
    r"(?:[統统]\s*[一\-－]?\s*[編编]\s*[號号]?|unified business no\.?|ubn|tax\s*id|vat\s*no\.?)\s*[:：.]?\s*(\d{8})", re.I
)
LINE_RE = re.compile(  # "LINE D:" too: OCR drops the thin I now and then
    r"(?<![a-z])(?:line\s*(?:[il1]\s*)?d|line|賴)\s*[:：]\s*(@?[\w.\-]+)|(?<![a-z])line\s*[il1]d\s+(@?[\w.\-]+)", re.I
)
# a phone number with OCR letter look-alikes ("0933 222 III", "02-27O8-6512"). "|" is not one of
# them: on cards it separates numbers ("Tel 02-2345-6789 | Fax ...")
OCR_DIGITS = re.compile(r"(?<![A-Za-z])\+?\d[\d\s\-.()IlO]{4,}[\dIlO](?![A-Za-z@])")
# only a look-alike touching a digit, or a run of them ("III"); a lone letter between spaces stays
_LOOKALIKE_AT = re.compile(r"(?<=\d)[IlO]+|[IlO]+(?=\d)|[IlO]{2,}")
_LOOKALIKE = str.maketrans({"I": "1", "l": "1", "O": "0"})


def _fix_digits(m: re.Match) -> str:
    s = m.group()
    letters = sum(c in "IlO" for c in s)
    digits = sum(c.isdigit() for c in s)
    if not letters or digits < max(6, 2 * letters):
        return s
    return _LOOKALIKE_AT.sub(lambda x: x.group().translate(_LOOKALIKE), s)

LABEL_ONLY = re.compile(
    r"^(?:[\s:：.\-|/,，、()（）\[\]]|tel|phone|mobile|mob|cell|fax|e-?mail|mail|web|website|url|"
    r"line|id|地址|電話|傳\S?|手機|行動|信箱|電子郵件|網址|網站|總機|專線|分機|公司|直撥|免付費|"
    r"ext|[tfmepwdoac])*$",
    re.I,
)
ADDR_LABEL = re.compile(r"^(?:公司地址|通訊地址|地址|住址|廠址|address|addr|add|a)\s*[:：.]\s*|^(?:地址|住址|address)\s+", re.I)
GENERIC_LABEL = re.compile(r"^(?:姓名|職稱|公司|部門|name|title|company)\s*[:：]\s*", re.I)


# -------------------------------------------------------------------- helpers

def _has_title_zh(t: str) -> bool:
    return any(k in t for k in TITLE_KW_ZH)


# a line that is only the legal form (公益財団法人) names no company
LEGAL_FORM_ONLY = re.compile(r"^[\W一]*(?:公益|一般)?(?:財団|社団|財團|社團)法人[\W一]*$")  # 一: a misread dash


def _zh_company_score(t: str) -> int:
    if LEGAL_FORM_ONLY.match(t):
        return 0
    if any(k in t for k in ZH_COMPANY_STRONG):
        return 3
    if "会社" in t:  # 関連会社 in a job description is not the company
        return 1
    if len(t) >= 4 and any(k in t for k in ZH_COMPANY_WEAK):
        return 1
    return 0


def _en_company_score(t: str) -> int:
    if EN_COMPANY_STRONG.search(t):
        return 3
    if EN_COMPANY_WEAK.search(t) and len(t.split()) >= 2:
        return 1
    return 0


def _zh_addr_score(t: str) -> int:
    s = sum(1 for c in set(ZH_ADDR_CHARS) if c in t)
    if not re.search(r"[0-9一二三四五六七八九十]", t):
        s -= 2
    if re.match(r"^\d{3,6}", t):
        s += 1
    if JA_POSTCODE.match(t):
        s += 3
    s += 3 * len(JA_ADDR.findall(t))
    return s


def _is_en_address(t: str) -> bool:
    score = sum(1 for p in EN_ADDR_PATTERNS if p.search(t))
    has_digit = bool(re.search(r"\d", t))
    return (score >= 2 and has_digit) or score >= 3


def _zh_name_score(tok: str) -> float:
    n = len(tok)
    if not (2 <= n <= 4) or not all(is_cjk(c) for c in tok):
        return 0
    if n >= 3 and tok[:2] in SURNAMES_2:
        return 3
    if tok[0] in SURNAMES_1:
        return 2 if n in (2, 3) else 1
    return 0


def _ja_surname(tok: str) -> str:
    """The Japanese surname ``tok`` starts with ('' for none)."""
    return next((tok[:k] for k in (3, 2) if tok[:k] in JA_SURNAMES), "")


def _ja_name_score(tok: str) -> float:
    """A Japanese full name: a known surname + a one to three character given name (松本洋, 佐藤健太)."""
    sur = _ja_surname(tok)
    if not sur or not 1 <= len(tok) - len(sur) <= 3 or not all(is_cjk(c) for c in tok):
        return 0
    if tok[-1] in "町村区市都県府道丁目号番地階":  # 小川町 is a place, not a person
        return 0
    return 3


EN_NAME_RE = re.compile(r"^[A-Z][A-Za-z'\-]*\.?,?(?:[\s\-]+[A-Za-z][A-Za-z'\-]*\.?,?){1,3}$")


def _fix_name_case(n: str) -> str:
    return " ".join(w[:1].upper() + w[1:] if w.islower() else w for w in n.split())


def _is_en_name(t: str) -> bool:
    if not EN_NAME_RE.match(t) or len(t) > 40:
        return False
    if TITLE_RE_EN.search(t) or _en_company_score(t) or DEPT_RE_EN.search(t) or _is_en_address(t):
        return False
    return all(len(w) <= 15 for w in t.split())


def _split_phone_run(run: str) -> list[str]:
    """A run like '02-2345-6789 02-2345-6780' (two numbers, one space) -> two runs."""
    digits = re.sub(r"\D", "", run)
    limit = 15 if run.strip().startswith("+") else 11
    if len(digits) <= limit:
        return [run]
    out, cur = [], ""
    for tok in re.split(r"\s+", run.strip()):
        cur = f"{cur} {tok}".strip()
        d = re.sub(r"\D", "", cur)
        if (d.startswith("0") and len(d) >= 9) or len(d) >= 10:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _phone_kind(label: str, digits: str) -> str:
    lt = label.lower()
    if re.search(r"fax|傳|(?<![a-z])f(?![a-z])", lt):
        return "fax"
    if re.search(r"mobile|mob|cell|手機|行動|携[帯带]|(?<![a-z])[mc](?![a-z])", lt):
        return "mobile"
    if re.search(r"tel|phone|電話|總機|專線|直撥|office|direct|toll|免付費|(?<![a-z])[tpod](?![a-z])", lt):
        return "office"
    # Taiwan 09xx-xxx-xxx; Japan 070 / 080 / 090-xxxx-xxxx (+81 90-...)
    if digits.startswith("09") or re.fullmatch(r"(?:0|81)[789]0\d{8}", digits):
        return "mobile"
    return "office"


def _valid_phone(raw: str, digits: str, labelled: bool) -> bool:
    if raw.strip().startswith("+"):
        return 8 <= len(digits) <= 15
    if digits.startswith("0"):
        return 8 <= len(digits) <= 11
    return labelled and 7 <= len(digits) <= 8


# ---------------------------------------------------------------- extraction

def _extract_inline(t: str, r: dict) -> str:
    """Pull emails / urls / phones / tax id / LINE id out of a line; return what is left."""
    # OCR reads hyphens between digits as 一 / · / —, and @ as © or ®
    t = re.sub(r"(?<=\d)\s*[一－—–·•‧]\s*(?=\d)", "-", t)
    t = re.sub(r"(?<=\w)\s?[©®]\s?(?=\w+\s?\.\s?\w)", "@", t)

    def take_email(m):
        raw = re.sub(r"\s+", "", m.group())
        # the "E:" label glued on and misread as "EZ" ("EZyating@..."); case-sensitive on purpose
        raw = re.sub(r"^(?:E-?mail|E)[Z:;](?=[a-z0-9])", "", raw)
        raw = re.sub(r"^e-mail(?=[a-z0-9])", "", raw, flags=re.I)  # "e-mailgaran@...": the space dropped
        e = raw.strip(".").lower()
        if re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", e) and e not in r["emails"]:
            r["emails"].append(e)
        return " "

    t = EMAIL_RE.sub(take_email, t)

    m = TAX_RE.search(t)
    if m:
        r["tax_id"] = r["tax_id"] or m.group(1)
        t = t[: m.start()] + " " + t[m.end():]

    m = LINE_RE.search(t)
    if m:
        r["line_id"] = r["line_id"] or (m.group(1) or m.group(2))
        t = t[: m.start()] + " " + t[m.end():]

    def take_url(m):
        u = m.group().rstrip(".,;)")
        if not r["website"]:
            r["website"] = u
        return " "

    t = URL_RE.sub(take_url, t)

    t = OCR_DIGITS.sub(_fix_digits, t)
    # phones: walk the matches so the text before each one can serve as its label
    pieces, last = [], 0
    for m in PHONE_RE.finditer(t):
        label = t[last: m.start()]
        labelled = bool(PHONE_LABEL.search(label[-14:]))
        found = False
        for part in _split_phone_run(m.group(1)):
            raw = part.strip()
            if raw.count("(") != raw.count(")"):
                raw = raw.replace("(", "").replace(")", "").strip()
            digits = phone_digits(raw)
            if not _valid_phone(raw, digits, labelled):
                continue
            found = True
            ext = m.group(3) or ""
            if not any(p["digits"] == digits and p["ext"] == ext for p in r["phones"]):
                r["phones"].append({
                    "kind": _phone_kind(label[-14:], digits),
                    "number": re.sub(r"\s+", " ", raw),
                    "ext": ext,
                    "digits": digits,
                })
        pieces.append(TRAILING_LABEL.sub("", label) if found else label + m.group())
        last = m.end()
    pieces.append(t[last:])
    return " ".join(pieces)


def _is_keyword_token(t: str) -> bool:
    return _has_title_zh(t) or bool(DEPT_END.search(t)) or _zh_company_score(t) > 0


def _should_join(a: str, b: str, ja: bool = False) -> bool:
    """Re-join letter-spaced CJK text: '王 小 明' -> 王小明, '歐陽 志豪' -> 歐陽志豪, '經 理' -> 經理.
    ``ja``: a Japanese card, where names run longer ('宇 佐 川 浩 之', '松本 洋', '佐藤 健太')."""
    if not (all(is_cjk(c) for c in a) and all(is_cjk(c) for c in b)):
        return False
    if len(b) == 1 and len(a) <= (5 if ja else 3) and not _is_keyword_token(a):
        return True
    if ja and a in JA_SURNAMES and len(b) <= 3 and not _is_keyword_token(b):
        return True
    starts_like_name = a[:1] in SURNAMES_1 or a[:2] in SURNAMES_2
    return starts_like_name and len(a) + len(b) <= 4 and not _is_keyword_token(a) and not _is_keyword_token(b)


def _segments(text: str, ja: bool = False) -> list[str]:
    """Split a line into CJK and non-CJK segments; re-join spaced-out CJK names (王 小 明)."""
    segs: list[str] = []
    for part in re.split(r"\s*[|｜/／•·‧]\s*", text):
        for m in re.finditer(r"[^\x00-\x7f][^\x00-\x7f\s]*(?:\s+[^\x00-\x7f][^\x00-\x7f\s]*)*|[\x00-\x7f]+", part):
            s = m.group().strip(" ,，:：;")
            if not s:
                continue
            if any(is_cjk(c) for c in s):
                merged: list[str] = []
                for tok in s.split():
                    if merged and _should_join(merged[-1], tok, ja):
                        merged[-1] += tok
                    else:
                        merged.append(tok)
                segs.extend(merged)
            else:
                segs.append(s)
    return segs


def _kanji_piece(t: str) -> bool:
    return 1 <= len(t) <= 3 and all(is_cjk(c) and not 0x3040 <= ord(c) <= 0x30FF for c in t)         and not _is_keyword_token(t)


def _join_ja_name(lines: list[Line]) -> list[Line]:
    """A Japanese name printed with a wide gap (宇佐川　浩之) comes back as two boxes on one row;
    put them back together. Only short kanji pieces of the same size, side by side."""
    out: list[Line] = []
    for ln in lines:
        a = out[-1] if out else None
        t, ta = clean_line(ln.text), clean_line(a.text) if a else ""
        if (a and _kanji_piece(ta) and _kanji_piece(t)
                and max(a.h, ln.h) <= 1.4 * min(a.h, ln.h)
                and abs((a.y + a.h / 2) - (ln.y + ln.h / 2)) < 0.35 * min(a.h, ln.h)
                and 0 <= ln.x - (a.x + a.w) < 2.5 * max(a.h, ln.h)):
            out[-1] = Line(ta + t, a.x, min(a.y, ln.y), ln.x + ln.w - a.x, max(a.h, ln.h))
        else:
            out.append(ln)
    return out


def parse_card(lines: list[Line]) -> dict:
    r = empty_result()
    heights = [ln.h for ln in lines if clean_line(ln.text)] or [20.0]
    med_h = median(heights) or 20.0

    zh_titles: list[str] = []
    en_titles: list[str] = []
    depts: list[str] = []
    zh_companies: list[tuple[float, int, str]] = []
    en_companies: list[tuple[float, int, str]] = []
    zh_names: list[tuple[float, int, str]] = []
    en_names: list[tuple[float, int, str]] = []
    zh_fallback: list[tuple[float, int, str]] = []
    unplaced: list[tuple[float, int, str]] = []  # (relative height, line no, text) nobody claimed
    zh_addr: list[str] = []
    en_addr: list[str] = []
    extra: list[str] = []
    prev_kind = ""
    ja_post = ""  # a Japanese postcode on a line of its own, for the address below it
    ja = bool(JA_CARD.search("\n".join(clean_line(ln.text) for ln in lines)))
    if ja:
        lines = _join_ja_name(lines)

    for idx, ln in enumerate(lines):
        t = clean_line(ln.text)
        if not t:
            continue
        rel_h = ln.h / med_h
        rest = clean_line(_extract_inline(t, r))
        rest = GENERIC_LABEL.sub("", rest)
        if not rest or LABEL_ONLY.match(rest):
            prev_kind = ""
            continue

        # ---- address (whole line)
        addr_text = ADDR_LABEL.sub("", rest)
        has_label = addr_text != rest
        m = JA_POSTCODE.match(addr_text)
        if m and not addr_text[m.end():].strip():
            digits = re.sub(r"\D", "", addr_text)
            ja_post = f"〒{digits[:3]}-{digits[3:]}"
            prev_kind = ""
            continue
        if ascii_ratio(addr_text) >= 0.8:
            if _is_en_address(addr_text) or (has_label and re.search(r"\d", addr_text)):
                if prev_kind == "en_addr" and en_addr:
                    en_addr[-1] = f"{en_addr[-1].rstrip(',')}, {addr_text}"
                else:
                    en_addr.append(addr_text)
                prev_kind = "en_addr"
                continue
        else:
            if _zh_addr_score(addr_text) >= 3 or (has_label and _zh_addr_score(addr_text) >= 1):
                if prev_kind == "zh_addr" and zh_addr and not re.search(r"[市縣県]|東京都|北海道|大阪府|京都府", addr_text):
                    zh_addr[-1] += addr_text
                else:
                    zh_addr.append(f"{ja_post} {addr_text}" if ja_post else addr_text)
                    ja_post = ""
                prev_kind = "zh_addr"
                continue
            # second line of a wrapped address: "55號1樓", "3樓之2"
            if (prev_kind == "zh_addr" and zh_addr and len(addr_text) <= 16 and _zh_addr_score(addr_text) >= 1
                    and re.search(r"\d|[一二三四五六七八九十]", addr_text) and not _has_title_zh(addr_text)):
                zh_addr[-1] += addr_text
                continue
        prev_kind = ""

        # ---- company (whole line)
        # weak words (科技, 設計, Software...) only count when the line has no title in it
        if cjk_ratio(rest) >= 0.5:
            cs = _zh_company_score(rest)
            if cs >= 3 or (cs and not _has_title_zh(rest)):
                zh_companies.append((cs + rel_h, idx, rest))
                continue
        else:
            cs = _en_company_score(rest)
            if cs >= 3 or (cs and not TITLE_RE_EN.search(rest)):
                en_companies.append((cs + rel_h, idx, rest))
                continue

        # ---- name / title / department, segment by segment
        leftovers = []
        for seg in _segments(rest, ja):
            if any(is_cjk(c) for c in seg):
                m = DEPT_TITLE_SPLIT.match(seg)
                if m and ja and _has_title_zh(m.group(1)) and _has_title_zh(m.group(2)):
                    zh_titles.append(seg)  # 専務取締役グループ経営企画室長: two titles, keep it whole
                elif m and _has_title_zh(m.group(2)):
                    depts.append(m.group(1))
                    zh_titles.append(m.group(2))
                elif DEPT_END.search(seg) and len(seg) <= 15:
                    depts.append(seg)
                elif _has_title_zh(seg) and len(seg) <= 15:
                    zh_titles.append(seg)
                elif (ns := (ja and _ja_name_score(seg)) or _zh_name_score(seg)) > 0:
                    zh_names.append((ns + 3 * rel_h, idx, seg))
                elif 2 <= len(seg) <= (6 if ja else 4) and all(is_cjk(c) for c in seg):
                    zh_fallback.append((rel_h, idx, seg))
                    leftovers.append(seg)
                else:
                    leftovers.append(seg)
            else:
                tm = TITLE_RE_EN.search(seg)
                if tm and tm.start() > 0 and _is_en_name(seg[: tm.start()].strip(" ,-")):
                    # "David Wang CEO" -> name + title
                    en_names.append((3 * rel_h, idx, seg[: tm.start()].strip(" ,-")))
                    en_titles.append(seg[tm.start():].strip())
                elif tm:
                    en_titles.append(seg)
                elif DEPT_RE_EN.search(seg):
                    depts.append(seg)
                elif _is_en_name(seg):
                    # an ALL-CAPS line is more often a brand ("BRIGHT HARBOR") than a person
                    score = 3 * rel_h * (0.5 if seg.isupper() and len(seg.split()) >= 2 else 1.0)
                    en_names.append((score, idx, seg, rel_h))
                elif len(re.sub(r"[\W_]", "", seg)) >= 2:
                    leftovers.append(seg)
        if leftovers:
            extra.append(" ".join(leftovers))
            unplaced.append((rel_h, idx, " ".join(leftovers)))

    def best(cands):
        return max(cands, key=lambda c: (c[0], -c[1]))[2] if cands else ""

    r["name"] = best(zh_names)
    if not r["name"]:
        big = [c for c in zh_fallback if c[0] >= 1.3]
        r["name"] = best(big)
    if r["name"] and r["name"] in extra:
        extra.remove(r["name"])
    extra = [e for e in extra if e != r["name"]]
    r["name_en"] = _fix_name_case(best(en_names))
    r["company"] = best(zh_companies)
    r["company_en"] = best(en_companies)
    for cands, key in ((zh_companies, "company"), (en_companies, "company_en"), (en_names, "name_en")):
        for c in cands:
            if c[2] != r[key] and _fix_name_case(c[2]) != r[key]:
                extra.append(c[2])
    if not r["company"] and not r["company_en"]:
        # no 公司 / Co., Ltd. anywhere: the company is usually the biggest text left over
        # ("大樹咖啡", "BRIGHT HARBOR"). Losing English-name candidates count too.
        pool = unplaced + [(c[3] if len(c) > 3 else c[0] / 3, c[1], c[2])
                           for c in en_names if _fix_name_case(c[2]) != r["name_en"]]
        pool = [c for c in pool if c[0] >= 1.1 and c[2] != r["name"] and len(c[2]) >= 2
                and not re.search(r"\d|@", c[2])]
        guess = best(pool)
        if guess:
            r["company" if cjk_ratio(guess) >= 0.5 else "company_en"] = guess
            extra = [e for e in extra if e != guess]
    r["title"] = " / ".join(dict.fromkeys(zh_titles))
    r["title_en"] = " / ".join(dict.fromkeys(t[:1].upper() + t[1:] for t in en_titles))
    r["department"] = " / ".join(dict.fromkeys(depts))
    r["address"] = zh_addr[0] if zh_addr else ""
    r["address_en"] = en_addr[0] if en_addr else ""
    extra += zh_addr[1:] + en_addr[1:] + [ja_post]
    r["extra"] = "\n".join(dict.fromkeys(e for e in extra if e))
    for p in r["phones"]:
        p.pop("digits", None)
    return r


def parse_text(text: str) -> dict:
    """Convenience for tests / pasted text: one line per OCR line, equal heights."""
    return parse_card([Line(t) for t in text.splitlines()])


def combine(results: list[dict]) -> dict:
    """Merge the parsed fields of several sides of one card (front + back)."""
    out = empty_result()
    for r in results:
        for k in TEXT_FIELDS:
            if r.get(k) and not out[k]:
                out[k] = r[k]
            elif k == "extra" and r.get(k):
                out[k] = "\n".join(filter(None, [out[k], r[k]]))
        for e in r.get("emails", []):
            if e not in out["emails"]:
                out["emails"].append(e)
        for p in r.get("phones", []):
            d = phone_digits(p["number"])
            if not any(phone_digits(q["number"]) == d and q.get("ext", "") == p.get("ext", "") for q in out["phones"]):
                out["phones"].append(p)
    return out


__all__ = ["Line", "parse_card", "parse_text", "combine", "empty_result", "TEXT_FIELDS", "nfkc"]
