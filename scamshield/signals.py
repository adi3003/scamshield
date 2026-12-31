"""Rule-based red flags. Fast, free, explainable, and they work with no API key.

Each signal has a weight. The weights add up to a risk score; positive signs of a
genuine message (like "do not share this OTP") subtract from it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

URL_RE = re.compile(r"(?i)\b((?:https?://|www\.)[^\s<>\"']+|[a-z0-9-]+\.(?:ly|gd|xyz|top|click|icu|buzz|cyou|rest|"
                    r"in|com|net|org|co|info|online|site|link|live|app)/[^\s<>\"']*)")
SHORTENERS = {"bit.ly", "tinyurl.com", "cutt.ly", "is.gd", "t.ly", "rb.gy", "shorturl.at", "tiny.cc", "ow.ly",
              "rebrand.ly", "t.co", "goo.gl", "s.id"}
RISKY_TLDS = {"xyz", "top", "click", "icu", "buzz", "cyou", "rest", "live", "site", "link", "online", "info"}
BRANDS = ("sbi", "hdfc", "icici", "axis", "kotak", "paytm", "phonepe", "gpay", "amazon", "flipkart", "indiapost",
          "bses", "jvvnl", "tata", "airtel", "jio", "irctc", "incometax", "parivahan", "npci", "rbi", "bank")
OFFICIAL_DOMAINS = (
    "gov.in", "nic.in", "npci.org.in", "rbi.org.in",
    # banks and payments
    "sbi.co.in", "onlinesbi.sbi", "bank.sbi", "sbicard.com", "hdfcbank.com", "icicibank.com", "axisbank.com", "kotak.com", "idfcfirstbank.com",
    "yesbank.in", "pnbindia.in", "canarabank.com", "bankofbaroda.in", "indusind.com", "federalbank.co.in", "paytm.com", "phonepe.com", "tatacapital.com",
    "bajajfinserv.in",
    # shops, travel, phone, parcels, power
    "amazon.in", "amazon.com", "flipkart.com", "myntra.com", "swiggy.com", "zomato.com", "irctc.co.in", "airtel.in", "jio.com", "myvi.in",
    "bluedart.com", "delhivery.com", "dtdc.in", "fedex.com", "dhl.com", "tatapower.com", "bsesdelhi.com", "adanielectricity.com", "mahadiscom.in",
    # work and others
    "naukri.com", "linkedin.com", "google.com", "youtube.com", "microsoft.com", "zoom.us", "infosys.com", "tcs.com", "wipro.com",
)


@dataclass(frozen=True)
class Signal:
    id: str
    weight: int
    reason_en: str
    reason_hi: str
    patterns: tuple[re.Pattern[str], ...]


@dataclass(frozen=True)
class Hit:
    id: str
    weight: int
    quote: str
    reason_en: str
    reason_hi: str


def _rx(*parts: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.I) for p in parts)


def _near(first: str, second: str, gap: int) -> tuple[re.Pattern[str], ...]:
    """Both words close together, in any order. Hindi, Tamil and Telugu put the verb at the end, English in front."""
    return tuple(re.compile(rf"(?:{a})[^\n]{{0,{gap}}}?(?:{b})", re.I | re.S) for a, b in ((first, second), (second, first)))


# Words of several languages in Latin letters, the way people type them on a phone.
_PAY = r"\bpay\b|\bpaying|payment|\bfee\b|\bfees\b|charges?\b|\btax\b|\bgst\b|शुल्क|फ़ीस|फीस|टैक्स|भुगतान"
_AMOUNT = r"₹|\brs\b\.?|\binr\b|rupees|rupai|\btaka\b"
_LOSE = (r"block\w*|suspend\w*|\bband\b|bondho|freeze|frozen|deactivat\w*|restrict\w*|on hold|penalt\w*|legal action|service cut|locked|poduvom"
         r"|ब्लॉक|बंद")
_ID = r"\bkyc\b|\bpan\b|aadha?ar|आधार|केवाईसी"
_MOBILE = r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{4}\s?\d{5}(?!\d)"

SIGNALS: tuple[Signal, ...] = (
    Signal("PIN_TO_RECEIVE", 6, "Asks for UPI PIN or QR scan to RECEIVE money (a PIN only ever sends money)",
           "पैसे पाने के लिए PIN/QR माँगा गया है (PIN डालने से पैसे जाते हैं, आते नहीं)",
           _rx(r"(enter|daal\w*|dalo)\s+(your\s+|apna\s+)?(upi\s+)?pin\s+(to|ke\s+liye|aur)\s+(receive|get|paise|prapt)",
               r"(scan|स्कैन)\s+(this\s+|the\s+|ye\s+)?qr\b.{0,40}(receive|get|paise|payment\s+aa)",
               r"\bqr\s+(code\s+)?scan\b.{0,60}(receive|paise|payment\s+aa)",
               r"(accept|approve)\s+(the\s+|my\s+)?(collect\s+)?request\s+to\s+(receive|get)",
               r"pin\s+daal\w*\s+(aur|to)\s+paise")),
    Signal("REMOTE_ACCESS", 6, "Asks you to install a screen-sharing app", "स्क्रीन-शेयर ऐप इंस्टॉल करने को कहा गया है",
           _rx(r"\b(any\s?desk|team\s?viewer|quick\s?support|rust\s?desk|screen\s?shar\w*)\b")),
    Signal("CREDENTIAL_REQUEST", 4, "Asks you to share an OTP, PIN, CVV or password", "OTP/PIN/CVV/पासवर्ड माँगा गया है",
           _rx(r"(?<!not )(?<!never )(?<!don't )(?<!dont )\b(share|tell|send|give|provide|forward|bata\w*|bhej\w*|de\s?do)\b[^.\n]{0,25}\b(otp|pin|cvv|password)\b",
               r"\b(otp|pin|cvv)\b[^.\n]{0,20}\b(batao|bataiye|bhejo|bhejiye|share\s+karo|share\s+kare\b|bata\s+do)",
               r"\botp\b[^.\n]{0,30}\b(cheppandi|pampandi|pathva|deun|anuppu\w*|sollu\w*|share\s+kor\w*)",
               r"\bओटीपी\b.{0,20}(बताएं|बताओ|भेजें|भेजो)")),
    Signal("PERSONAL_DETAILS", 3, "Asks you to send PAN, Aadhaar or bank details in a message", "मैसेज में PAN, आधार या बैंक की जानकारी माँगी गई है",
           _rx(r"\b(send|share|provide|submit)\b[^.\n]{0,25}\b(pan|aadha?ar|bank\s+(account|details)|account\s+number|cancelled\s+cheque)\b",
               r"\b(pan|aadha?ar|bank\s+account|ifsc|account\s+number)\b[^.\n]{0,45}\b(share|send|bhej\w*|provide)\b(?!\s+(na|mat)\b)",
               r"(पैन|आधार|बैंक\s+विवरण)[^।\n]{0,40}भेज")),
    Signal("AUTHORITY_THREAT", 4, "Pretends to be police, CBI, customs, TRAI or courts and threatens you",
           "पुलिस/CBI/कस्टम/TRAI बनकर धमकी दी गई है",
           _rx(r"\b(cbi|narcotics\s+(department|bureau|control|officer)|enforcement\s+directorate|customs\s+(department|officer)|cyber\s+cell|"
               r"crime\s+branch|trai|mumbai\s+police|delhi\s+police)\b",
               r"\b(arrest\s+warrant|digital\s+arrest|money\s+laundering|illegal\s+parcel|drugs?\s+(found|in\s+your))\b",
               r"(गिरफ्तार|गिरफ़्तार|वारंट)")),
    Signal("APK_INSTALL", 4, "Asks you to install an app from a link (APK)", "लिंक से ऐप (APK) इंस्टॉल करने को कहा गया है",
           _rx(r"\.apk\b", r"\b(download|install)\b[^.\n]{0,30}\b(apk|app\s+from\s+(this|the)\s+link)\b")),
    Signal("SUSPICIOUS_LINK", 3, "Contains a shortened or lookalike link that hides the real website",
           "छोटा या नकली दिखने वाला लिंक है, असली वेबसाइट छिपाई गई है", ()),
    Signal("KYC_THREAT", 3, "Threatens to block your account over KYC/PAN", "KYC/PAN के नाम पर खाता बंद करने की धमकी",
           _rx(r"\b(kyc|pan\s+card|pan)\b[^.\n]{0,50}\b(expir\w*|pending|block\w*|suspend\w*|band|deactivat\w*)",
               r"\b(block\w*|suspend\w*|band|deactivat\w*)\b[^.\n]{0,50}\b(kyc|pan)\b",
               r"\b(update|complete)\s+(your\s+)?(kyc|pan)\b",
               r"\bkyc\s+update\s+(kare\w*|karo|now|immediately|here)",
               r"केवाईसी|KYC\s*अपडेट\s*(करें|करे)") + _near(_ID, _LOSE, 90)),
    Signal("ELECTRICITY_CUT", 3, "Threatens to cut your electricity tonight", "आज रात बिजली काटने की धमकी",
           _rx(r"\b(electricity|bijli|power)\b[^.\n]{0,60}\b(disconnect\w*|cut|kat|kaat\w*|band)\b",
               r"बिजली.{0,40}(कट|काट|बंद)")
           + _near(r"\b(electricity|power|current|light|lights|connection|supply|bill|meter)\b|कनेक्शन|बिजली",
                   r"turned\s+off|shut\s*down|disconnect\w*|\bpower\s+off\b|\bline\s+(cut|kete)|\b(light|supply|service)\s+cut\b|teesesta\w*|डिस्कनेक्ट|कट\s+जाएगा"
                   r"|keep\s+(the\s+)?lights\s+on", 110)),
    Signal("PRIZE", 3, "Says you won a prize or lottery", "इनाम/लॉटरी जीतने का दावा",
           _rx(r"\b(you\s+(have\s+)?won(?!['’]t)|jackpot|kbc|prize\s+money|congratulations.{0,40}won|jeet\s+(gaye|liya|chuke))\b",
               r"(इनाम|लॉटरी|जीत\s+(गए|लिया))")
           + _near(r"\b(prize|lottery|lucky\s+draw|winner|reward)\b|पुरस्कार", rf"\bclaim|{_PAY}|bank\s+transfer|भेजें", 70)),
    Signal("JOB_TASK", 3, "Offers easy money for simple online tasks", "आसान ऑनलाइन टास्क के बदले पैसे का लालच",
           _rx(r"\b(part[\s-]?time|work\s+from\s+home|ghar\s+baithe)\b[^.\n]{0,80}(\b(earn|income|kamaa?\w*|salary|rs\.?)\b|₹)",
               r"\b(lik(e|ing)|rat(e|ing)|review(ing)?)\s+(youtube\s+)?(videos?|hotels?|products?)\b",
               r"\b(prepaid|telegram)\s+tasks?\b",
               r"\b(earn|kamaa?\w*)\s+(₹|rs\.?|inr)?\s?\d[\d,]*(\s*(-|–|to)\s*\d[\d,]*)?\s*\+?\s*(daily|per\s+day|roz|rozana|a\s+day)")
           + _near(r"\b(daily|per\s+day|roz|roju|rozana|dainik)\b|रोज़|रोज",
                   r"\b(tasks?|likes?|liking|ratings?|reviews?|part[\s-]?time|sambathi\w*|sampadinch\w*|payout|kama\w*|kamva|easy\s+work)\b|कमा", 90)),
    Signal("INVESTMENT_PROMISE", 3, "Promises guaranteed or very high returns", "पक्के या बहुत ज़्यादा मुनाफे का वादा",
           _rx(r"\b(guaranteed|assured|fixed)\s+(returns?|profit)", r"\bdouble\s+(your\s+)?money\b",
               r"\b\d{1,3}\s?%\s+(daily|weekly|per\s+day|monthly)\s+(returns?|profit)",
               r"\b(vip|premium)\s+(stock|trading|ipo)\s+(group|tips)\b")),
    Signal("PARCEL_PROBLEM", 2, "Says a parcel is held and asks you to update address or pay a fee",
           "पार्सल रुका होने और पता/फीस अपडेट करने की बात",
           _rx(r"\b(parcel|package|shipment)\b[^.\n]{0,60}\b(held|on\s+hold|incomplete|could\s+not\s+be\s+delivered|"
               r"redeliver\w*|failed)\b")),
    Signal("CUSTOMS_FEE", 4, "Asks you to pay a customs or delivery fee for a parcel", "पार्सल के लिए कस्टम या डिलीवरी फीस माँगी गई है",
           _near(r"\bcustoms?\b|कस्टम(?!र)\w*|import\s+duty|duty\s+charges", rf"{_PAY}|{_AMOUNT}", 100)
           + _near(r"\b(parcel|package|packet|courier\w*|shipment|consignment|delivery)\b|पार्सल|पैकेज", _PAY, 90)),
    Signal("LOAN_BAIT", 4, "Offers a loan without papers, or wants a fee before the loan", "बिना कागज़ के लोन, या लोन से पहले फीस की माँग",
           _near(r"\bloan\b|लोन", r"(no|without|zero|any|0%)\s+(any\s+)?(documents?|paper\s*work)|documents?[^.\n]{0,15}(nahi|illa|lekunda|garaj)|bina\s+kisi|koi\s+document"
                 r"|(?<!zero )(?<!no )(processing|upfront|advance|insurance|verification)\s+\w*\s*(fee|charge|amount)|(?<!processing )\bfee\b|फ़ी|install", 110)),
    Signal("PAY_OR_ELSE", 2, "Says that something bad happens if you do not pay or act now", "पैसे न देने पर नुकसान की धमकी",
           _near(rf"{_PAY}|{_AMOUNT}|\bkyc\b|\bupdate\b|verify", r"\b(otherwise|or\s+else|varna|warna|illana|illavittal|ledante|leda|kattakapote|nahi\s+toh?|nahitar|nahi\s+tar)\b"
                 r"|\bor\s+(your|risk|it)\b|नहीं\s+तो|अन्यथा", 110)),
    Signal("PAY_ON_LINK", 3, "Asks you to pay or confirm on a website that is not a known official one", "अनजान वेबसाइट पर पैसे देने या पुष्टि करने को कहा गया है", ()),
    Signal("OTP_IN_TEXT", 2, "Brings an OTP and asks you to use it for something you did not start", "बिना माँगे OTP भेजकर इस्तेमाल करने को कहा गया है",
           _rx(r"\b(verify|confirm|provide|use)\b[^.\n]{0,40}\botp\s*:?\s*\d{4,8}", r"\botp\s*:?\s*\d{4,8}[^.\n]{0,30}\b(verify|confirm|enter|abhi|chahiye|reverse|avoid)\b",
               r"OTP\s*:?\s*\d{4,8}\s*(चाहिए|डालें)")),
    Signal("URGENCY", 2, "Creates panic with a deadline", "डर और जल्दबाज़ी पैदा की गई है",
           _rx(r"\b(immediately|urgent\w*|within\s+\d+\s+(hours?|hrs|minutes)|today\s+itself|tonight|last\s+warning|"
               r"final\s+notice|aaj\s+raat|turant|jaldi|asap|right\s+now|instantly|ventane|thvaraga|lavkar|lakar|seekiram|inru|eeroju|24\s+gh?ant\w*)\b",
               r"\bwill\s+be\s+(blocked|suspended|disconnected|deactivated|cancelled|frozen)\b",
               r"\b(limited\s+(seats|time|slots)|join\s+now|act\s+now)\b",
               r"(तुरंत|आज\s+रात|अंतिम\s+चेतावनी|अभी\s+संपर्क)")),
    Signal("FEE_REQUEST", 2, "Asks you to pay a fee or deposit first", "पहले फीस या डिपॉज़िट माँगी गई है",
           _rx(r"(?<!zero )(?<!no )\b(processing|registration|activation|release|clearance|redelivery|service|verification|insurance|advance|upfront)\s+(\w+\s+){0,2}(fees?|charges?)\b(?!\s+(um\s+)?(illa|nahi)\b)",
               r"\b(refundable\s+deposit|advance\s+payment|pay\s+(₹|rs\.?)\s?\d+\s+(to|for)\s+(claim|release|unlock))\b")),
    Signal("NEW_NUMBER_EMERGENCY", 3, "Unknown number claims to be family in an emergency",
           "अनजान नंबर से परिवार वाला बनकर इमरजेंसी में पैसे माँगे",
           _rx(r"\b(this\s+is\s+my\s+new\s+number|mera\s+naya\s+number|new\s+number\s+hai)\b",
               r"\b(papa|mummy|mom|dad|beta)\b[^.\n]{0,60}\b(accident|hospital|police|urgent|emergency)\b")),
    Signal("WRONG_TRANSFER", 3, "Claims money was sent to you by mistake and asks for it back",
           "गलती से पैसे भेजने का दावा करके वापस माँगे",
           _rx(r"\b(sent|transferred|bhej\s+diye)\b[^.\n]{0,40}\b(by\s+mistake|wrongly|galti\s+se)\b",
               r"\b(galti\s+se|by\s+mistake)\b[^.\n]{0,50}\b(paise|money|amount|bhej\s+diye|sent|transferred)\b",
               r"\b(wapas|return)\s+(kar\s+do|karo|kardo|kar\s+dijiye|it\s+please|the\s+money)\b")),
    Signal("CALL_THIS_NUMBER", 2, "Pushes you to call a personal mobile number", "किसी पर्सनल मोबाइल नंबर पर कॉल करने को कहा",
           _near(r"\b(call|dial|contact|helpline|whatsapp|sampark|phone|officer)\b|कॉल|संपर्क", _MOBILE, 35)),
    Signal("DEBIT_AND_CALL", 2, "Reports a payment and gives a mobile number to stop it", "पेमेंट का डर दिखाकर मोबाइल नंबर दिया गया है",
           _near(r"\b(debit\w*|withdraw\w*|deduct\w*|suspicious\s+activity)\b", _MOBILE, 160)),
    Signal("OFFICIAL_WAY", -2, "Sends you to the branch, the official app or an official website", "शाखा या आधिकारिक ऐप पर जाने को कहा गया है",
           _rx(r"\b(nearest|nearby|home|your|aapke|the)?\s*branch\b(?!\s+manager)", r"\bofficial\s+(mobile\s+)?app\b(?!\s+install)", r"\b(yono|axis\s+mobile|mobile\s+banking)\s+app\b",
               r"\b1800[\s‑-]?\d{3}")),
    Signal("PLANNED_WORK", -3, "Announces planned work on the power lines", "बिजली लाइन पर पहले से तय काम की सूचना",
           _rx(r"\b(maintenance|planned|scheduled|upgrade)\b|मेंटेनेंस|नियोजित|अपग्रेड|रखरखाव")),
    Signal("SAFE_OTP_NOTICE", -3, "Looks like a genuine OTP message (it warns you not to share it)",
           "असली OTP मैसेज जैसा लगता है (शेयर न करने की चेतावनी है)",
           _rx(r"\b(do\s+not|don'?t|never)\s+share\b[^.\n]{0,40}\b(otp|code|with\s+anyone)\b",
               r"(किसी\s+के\s+साथ\s+(भी\s+)?(साझा|शेयर)\s+न)",
               r"\bkisi\s+(ke\s+saath|ko|se)\b[^.\n]{0,20}\b(na|mat)\b")),
)

SIGNALS_BY_ID = {s.id: s for s in SIGNALS}


def extract_urls(text: str) -> list[str]:
    return [m.group(1).rstrip(".,)") for m in URL_RE.finditer(text)]


def _host(url: str) -> str:
    if not re.match(r"(?i)https?://", url):
        url = "http://" + url
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def official(url: str) -> bool:
    host = _host(url)
    return any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS)


def risky_link(url: str) -> bool:
    host = _host(url)
    if not host or official(url):
        return False
    if host in SHORTENERS or re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host):
        return True
    if host.rsplit(".", 1)[-1] in RISKY_TLDS:
        return True
    # brand name inside an unofficial domain: sbi-kyc-update.com, amazon-refund.in
    return any(b in host for b in BRANDS)


_ACT_ON_LINK = re.compile(rf"{_PAY}|{_AMOUNT}|\botp\b|\b(verify|confirm|claim|update|register|login|apply|install)\b|रजिस्टर|लॉगिन", re.I)


def find_signals(text: str) -> list[Hit]:
    hits: list[Hit] = []
    links = extract_urls(text)
    for sig in SIGNALS:
        if sig.id == "SUSPICIOUS_LINK":
            bad = [u for u in links if risky_link(u)]
            if bad:
                hits.append(Hit(sig.id, sig.weight, bad[0], sig.reason_en, sig.reason_hi))
            continue
        if sig.id == "PAY_ON_LINK":
            other = [u for u in links if not official(u) and not risky_link(u)]  # a risky link has its own points
            if other and _ACT_ON_LINK.search(text):
                hits.append(Hit(sig.id, sig.weight, other[0], sig.reason_en, sig.reason_hi))
            continue
        if sig.id == "OFFICIAL_WAY" and links and all(official(u) for u in links):
            hits.append(Hit(sig.id, sig.weight, links[0], sig.reason_en, sig.reason_hi))
            continue
        for pattern in sig.patterns:
            m = pattern.search(text)
            if m:
                hits.append(Hit(sig.id, sig.weight, m.group(0).strip(), sig.reason_en, sig.reason_hi))
                break
    return hits


def risk_score(hits: list[Hit]) -> int:
    return sum(h.weight for h in hits)


SCAM_THRESHOLD = 6
SUSPICIOUS_THRESHOLD = 3


def label_for(score: int) -> str:
    if score >= SCAM_THRESHOLD:
        return "scam"
    if score >= SUSPICIOUS_THRESHOLD:
        return "suspicious"
    return "safe"


# Which known pattern a strong signal points to (used when there is no LLM, and to seed retrieval).
SIGNAL_PATTERN: dict[str, str] = {
    "PIN_TO_RECEIVE": "upi_pin_to_receive",
    "REMOTE_ACCESS": "remote_access_support",
    "CREDENTIAL_REQUEST": "otp_sharing",
    "KYC_THREAT": "kyc_update_bank",
    "ELECTRICITY_CUT": "electricity_disconnection",
    "PRIZE": "lottery_prize",
    "JOB_TASK": "fake_job_task",
    "INVESTMENT_PROMISE": "investment_trading_group",
    "PARCEL_PROBLEM": "fake_delivery_parcel",
    "CUSTOMS_FEE": "fake_delivery_parcel",
    "LOAN_BAIT": "loan_app",
    "NEW_NUMBER_EMERGENCY": "family_emergency",
    "WRONG_TRANSFER": "wrong_transfer_refund",
}
