import json
import re
from dataclasses import dataclass
from typing import Optional

import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel
from rapidfuzz import fuzz


# ── Schemas ──────────────────────────────────────────────────────────────────

class InvoiceLineItem(BaseModel):
    description: Optional[str] = None
    hs_code: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class Invoice(BaseModel):
    shipper_name: Optional[str] = None
    shipper: Optional[str] = None
    consignee_name: Optional[str] = None
    consignee: Optional[str] = None
    invoice_number: Optional[str] = None
    line_items: list[InvoiceLineItem] = []
    total: Optional[float] = None


class PackingLineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None


class PackingList(BaseModel):
    shipper_name: Optional[str] = None
    shipper: Optional[str] = None
    consignee_name: Optional[str] = None
    consignee: Optional[str] = None
    line_items: list[PackingLineItem] = []
    number_of_cartons: Optional[float] = None
    total_net_weight_kg: Optional[float] = None
    total_gross_weight_kg: Optional[float] = None


class AirWaybill(BaseModel):
    awb_number: Optional[str] = None
    shipper_name: Optional[str] = None
    shipper: Optional[str] = None
    consignee_name: Optional[str] = None
    consignee: Optional[str] = None
    number_of_pieces: Optional[float] = None
    gross_weight_kg: Optional[float] = None
    airport_of_departure: Optional[str] = None
    airport_of_destination: Optional[str] = None


# ── Translations ──────────────────────────────────────────────────────────────
# To add a language: copy one block, change the values, add the key to this dict.

TRANSLATIONS: dict[str, dict[str, str]] = {
    "English": {
        "page_title":        "Shipment Checker",
        "caption":           "Upload the three documents for one air shipment.",
        "upload_invoice":    "Commercial Invoice",
        "upload_packing":    "Packing List",
        "upload_awb":        "Air Waybill",
        "extracting":        "Extracting {label}…",
        "extraction_ok":     "✓ {label} extracted",
        "error":             "Error: {e}",
        "checks_header":     "Cross-Checks",
        "summary_all_pass":  "All {n} checks passed",
        "summary_mixed":     "{n} checks passed · {f} need review",
        "passed_expander":   "{n} checks passed",
        "json_expander":     "Raw JSON — {label}",
        # document names used inside check messages
        "doc_invoice":       "Invoice",
        "doc_packing":       "Packing List",
        "doc_awb":           "AWB",
        # role names
        "role_shipper":      "Shipper",
        "role_consignee":    "Consignee",
        # check messages  ({placeholders} are filled in run_checks)
        "name_not_found":    "{role} name not found in {doc}",
        "name_match":        "{role} name matches — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — score {score}",
        "name_mismatch":     "{role} name mismatch — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — score {score}",
        "total_pass":        "Invoice line items sum to total — {s} = {t}",
        "total_fail":        "Invoice line items do not sum to total — sum {s} ≠ total {t} (difference {d})",
        "qty_match":         "Quantity matches for '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', score {score})",
        "qty_mismatch":      "Quantity mismatch for '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', score {score})",
        "unmatched_inv":     "Invoice item '{desc}' has no match in Packing List (best score {score})",
        "unmatched_pl":      "Packing List item '{desc}' has no match in Invoice",
        "cartons_match":     "Cartons equal AWB pieces — Packing List {cartons} vs AWB {pieces}",
        "cartons_mismatch":  "Cartons differ from AWB pieces — Packing List {cartons} vs AWB {pieces}",
        "cartons_missing":   "Number of cartons/pieces not found in {doc}",
        "gw_match":          "Gross weight matches — Packing List {pl_gw} kg = AWB {awb_gw} kg",
        "gw_mismatch":       "Gross weight mismatch — Packing List {pl_gw} kg ≠ AWB {awb_gw} kg (difference {d} kg)",
        "gw_missing":        "Gross weight not found in {doc}",
        "awb_missing":       "AWB number not found",
        "awb_too_short":     "AWB '{awb}' has fewer than 8 digits — cannot validate check digit",
        "awb_digit_valid":   "AWB check digit valid — serial {serial} mod 7 = {expected}, check digit {check}",
        "awb_digit_invalid": "AWB check digit invalid — serial {serial} mod 7 = {expected}, check digit {check}",
    },
    "German": {
        "page_title":        "Shipment Checker",
        "caption":           "Laden Sie die drei Dokumente für eine Luftfrachtsendung hoch.",
        "upload_invoice":    "Handelsrechnung",
        "upload_packing":    "Packliste",
        "upload_awb":        "Luftfrachtbrief",
        "extracting":        "{label} wird extrahiert…",
        "extraction_ok":     "✓ {label} extrahiert",
        "error":             "Fehler: {e}",
        "checks_header":     "Querprüfungen",
        "summary_all_pass":  "Alle {n} Prüfungen bestanden",
        "summary_mixed":     "{n} Prüfungen bestanden · {f} zu überprüfen",
        "passed_expander":   "{n} Prüfungen bestanden",
        "json_expander":     "JSON-Rohdaten — {label}",
        "doc_invoice":       "Rechnung",
        "doc_packing":       "Packliste",
        "doc_awb":           "LFB",
        "role_shipper":      "Absender",
        "role_consignee":    "Empfänger",
        "name_not_found":    "{role} nicht gefunden in {doc}",
        "name_match":        "{role} stimmt überein — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — Score {score}",
        "name_mismatch":     "{role} stimmt nicht überein — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — Score {score}",
        "total_pass":        "Rechnungspositionen ergeben die Gesamtsumme — {s} = {t}",
        "total_fail":        "Rechnungspositionen ergeben nicht die Gesamtsumme — Summe {s} ≠ Gesamt {t} (Differenz {d})",
        "qty_match":         "Menge stimmt überein für '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', Score {score})",
        "qty_mismatch":      "Mengenabweichung für '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', Score {score})",
        "unmatched_inv":     "Rechnungsposition '{desc}' hat keine Entsprechung in der Packliste (bester Score {score})",
        "unmatched_pl":      "Packlistenposition '{desc}' hat keine Entsprechung in der Rechnung",
        "cartons_match":     "Kartons stimmen mit LFB-Stückzahl überein — Packliste {cartons} vs LFB {pieces}",
        "cartons_mismatch":  "Kartons weichen von LFB-Stückzahl ab — Packliste {cartons} vs LFB {pieces}",
        "cartons_missing":   "Stückzahl nicht gefunden in {doc}",
        "gw_match":          "Bruttogewicht stimmt überein — Packliste {pl_gw} kg = LFB {awb_gw} kg",
        "gw_mismatch":       "Bruttogewicht weicht ab — Packliste {pl_gw} kg ≠ LFB {awb_gw} kg (Differenz {d} kg)",
        "gw_missing":        "Bruttogewicht nicht gefunden in {doc}",
        "awb_missing":       "Luftfrachtbriefnummer nicht gefunden",
        "awb_too_short":     "LFB '{awb}' hat weniger als 8 Ziffern — Prüfziffer nicht prüfbar",
        "awb_digit_valid":   "LFB-Prüfziffer gültig — Seriennummer {serial} mod 7 = {expected}, Prüfziffer {check}",
        "awb_digit_invalid": "LFB-Prüfziffer ungültig — Seriennummer {serial} mod 7 = {expected}, Prüfziffer {check}",
    },
    "Dutch": {
        "page_title":        "Shipment Checker",
        "caption":           "Upload de drie documenten voor één luchtvrachtzending.",
        "upload_invoice":    "Handelsfactuur",
        "upload_packing":    "Paklijst",
        "upload_awb":        "Luchtvrachtbrief",
        "extracting":        "{label} wordt geëxtraheerd…",
        "extraction_ok":     "✓ {label} geëxtraheerd",
        "error":             "Fout: {e}",
        "checks_header":     "Kruiscontroles",
        "summary_all_pass":  "Alle {n} controles geslaagd",
        "summary_mixed":     "{n} controles geslaagd · {f} vereisen aandacht",
        "passed_expander":   "{n} controles geslaagd",
        "json_expander":     "Ruwe JSON — {label}",
        "doc_invoice":       "Factuur",
        "doc_packing":       "Paklijst",
        "doc_awb":           "LVB",
        "role_shipper":      "Afzender",
        "role_consignee":    "Geadresseerde",
        "name_not_found":    "{role} niet gevonden in {doc}",
        "name_match":        "{role} komt overeen — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — score {score}",
        "name_mismatch":     "{role} komt niet overeen — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — score {score}",
        "total_pass":        "Factuurregels komen overeen met het totaal — {s} = {t}",
        "total_fail":        "Factuurregels komen niet overeen met het totaal — som {s} ≠ totaal {t} (verschil {d})",
        "qty_match":         "Hoeveelheid klopt voor '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', score {score})",
        "qty_mismatch":      "Hoeveelheidsverschil voor '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', score {score})",
        "unmatched_inv":     "Factuurregel '{desc}' heeft geen overeenkomst in de paklijst (beste score {score})",
        "unmatched_pl":      "Paklijstregel '{desc}' heeft geen overeenkomst in de factuur",
        "cartons_match":     "Dozen komen overeen met LVB-stuks — Paklijst {cartons} vs LVB {pieces}",
        "cartons_mismatch":  "Dozen komen niet overeen met LVB-stuks — Paklijst {cartons} vs LVB {pieces}",
        "cartons_missing":   "Aantal dozen/stuks niet gevonden in {doc}",
        "gw_match":          "Bruttogewicht klopt — Paklijst {pl_gw} kg = LVB {awb_gw} kg",
        "gw_mismatch":       "Bruttogewicht verschilt — Paklijst {pl_gw} kg ≠ LVB {awb_gw} kg (verschil {d} kg)",
        "gw_missing":        "Bruttogewicht niet gevonden in {doc}",
        "awb_missing":       "Luchtvrachtbriefnummer niet gevonden",
        "awb_too_short":     "LVB '{awb}' heeft minder dan 8 cijfers — controlecijfer kan niet worden gevalideerd",
        "awb_digit_valid":   "LVB-controlecijfer geldig — serienummer {serial} mod 7 = {expected}, controlecijfer {check}",
        "awb_digit_invalid": "LVB-controlecijfer ongeldig — serienummer {serial} mod 7 = {expected}, controlecijfer {check}",
    },
    "Polish": {
        "page_title":        "Shipment Checker",
        "caption":           "Prześlij trzy dokumenty dla jednej przesyłki lotniczej.",
        "upload_invoice":    "Faktura handlowa",
        "upload_packing":    "Lista pakowania",
        "upload_awb":        "List lotniczy",
        "extracting":        "Przetwarzanie: {label}…",
        "extraction_ok":     "✓ {label} przetworzone",
        "error":             "Błąd: {e}",
        "checks_header":     "Kontrole krzyżowe",
        "summary_all_pass":  "Wszystkie {n} kontrole zaliczone",
        "summary_mixed":     "Zaliczono {n} kontrole · {f} wymagają uwagi",
        "passed_expander":   "Zaliczono {n} kontrole",
        "json_expander":     "Surowy JSON — {label}",
        "doc_invoice":       "Faktura",
        "doc_packing":       "Lista pakowania",
        "doc_awb":           "LL",
        "role_shipper":      "Nadawca",
        "role_consignee":    "Odbiorca",
        "name_not_found":    "Nazwa {role} nie znaleziona w {doc}",
        "name_match":        "Nazwa {role} zgodna — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — wynik {score}",
        "name_mismatch":     "Nazwa {role} niezgodna — '{a}' ({doc_a}) vs '{b}' ({doc_b}) — wynik {score}",
        "total_pass":        "Pozycje faktury sumują się do kwoty całkowitej — {s} = {t}",
        "total_fail":        "Pozycje faktury nie sumują się do kwoty całkowitej — suma {s} ≠ łącznie {t} (różnica {d})",
        "qty_match":         "Ilość zgodna dla '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', wynik {score})",
        "qty_mismatch":      "Niezgodność ilości dla '{desc}' — {doc_inv} {iq} vs {doc_pl} {pq} ('{pl_desc}', wynik {score})",
        "unmatched_inv":     "Pozycja faktury '{desc}' nie ma odpowiednika na liście pakowania (najlepszy wynik {score})",
        "unmatched_pl":      "Pozycja listy pakowania '{desc}' nie ma odpowiednika na fakturze",
        "cartons_match":     "Kartony zgodne ze sztukami LL — Lista pakowania {cartons} vs LL {pieces}",
        "cartons_mismatch":  "Kartony niezgodne ze sztukami LL — Lista pakowania {cartons} vs LL {pieces}",
        "cartons_missing":   "Liczba kartonów/sztuk nie znaleziona w {doc}",
        "gw_match":          "Waga brutto zgodna — Lista pakowania {pl_gw} kg = LL {awb_gw} kg",
        "gw_mismatch":       "Niezgodność wagi brutto — Lista pakowania {pl_gw} kg ≠ LL {awb_gw} kg (różnica {d} kg)",
        "gw_missing":        "Waga brutto nie znaleziona w {doc}",
        "awb_missing":       "Numer listu lotniczego nie znaleziony",
        "awb_too_short":     "LL '{awb}' ma mniej niż 8 cyfr — nie można zweryfikować cyfry kontrolnej",
        "awb_digit_valid":   "Cyfra kontrolna LL prawidłowa — numer seryjny {serial} mod 7 = {expected}, cyfra kontrolna {check}",
        "awb_digit_invalid": "Cyfra kontrolna LL nieprawidłowa — numer seryjny {serial} mod 7 = {expected}, cyfra kontrolna {check}",
    },
}


# ── Config ───────────────────────────────────────────────────────────────────

MODEL = "gemini-3.8-flash"

PROMPTS = {
    "invoice": (
        "Extract all fields from this commercial invoice. "
        "shipper and consignee should contain the full contact details including address. "
        "shipper_name and consignee_name should contain only the company name, without address. "
        "For line items include description, HS code, quantity, unit price, and amount. "
        "Return numeric values for quantity, unit_price, amount, and total."
    ),
    "packing_list": (
        "Extract all fields from this packing list. "
        "shipper and consignee should contain the full contact details including address. "
        "shipper_name and consignee_name should contain only the company name, without address. "
        "For line items include description and quantity. "
        "Return numeric values for quantity, number_of_cartons, "
        "total_net_weight_kg, and total_gross_weight_kg."
    ),
    "awb": (
        "Extract all fields from this air waybill. "
        "shipper and consignee should contain the full contact details including address. "
        "shipper_name and consignee_name should contain only the company name, without address. "
        "Return numeric values for number_of_pieces and gross_weight_kg."
    ),
}

SCHEMAS = {
    "invoice":      Invoice,
    "packing_list": PackingList,
    "awb":          AirWaybill,
}

# Maps doc_type key → translation key for the document label
DOC_LABEL_KEYS = {
    "invoice":      "upload_invoice",
    "packing_list": "upload_packing",
    "awb":          "upload_awb",
}

# Maps doc_type key → translation key for the short doc name used in check messages
DOC_SHORT_KEYS = {
    "invoice":      "doc_invoice",
    "packing_list": "doc_packing",
    "awb":          "doc_awb",
}


# ── Extraction ────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def extract(pdf_bytes: bytes, doc_type: str, model: str, prompt: str, schema_json: str) -> dict:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SCHEMAS[doc_type],
        ),
    )
    return json.loads(response.text)


# ── Cross-checks ──────────────────────────────────────────────────────────────

LEGAL_SUFFIXES = {
    "co", "ltd", "gmbh", "inc", "corp", "llc", "srl", "bv", "ag", "sa",
    "pty", "limited", "company", "incorporated", "group", "holdings",
}


def _normalize(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^\w\s]", " ", name)
    return " ".join(w for w in name.split() if w not in LEGAL_SUFFIXES).strip()


@dataclass
class Check:
    passed: bool
    msg: str


def _name_check(
    a: Optional[str], b: Optional[str],
    role_key: str, doc_a_key: str, doc_b_key: str,
    t: dict,
) -> Check:
    role, doc_a, doc_b = t[role_key], t[doc_a_key], t[doc_b_key]
    if not a or not b:
        who = doc_a if not a else doc_b
        return Check(False, t["name_not_found"].format(role=role, doc=who))
    score = fuzz.token_sort_ratio(_normalize(a), _normalize(b))
    ok = score >= 90
    key = "name_match" if ok else "name_mismatch"
    return Check(ok, t[key].format(role=role, a=a, doc_a=doc_a, b=b, doc_b=doc_b, score=score))


def _awb_check_digit(awb_number: str, t: dict) -> Check:
    if not awb_number:
        return Check(False, t["awb_missing"])
    digits = re.sub(r"\D", "", awb_number)
    if len(digits) < 8:
        return Check(False, t["awb_too_short"].format(awb=awb_number))
    serial_str, check_digit = digits[-8:-1], int(digits[-1])
    expected = int(serial_str) % 7
    ok = expected == check_digit
    key = "awb_digit_valid" if ok else "awb_digit_invalid"
    return Check(ok, t[key].format(serial=serial_str, expected=expected, check=check_digit))


def run_checks(inv: dict, pl: dict, awb: dict, t: dict) -> list[Check]:
    checks: list[Check] = []
    doc_inv, doc_pl, doc_awb = t["doc_invoice"], t["doc_packing"], t["doc_awb"]

    # Name consistency across documents
    for role_key, field in [
        ("role_shipper",   "shipper_name"),
        ("role_consignee", "consignee_name"),
    ]:
        checks.append(_name_check(inv.get(field), pl.get(field),  role_key, "doc_invoice", "doc_packing", t))
        checks.append(_name_check(inv.get(field), awb.get(field), role_key, "doc_invoice", "doc_awb",     t))

    # Invoice line items sum to total
    inv_items = inv.get("line_items") or []
    total = inv.get("total")
    if total is not None and inv_items:
        s = round(sum((it.get("amount") or 0) for it in inv_items), 2)
        tv = round(total, 2)
        d = abs(s - tv)
        key = "total_pass" if d <= 0.01 else "total_fail"
        checks.append(Check(d <= 0.01, t[key].format(s=f"{s:,.2f}", t=f"{tv:,.2f}", d=f"{d:,.2f}")))

    # Pair invoice ↔ packing list items by description, then check quantities
    pl_items = list(pl.get("line_items") or [])
    available = list(range(len(pl_items)))

    for inv_it in inv_items:
        inv_desc = (inv_it.get("description") or "").strip()
        best_score, best_j = 0, -1
        for j in available:
            sc = fuzz.token_sort_ratio(inv_desc.lower(), (pl_items[j].get("description") or "").lower())
            if sc > best_score:
                best_score, best_j = sc, j

        if best_score >= 85 and best_j >= 0:
            pl_it = pl_items[best_j]
            available.remove(best_j)
            pl_desc = (pl_it.get("description") or "").strip()
            iq, pq = inv_it.get("quantity"), pl_it.get("quantity")
            if iq is not None and pq is not None:
                ok = abs(iq - pq) < 0.001
                key = "qty_match" if ok else "qty_mismatch"
                checks.append(Check(ok, t[key].format(
                    desc=inv_desc, doc_inv=doc_inv, iq=f"{iq:g}",
                    doc_pl=doc_pl, pq=f"{pq:g}", pl_desc=pl_desc, score=best_score,
                )))
        else:
            checks.append(Check(False, t["unmatched_inv"].format(desc=inv_desc, score=best_score)))

    for j in available:
        pl_desc = (pl_items[j].get("description") or "").strip()
        checks.append(Check(False, t["unmatched_pl"].format(desc=pl_desc)))

    # Cartons vs AWB pieces
    cartons = pl.get("number_of_cartons")
    pieces  = awb.get("number_of_pieces")
    if cartons is not None and pieces is not None:
        ok = abs(cartons - pieces) < 0.001
        key = "cartons_match" if ok else "cartons_mismatch"
        checks.append(Check(ok, t[key].format(cartons=f"{cartons:g}", pieces=f"{pieces:g}")))
    else:
        who = doc_pl if cartons is None else doc_awb
        checks.append(Check(False, t["cartons_missing"].format(doc=who)))

    # Gross weight
    pl_gw  = pl.get("total_gross_weight_kg")
    awb_gw = awb.get("gross_weight_kg")
    if pl_gw is not None and awb_gw is not None:
        d = abs(pl_gw - awb_gw)
        ok = d < 0.01
        key = "gw_match" if ok else "gw_mismatch"
        checks.append(Check(ok, t[key].format(pl_gw=f"{pl_gw:g}", awb_gw=f"{awb_gw:g}", d=f"{d:g}")))
    else:
        who = doc_pl if pl_gw is None else doc_awb
        checks.append(Check(False, t["gw_missing"].format(doc=who)))

    # AWB check digit
    checks.append(_awb_check_digit(awb.get("awb_number") or "", t))

    return checks


# ── UI ───────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Shipment Checker", layout="centered")

lang = st.sidebar.selectbox("Language", list(TRANSLATIONS.keys()))
t = TRANSLATIONS[lang]

st.title(t["page_title"])
st.caption(t["caption"])

col1, col2, col3 = st.columns(3)
with col1:
    invoice_file = st.file_uploader(t["upload_invoice"], type="pdf", key="invoice")
with col2:
    packing_file = st.file_uploader(t["upload_packing"], type="pdf", key="packing")
with col3:
    awb_file = st.file_uploader(t["upload_awb"], type="pdf", key="awb")

uploads = {
    "invoice":      invoice_file,
    "packing_list": packing_file,
    "awb":          awb_file,
}

# Extraction
results: dict[str, dict] = {}
for doc_type, f in uploads.items():
    if f is None:
        continue
    label = t[DOC_LABEL_KEYS[doc_type]]
    with st.spinner(t["extracting"].format(label=label)):
        try:
            schema_json = json.dumps(SCHEMAS[doc_type].model_json_schema(), sort_keys=True)
            data = extract(f.read(), doc_type, MODEL, PROMPTS[doc_type], schema_json)
            results[doc_type] = data
            st.caption(t["extraction_ok"].format(label=label))
        except Exception as e:
            st.error(t["error"].format(e=e))

# Results — only shown when all three documents are extracted
if set(results) == {"invoice", "packing_list", "awb"}:
    st.divider()
    st.subheader(t["checks_header"])

    checks = run_checks(results["invoice"], results["packing_list"], results["awb"], t)
    n_pass = sum(1 for c in checks if c.passed)
    n_fail = len(checks) - n_pass

    # Summary
    if n_fail == 0:
        st.success(f"**{t['summary_all_pass'].format(n=n_pass)}**")
    else:
        st.warning(f"**{t['summary_mixed'].format(n=n_pass, f=n_fail)}**")

    # Issues
    for c in checks:
        if not c.passed:
            st.warning(c.msg)

    # Passed checks (collapsed)
    if n_pass:
        with st.expander(t["passed_expander"].format(n=n_pass)):
            for c in checks:
                if c.passed:
                    st.success(c.msg)

    # Raw JSON (collapsed, one expander per document)
    st.divider()
    for doc_type in ("invoice", "packing_list", "awb"):
        label = t[DOC_LABEL_KEYS[doc_type]]
        with st.expander(t["json_expander"].format(label=label)):
            st.json(results[doc_type])
