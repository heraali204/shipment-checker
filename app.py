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

LABELS = {
    "invoice":      "Commercial Invoice",
    "packing_list": "Packing List",
    "awb":          "Air Waybill",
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
    en: str
    de: str


def _name_check(
    a: Optional[str], b: Optional[str],
    role_en: str, role_de: str,
    doc_a_en: str, doc_b_en: str,
    doc_a_de: str, doc_b_de: str,
) -> Check:
    if not a or not b:
        who_en = doc_a_en if not a else doc_b_en
        who_de = doc_a_de if not a else doc_b_de
        return Check(False,
            f"{role_en} name not found in {who_en}",
            f"{role_de} nicht gefunden in {who_de}")
    score = fuzz.token_sort_ratio(_normalize(a), _normalize(b))
    ok = score >= 90
    verb_en = "matches" if ok else "mismatch"
    verb_de = "stimmt überein" if ok else "stimmt nicht überein"
    return Check(ok,
        f"{role_en} name {verb_en} — '{a}' ({doc_a_en}) vs '{b}' ({doc_b_en}) — score {score}",
        f"{role_de} {verb_de} — '{a}' ({doc_a_de}) vs '{b}' ({doc_b_de}) — Score {score}")


def _awb_check_digit(awb_number: str) -> Check:
    digits = re.sub(r"\D", "", awb_number or "")
    if len(digits) < 8:
        return Check(False,
            f"AWB '{awb_number}' has fewer than 8 digits — cannot validate check digit",
            f"LFB '{awb_number}' hat weniger als 8 Ziffern — Prüfziffer nicht prüfbar")
    serial_str, check_digit = digits[-8:-1], int(digits[-1])
    expected = int(serial_str) % 7
    ok = expected == check_digit
    status_en = "valid" if ok else "invalid"
    status_de = "gültig" if ok else "ungültig"
    return Check(ok,
        f"AWB check digit {status_en} — serial {serial_str} mod 7 = {expected}, check digit {check_digit}",
        f"LFB-Prüfziffer {status_de} — Seriennummer {serial_str} mod 7 = {expected}, Prüfziffer {check_digit}")


def run_checks(inv: dict, pl: dict, awb: dict) -> list[Check]:
    checks: list[Check] = []

    # Name consistency across documents
    for role_en, role_de, field in [
        ("Shipper",   "Absender",  "shipper_name"),
        ("Consignee", "Empfänger", "consignee_name"),
    ]:
        checks.append(_name_check(
            inv.get(field), pl.get(field),
            role_en, role_de,
            "Invoice", "Packing List", "Rechnung", "Packliste",
        ))
        checks.append(_name_check(
            inv.get(field), awb.get(field),
            role_en, role_de,
            "Invoice", "AWB", "Rechnung", "Luftfrachtbrief",
        ))

    # Invoice line items sum to total
    inv_items = inv.get("line_items") or []
    total = inv.get("total")
    if total is not None and inv_items:
        s = round(sum((it.get("amount") or 0) for it in inv_items), 2)
        t = round(total, 2)
        d = abs(s - t)
        if d <= 0.01:
            checks.append(Check(True,
                f"Invoice line items sum to total — {s:,.2f} = {t:,.2f}",
                f"Rechnungspositionen ergeben die Gesamtsumme — {s:,.2f} = {t:,.2f}"))
        else:
            checks.append(Check(False,
                f"Invoice line items do not sum to total — sum {s:,.2f} ≠ total {t:,.2f} (difference {d:,.2f})",
                f"Rechnungspositionen ergeben nicht die Gesamtsumme — Summe {s:,.2f} ≠ Gesamt {t:,.2f} (Differenz {d:,.2f})"))

    # Pair invoice ↔ packing list items by description, then check quantities
    pl_items = list(pl.get("line_items") or [])
    available = list(range(len(pl_items)))

    for inv_it in inv_items:
        inv_desc = (inv_it.get("description") or "").strip()
        best_score, best_j = 0, -1
        for j in available:
            pl_desc = (pl_items[j].get("description") or "").strip()
            s = fuzz.token_sort_ratio(inv_desc.lower(), pl_desc.lower())
            if s > best_score:
                best_score, best_j = s, j

        if best_score >= 85 and best_j >= 0:
            pl_it = pl_items[best_j]
            available.remove(best_j)
            pl_desc = (pl_it.get("description") or "").strip()
            iq, pq = inv_it.get("quantity"), pl_it.get("quantity")
            if iq is not None and pq is not None:
                ok = abs(iq - pq) < 0.001
                verb_en = "matches" if ok else "mismatch"
                verb_de = "stimmt überein" if ok else "stimmt nicht überein"
                checks.append(Check(ok,
                    f"Quantity {verb_en} for '{inv_desc}' — Invoice {iq:g} vs Packing List {pq:g} ('{pl_desc}', score {best_score})",
                    f"Menge {verb_de} für '{inv_desc}' — Rechnung {iq:g} vs Packliste {pq:g} ('{pl_desc}', Score {best_score})"))
        else:
            checks.append(Check(False,
                f"Invoice item '{inv_desc}' has no match in Packing List (best score {best_score})",
                f"Rechnungsposition '{inv_desc}' hat keine Entsprechung in der Packliste (bester Score {best_score})"))

    for j in available:
        pl_desc = (pl_items[j].get("description") or "").strip()
        checks.append(Check(False,
            f"Packing List item '{pl_desc}' has no match in Invoice",
            f"Packlistenposition '{pl_desc}' hat keine Entsprechung in der Rechnung"))

    # Cartons vs AWB pieces
    cartons = pl.get("number_of_cartons")
    pieces  = awb.get("number_of_pieces")
    if cartons is not None and pieces is not None:
        ok = abs(cartons - pieces) < 0.001
        verb_en = "equal" if ok else "differ from"
        verb_de = "stimmen überein mit" if ok else "weichen ab von"
        checks.append(Check(ok,
            f"Cartons {verb_en} AWB pieces — Packing List {cartons:g} vs AWB {pieces:g}",
            f"Kartons {verb_de} LFB-Stückzahl — Packliste {cartons:g} vs LFB {pieces:g}"))
    else:
        who_en = "Packing List" if cartons is None else "AWB"
        who_de = "Packliste"    if cartons is None else "LFB"
        checks.append(Check(False,
            f"Number of cartons/pieces not found in {who_en}",
            f"Stückzahl nicht gefunden in {who_de}"))

    # Gross weight
    pl_gw  = pl.get("total_gross_weight_kg")
    awb_gw = awb.get("gross_weight_kg")
    if pl_gw is not None and awb_gw is not None:
        d = abs(pl_gw - awb_gw)
        if d < 0.01:
            checks.append(Check(True,
                f"Gross weight matches — Packing List {pl_gw:g} kg = AWB {awb_gw:g} kg",
                f"Bruttogewicht stimmt überein — Packliste {pl_gw:g} kg = LFB {awb_gw:g} kg"))
        else:
            checks.append(Check(False,
                f"Gross weight mismatch — Packing List {pl_gw:g} kg ≠ AWB {awb_gw:g} kg (difference {d:g} kg)",
                f"Bruttogewicht weicht ab — Packliste {pl_gw:g} kg ≠ LFB {awb_gw:g} kg (Differenz {d:g} kg)"))
    else:
        who_en = "Packing List" if pl_gw is None else "AWB"
        who_de = "Packliste"    if pl_gw is None else "LFB"
        checks.append(Check(False,
            f"Gross weight not found in {who_en}",
            f"Bruttogewicht nicht gefunden in {who_de}"))

    # AWB check digit
    checks.append(_awb_check_digit(awb.get("awb_number") or ""))

    return checks


# ── UI ───────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Shipment Checker", layout="centered")
st.title("Shipment Checker")
st.caption("Upload the three documents for one air shipment.")

col1, col2, col3 = st.columns(3)
with col1:
    invoice_file = st.file_uploader("Commercial Invoice", type="pdf", key="invoice")
with col2:
    packing_file = st.file_uploader("Packing List", type="pdf", key="packing")
with col3:
    awb_file = st.file_uploader("Air Waybill", type="pdf", key="awb")

uploads = {
    "invoice":      invoice_file,
    "packing_list": packing_file,
    "awb":          awb_file,
}

results: dict[str, dict] = {}

if any(uploads.values()):
    for doc_type, f in uploads.items():
        if f is None:
            continue
        st.divider()
        st.subheader(LABELS[doc_type])
        with st.spinner(f"Extracting {LABELS[doc_type]}..."):
            try:
                schema_json = json.dumps(SCHEMAS[doc_type].model_json_schema(), sort_keys=True)
                data = extract(f.read(), doc_type, MODEL, PROMPTS[doc_type], schema_json)
                results[doc_type] = data
                st.success("Extraction complete")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")

if set(results) == {"invoice", "packing_list", "awb"}:
    st.divider()
    st.subheader("Cross-Checks")
    checks = run_checks(results["invoice"], results["packing_list"], results["awb"])
    n_pass = sum(1 for c in checks if c.passed)
    n_fail = len(checks) - n_pass

    summary = (
        f"**{n_pass} checks passed, {n_fail} need review**  \n"
        f"**{n_pass} Prüfungen bestanden, {n_fail} zu überprüfen**"
    )
    (st.success if n_fail == 0 else st.warning)(summary)

    for c in checks:
        body = f"**{c.en}**  \n*{c.de}*"
        (st.success if c.passed else st.warning)(body)
