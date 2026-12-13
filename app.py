import json
from typing import Optional
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel


# ── Schemas ──────────────────────────────────────────────────────────────────

class InvoiceLineItem(BaseModel):
    description: Optional[str] = None
    hs_code: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class Invoice(BaseModel):
    shipper: Optional[str] = None
    consignee: Optional[str] = None
    invoice_number: Optional[str] = None
    line_items: list[InvoiceLineItem] = []
    total: Optional[float] = None


class PackingLineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None


class PackingList(BaseModel):
    shipper: Optional[str] = None
    consignee: Optional[str] = None
    line_items: list[PackingLineItem] = []
    number_of_cartons: Optional[float] = None
    total_net_weight_kg: Optional[float] = None
    total_gross_weight_kg: Optional[float] = None


class AirWaybill(BaseModel):
    awb_number: Optional[str] = None
    shipper: Optional[str] = None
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
        "For line items include description, HS code, quantity, unit price, and amount. "
        "Return numeric values for quantity, unit_price, amount, and total."
    ),
    "packing_list": (
        "Extract all fields from this packing list. "
        "For line items include description and quantity. "
        "Return numeric values for quantity, number_of_cartons, "
        "total_net_weight_kg, and total_gross_weight_kg."
    ),
    "awb": (
        "Extract all fields from this air waybill. "
        "Return numeric values for number_of_pieces and gross_weight_kg."
    ),
}

SCHEMAS = {
    "invoice": Invoice,
    "packing_list": PackingList,
    "awb": AirWaybill,
}


# ── Helper ───────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def extract(pdf_bytes: bytes, doc_type: str) -> dict:
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            PROMPTS[doc_type],
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SCHEMAS[doc_type],
        ),
    )
    return json.loads(response.text)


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
    "invoice": invoice_file,
    "packing_list": packing_file,
    "awb": awb_file,
}

labels = {
    "invoice": "Commercial Invoice",
    "packing_list": "Packing List",
    "awb": "Air Waybill",
}

if any(uploads.values()):
    for doc_type, uploaded_file in uploads.items():
        if uploaded_file is None:
            continue
        st.divider()
        st.subheader(labels[doc_type])
        with st.spinner(f"Extracting {labels[doc_type]}..."):
            try:
                data = extract(uploaded_file.read(), doc_type)
                st.success("Extraction complete")
                st.json(data)
            except Exception as e:
                st.error(f"Error: {e}")
