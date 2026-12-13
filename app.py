import json
from typing import Optional
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel


class LineItem(BaseModel):
    description: Optional[str] = None
    hs_code: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class Invoice(BaseModel):
    shipper: Optional[str] = None
    consignee: Optional[str] = None
    invoice_number: Optional[str] = None
    line_items: list[LineItem] = []
    total: Optional[float] = None


MODEL = "gemini-3.8-flash"

PROMPT = (
    "Extract all fields from this commercial invoice. "
    "For line items include description, HS code, quantity, unit price, and amount. "
    "Return numeric values for quantity, unit_price, amount, and total."
)

st.set_page_config(page_title="Shipment Checker", layout="centered")
st.title("Shipment Checker")
st.caption("Upload a commercial invoice PDF to extract key fields.")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:
    with st.spinner("Extracting fields with Gemini..."):
        try:
            client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

            response = client.models.generate_content(
                model=MODEL,
                contents=[
                    types.Part.from_bytes(
                        data=uploaded_file.read(),
                        mime_type="application/pdf",
                    ),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Invoice,
                ),
            )

            data = json.loads(response.text)
            st.success("Extraction complete")
            st.json(data)

        except Exception as e:
            st.error(f"Error: {e}")
