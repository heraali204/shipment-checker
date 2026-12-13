# Shipment Checker

**Live demo:** https://shipment-checker-hera.streamlit.app/

A prototype that checks whether the three documents for one air shipment agree with each other, so an operator only has to look at what actually needs attention.

## The problem

Freight forwarding operators get a commercial invoice, a packing list and an air waybill for every shipment, usually as PDFs by email. They compare them side by side and copy the data into their systems by hand.

Reading the documents is not the hard part. Most customs delays come from documents that don't match each other: a quantity on the invoice that differs from the packing list, or a weight on the packing list that differs from the air waybill. One avoidable customs hold can cost a small forwarder more than the profit on the shipment.

## What it does

1. The operator uploads the three PDFs for one air shipment.
2. Gemini reads each document and returns structured JSON, using a fixed schema per document type with numbers typed as numbers.
3. Plain Python rules cross-check the documents:
   - shipper and consignee names match across all three documents
   - invoice line items add up to the invoice total
   - quantity per item matches between invoice and packing list
   - number of cartons on the packing list matches the pieces on the air waybill
   - gross weight on the packing list matches the air waybill
   - the air waybill number has a valid check digit
4. Issues are shown first, each with both values and which documents they came from. Passed checks are collapsed.

The interface is available in English, German, Dutch and Polish.

## Design decisions

- **The LLM reads, the rules decide.** Gemini only extracts the data. Every match or mismatch is decided by deterministic code, so each result can be explained and tested.
- **Uncertain cases go to a person.** If an item can't be confidently paired between documents, it is flagged for review instead of guessed.
- **Built to avoid false alarms.** Real documents write the same thing differently ("Co., Ltd." vs "Company Limited", items in a different order). Names are compared after removing legal suffixes and punctuation, and items are paired by fuzzy matching on the description rather than by position. An operator who sees false alarms stops trusting the tool.
- **Each file goes to the model only once.** Extractions are cached, and the cache key includes the model, prompt and schema, so changing any of them triggers a fresh extraction.

## Out of scope for v1 (on purpose)

- Sea freight (bill of lading instead of air waybill)
- HS code classification
- Submitting declarations to customs systems such as ATLAS
- Weight tolerances: weights must match exactly for now; the right tolerance should be set with operators
- Translations reviewed by native speakers: Dutch and Polish are machine translated and would need checking by operators before real use

## Try it

Two sample sets are included. All companies and data in them are fictional.

- `samples/` has two planted problems: invoice quantity 500 vs packing list 450, and packing list gross weight 420 kg vs air waybill 402 kg. Expected result: 9 checks passed, 2 need review.
- `samples_clean/` is a correct shipment written differently on each document (different casing, legal suffixes, item order and wording). Expected result: all 11 checks passed.

## Run locally

```
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with your Gemini API key:

```
GEMINI_API_KEY = "your-key"
```

Then run:

```
streamlit run app.py
```

## Built with

Python, Streamlit, Gemini API (google-genai), Pydantic, RapidFuzz. Built with Claude Code.
