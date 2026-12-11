# Sample runs

Each folder holds one real run against the live Adzuna API:

- `brief.json`: the structured brief (Pydantic `MarketBrief`)
- `brief.md`: the same brief as readable Markdown
- `interaction.json`: the original request, every pause, and the answers given
- `postings.json`: every posting analysed, with its URL and normalised pay, so each number in the brief can be traced

Runs:

- `01_clear_data_analyst_bangalore/`: a clear request that goes straight through (no questions)
- `02_ambiguous_engineer_texas/`: an ambiguous request that triggers the clarifying pause

Reproduce with:

```bash
python run.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_data_analyst_bangalore
python run.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_engineer_texas
```
