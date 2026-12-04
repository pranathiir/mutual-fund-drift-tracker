# Monthly AMC portfolio disclosures

Put each month's AMC portfolio statements in a folder named `YYYY-MM`:

```
data/disclosures/
  2025-10/  hdfc.xlsx  sbi.xlsx  ...
  2025-11/  ...
```

* Accepts `.xlsx`, `.xls`, `.csv` and `.zip` of those. The **folder name sets the month**, so files can't be mixed up.
* Where to get them: AMFI's *Portfolio Disclosure* page links to each AMC's monthly portfolio statement
  (published by about the 10th of the following month).
* Check what the parser sees in a file:  `python -m src.ingest --list-schemes data/disclosures/2025-11/hdfc.xlsx`
* If a tracked fund is reported "not found", adjust its `match` phrases in `config/funds.yaml`.
* Commit these files if you want a hosted deployment to rebuild its database from them.
