# Datasets

All eight come from the [UCI Machine Learning Repository](https://archive.ics.uci.edu), whose dataset pages
state the licence **Creative Commons Attribution 4.0 International (CC BY 4.0)** for each. Checked on
22 December 2026. None of the data is stored in this repository.

```bash
uv run python scripts/get_data.py all
```

The script checks a SHA-256 for every file it uses and stops if one differs. The checksums are in
`scripts/get_data.py`.

| name here | dataset and creators, as credited by UCI | rows used | changes made by the script |
|---|---|---|---|
| `churn` | Iranian Churn (no creators listed), [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) | 3,150 | column names tidied |
| `house_prices` | Real Estate Valuation, I-Cheng Yeh, [10.24432/C5J30W](https://doi.org/10.24432/C5J30W) | 414 | columns renamed; `location` made from latitude and longitude |
| `wholesale` | Wholesale customers, Margarida Cardoso, [10.24432/C5030X](https://doi.org/10.24432/C5030X) | 440 | column names tidied |
| `shuttle` | Statlog (Shuttle) (no creators listed), [10.24432/C5WS31](https://doi.org/10.24432/C5WS31) | 12,345 | official test file only; class 4 removed; class 1 is "no fault", the rest "fault" |
| `secom` | SECOM, Michael McCann and Adrian Johnston, [10.24432/C54305](https://doi.org/10.24432/C54305) | 1,567 | sensors named; dates in ISO form |
| `sms` | SMS Spam Collection, Tiago Almeida and José Hidalgo, [10.24432/C5CC84](https://doi.org/10.24432/C5CC84) | 5,574 | also split into a small labelled set, unlabelled messages and new messages |
| `bikes` | Bike Sharing, Hadi Fanaee-T, [10.24432/C5W894](https://doi.org/10.24432/C5W894) | 17,379 | date and hour joined into one timestamp |
| `bank` | Bank Marketing, S. Moro, P. Rita and P. Cortez, [10.24432/C5K306](https://doi.org/10.24432/C5K306) | 45,211 | none (`bank-full.csv`) |

The Boston housing data is not used. One of its columns is built from the share of Black residents, and
scikit-learn removed the dataset for that reason.
