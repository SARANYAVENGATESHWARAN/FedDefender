# Benchmark-FORMAT sample files

These three CSVs reproduce the column layout and quirks (padded headers, `Infinity`, unmapped attack families) of
CICIDS2017, UNSW-NB15 and TON_IoT so you can try the loaders without a multi-GB download.

**They are generated, not real benchmark traffic. Never report results from them as benchmark results.**

    python run_demo.py --dataset ton_iot --paths data/samples/ton_iot_format_sample.csv --n-per-client 150
