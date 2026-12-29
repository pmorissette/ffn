# Quickstart

Here is a quick rundown of ffn's capabilities. For a more complete guide, read
the source, or check out the [API docs](ffn.md).

To load prices without downloading market data, download {download}`test_data.csv <test_data.csv>`
and save it as `test_data.csv` in your working directory.

```python
import ffn

prices = ffn.get("dbc", provider="csv", path="test_data.csv")
print(prices["dbc"].head())
```

```{include} quickstart.md
```
