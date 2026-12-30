# Quickstart

Here is a quick rundown of ffn's capabilities. For a more complete guide, read
the source, or check out the [API docs](ffn.md).

```{include} quickstart.md
---
end-before: The main method for data retrieval
---
```

Use {py:func}`ffn.get <ffn.data.get>` to load prices into a pandas DataFrame from the provider you choose.

To load prices without downloading market data, download {download}`test_data.csv <test_data.csv>`
and save it as `test_data.csv` in your working directory.

```python
import ffn

prices = ffn.get("dbc", provider="csv", path="test_data.csv")
print(prices["dbc"].head())
```

```{include} quickstart.md
---
start-after: for further manipulation.
---
```
