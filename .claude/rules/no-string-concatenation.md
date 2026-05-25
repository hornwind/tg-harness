# No String Concatenation with `+` Operator (CRITICAL)

Never use `+` to concatenate strings. Always use `fmt.Sprintf` or single string literals.

```go
// WRONG
path + ".md"
keyA + "->" + keyB
"prefix: " + err.Error()
"line one " +
    "line two"

// CORRECT
fmt.Sprintf("%s.md", path)
fmt.Sprintf("%s->%s", keyA, keyB)
fmt.Sprintf("prefix: %s", err.Error())
"line one\nline two"
```
