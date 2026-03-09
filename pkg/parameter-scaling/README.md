# Parameter Scaling

Configurable scaling algorithms for dynamically adjusting LLM parameters based on context utilization.

## Overview

As conversation context fills up, LLMs may experience quality degradation including repetition loops, hallucinations, and incoherence. This library provides configurable algorithms to dynamically adjust parameters (temperature, frequency penalty, presence penalty, top_p) based on current context utilization.

## Context Utilization

The fundamental metric for all scaling calculations:

```
U = CurrentTokens / MaxTokens
```

Where U is clamped to [0.0, 1.0].

## Interface

All scalers implement the `ParameterScaler` interface:

```go
type ParameterScaler interface {
    Scale(startVal, endVal, utilization float64) float64
}
```

## Available Scalers

### LinearScaler

Uniform transition from startVal to endVal. At 50% utilization, returns the midpoint.

**Formula:** `V = startVal + (endVal - startVal) * utilization`

**Use case:** Temperature - smoothly reduce creativity as context fills.

```go
scaler := &parameterscaling.LinearScaler{}
temp := scaler.Scale(1.0, 0.5, 0.75)  // Returns 0.625
```

### PowerScaler

Polynomial scaling (quadratic, cubic) that stays near startVal longer, then accelerates toward endVal.

**Formula:** `V = startVal + (endVal - startVal) * utilization^Degree`

**Use case:** Frequency/Presence penalty - allow natural speech early, aggressively prevent repetition when saturated.

```go
scaler := &parameterscaling.PowerScaler{Degree: 3.0}
freq := scaler.Scale(0.0, 1.5, 0.75)  // Returns ~0.633
```

**Recommended degrees:**
- 2.0: Quadratic - moderate acceleration
- 3.0: Cubic - aggressive spike at 90%+

### SigmoidScaler

S-curve for smooth two-state transitions. Stays flat near startVal, transitions rapidly around midpoint, then flattens near endVal.

**Formula:** `V = startVal + (endVal - startVal) / (1 + e^(-steepness * (utilization - midpoint)))`

**Use case:** Two-state behavior ("free conversation" -> "strict economy mode") without abrupt changes.

```go
scaler := &parameterscaling.SigmoidScaler{
    Steepness: 12.0,
    Midpoint:  0.75,
}
val := scaler.Scale(0.0, 1.2, 0.75)  // Returns 0.6 (midpoint)
```

**Recommended values:**
- Steepness 10-12: Moderate transition
- Steepness 15-20: Sharp transition
- Midpoint 0.75: Late transition
- Midpoint 0.80: Very late transition

### ThresholdScaler

Piecewise scaling with hard triggers. Uses startVal below low threshold, endVal above high threshold, and linear interpolation between.

**Use case:** Maximum predictability, easiest to debug.

```go
scaler := &parameterscaling.ThresholdScaler{
    LowThreshold:  0.60,
    HighThreshold: 0.90,
}
val := scaler.Scale(0.0, 1.0, 0.75)  // Returns 0.5
```

## Recommended Profiles

### Conservative Profile (Safe, Predictable)

Best for production systems where reliability is critical.

| Parameter | Scaler | Config | Start | End |
|-----------|--------|--------|-------|-----|
| Temperature | Linear | - | 1.0 | 0.5 |
| Frequency Penalty | Threshold | Low: 0.60, High: 0.90 | 0.0 | 1.0 |
| Presence Penalty | Threshold | Low: 0.70, High: 0.95 | 0.0 | 0.8 |

### Balanced Profile (Recommended Default)

Good balance between natural conversation and quality protection.

| Parameter | Scaler | Config | Start | End |
|-----------|--------|--------|-------|-----|
| Temperature | Linear | - | 1.0 | 0.5 |
| Frequency Penalty | Power | Degree: 3.0 | 0.0 | 1.5 |
| Presence Penalty | Sigmoid | Steepness: 12, Midpoint: 0.75 | 0.0 | 1.2 |

### Aggressive Profile (High-Context Scenarios)

Best for long conversations where context fills quickly.

| Parameter | Scaler | Config | Start | End |
|-----------|--------|--------|-------|-----|
| Temperature | Linear | - | 1.0 | 0.3 |
| Frequency Penalty | Power | Degree: 4.0 | 0.0 | 2.0 |
| Presence Penalty | Sigmoid | Steepness: 15, Midpoint: 0.70 | 0.0 | 1.5 |

## Example Usage

```go
package main

import (
    "fmt"
)

func main() {
    // Create scalers for different parameters
    tempScaler := &parameterscaling.LinearScaler{}
    freqScaler := &parameterscaling.PowerScaler{Degree: 3.0}
    presScaler := &parameterscaling.SigmoidScaler{
        Steepness: 12.0,
        Midpoint:  0.75,
    }

    // Calculate parameters at 75% context utilization
    utilization := 0.75

    temperature := tempScaler.Scale(1.0, 0.5, utilization)
    freqPenalty := freqScaler.Scale(0.0, 1.5, utilization)
    presPenalty := presScaler.Scale(0.0, 1.2, utilization)

    fmt.Printf("At 75%% utilization:\n")
    fmt.Printf("  Temperature: %.2f\n", temperature)
    fmt.Printf("  Frequency Penalty: %.3f\n", freqPenalty)
    fmt.Printf("  Presence Penalty: %.3f\n", presPenalty)
}
```

## Bidirectional Scaling

All scalers support bidirectional scaling - startVal can be greater than endVal:

```go
scaler := &parameterscaling.LinearScaler{}

// Decreasing: temperature from 1.0 to 0.5
temp := scaler.Scale(1.0, 0.5, 0.5)  // Returns 0.75

// Increasing: penalty from 0.0 to 1.5
penalty := scaler.Scale(0.0, 1.5, 0.5)  // Returns 0.75
```

## Clamping

All scalers automatically clamp utilization to [0.0, 1.0]:

```go
scaler := &parameterscaling.LinearScaler{}

scaler.Scale(0.0, 1.0, -0.5)  // Clamped to 0.0, returns 0.0
scaler.Scale(0.0, 1.0, 1.5)   // Clamped to 1.0, returns 1.0
```
