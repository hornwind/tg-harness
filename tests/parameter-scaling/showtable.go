package main

import (
	"fmt"
	"os"

	parameterscaling "github.com/hornwind/tg-harness/pkg/parameter-scaling"
)

// Configuration: adjust these values to experiment with different scenarios
var (
	// Value range for scaling
	startVal = 0.0 // Starting value (at 0% utilization)
	endVal   = 1.2 // Ending value (at 100% utilization)

	// ThresholdScaler parameters
	thresholdLow  = 0.60 // Below this: use startVal
	thresholdHigh = 0.90 // Above this: use endVal

	// SigmoidScaler parameters
	sigmoidSteepness = 12.0 // Higher = sharper transition (try 10-20)
	sigmoidMidpoint  = 0.5  // Utilization point where transition happens

	// PowerScaler parameters
	powerDegree = 2.0 // 2.0 = quadratic, 3.0 = cubic

	// Table step size
	stepPercent = 0.02 // 2% increments
)

func main() {
	// Create scalers with configured parameters
	thresholdScaler, err := parameterscaling.NewThresholdScaler(thresholdLow, thresholdHigh)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error creating ThresholdScaler: %v\n", err)
		os.Exit(1)
	}

	sigmoidScaler, err := parameterscaling.NewSigmoidScaler(sigmoidSteepness, sigmoidMidpoint)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error creating SigmoidScaler: %v\n", err)
		os.Exit(1)
	}

	powerScaler, err := parameterscaling.NewPowerScaler(powerDegree)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error creating PowerScaler: %v\n", err)
		os.Exit(1)
	}

	linearScaler := &parameterscaling.LinearScaler{}

	// Print header
	fmt.Println("Parameter Scaling Comparison Table")
	fmt.Println("===================================")
	fmt.Printf("Start Value: %.2f | End Value: %.2f\n\n", startVal, endVal)
	fmt.Println("Scaler Parameters:")
	fmt.Printf("  ThresholdScaler: LowThreshold=%.2f, HighThreshold=%.2f\n", thresholdLow, thresholdHigh)
	fmt.Printf("  SigmoidScaler:   Steepness=%.1f, Midpoint=%.2f\n", sigmoidSteepness, sigmoidMidpoint)
	fmt.Printf("  PowerScaler:     Degree=%.1f\n", powerDegree)
	fmt.Printf("  LinearScaler:    (no parameters)\n")
	fmt.Println()

	// Table header
	fmt.Printf("%-12s | %-12s | %-12s | %-12s | %-12s\n",
		"Utilization", "Threshold", "Sigmoid", "Power", "Linear")
	fmt.Println("-------------+--------------+--------------+--------------+--------------")

	// Generate rows
	steps := int(1.0 / stepPercent)
	for i := 0; i <= steps; i++ {
		utilization := float64(i) * stepPercent

		threshold := thresholdScaler.Scale(startVal, endVal, utilization)
		sigmoid := sigmoidScaler.Scale(startVal, endVal, utilization)
		power := powerScaler.Scale(startVal, endVal, utilization)
		linear := linearScaler.Scale(startVal, endVal, utilization)

		fmt.Printf("%-12s | %-12s | %-12s | %-12s | %-12s\n",
			fmt.Sprintf("%.0f%%", utilization*100),
			fmt.Sprintf("%.4f", threshold),
			fmt.Sprintf("%.4f", sigmoid),
			fmt.Sprintf("%.4f", power),
			fmt.Sprintf("%.4f", linear))
	}

	// Print summary
	fmt.Println()
	fmt.Println("Behavior Notes:")
	fmt.Println("  Threshold: Flat at startVal until low threshold, linear between thresholds, flat at endVal after high threshold")
	fmt.Println("  Sigmoid:   S-curve transition centered at midpoint with configurable steepness")
	fmt.Println("  Power:     Stays near startVal longer, accelerates towards endVal (polynomial)")
	fmt.Println("  Linear:    Uniform straight-line transition from startVal to endVal")
}
