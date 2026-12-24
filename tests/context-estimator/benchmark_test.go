package contextestimator

import (
	"math"
	"testing"

	ctxest "github.com/hornwind/tg-harness/pkg/contextestimator"
)

func BenchmarkRunTrace(b *testing.B) {
	sc := findScenario(b, "repeated_compaction")
	tr, err := generateTrace(sc, evaluationSeeds[0])
	if err != nil {
		b.Fatalf("generateTrace error: %v", err)
	}
	for _, spec := range candidateSpecs() {
		b.Run(spec.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			b.ReportMetric(float64(len(tr.rounds)), "rounds/op")
			for i := 0; i < b.N; i++ {
				runner, err := spec.newRunner()
				if err != nil {
					b.Fatalf("newRunner error: %v", err)
				}
				if _, err := runner.Run(tr); err != nil {
					b.Fatalf("Run error: %v", err)
				}
			}
		})
	}
}

func BenchmarkFilterUpdates(b *testing.B) {
	const steps = 256
	inputs := make([]filterInput, steps)
	for i := range inputs {
		value := 0.30 + 0.03*math.Sin(float64(i)/7)
		inputs[i] = filterInput{z: &value, deltaBytes: 4096}
	}
	for _, spec := range candidateSpecs() {
		if spec.newFilter == nil {
			continue
		}
		b.Run(spec.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			b.ReportMetric(float64(steps), "steps/op")
			for i := 0; i < b.N; i++ {
				filter, err := spec.newFilter()
				if err != nil {
					b.Fatalf("newFilter error: %v", err)
				}
				for j, input := range inputs {
					if j%64 == 0 {
						if err := filter.Invalidate(); err != nil {
							b.Fatalf("Invalidate error: %v", err)
						}
					}
					if _, _, err := filter.Snapshot(); err != nil {
						b.Fatalf("Snapshot error: %v", err)
					}
					if err := filter.Advance(input); err != nil {
						b.Fatalf("Advance error: %v", err)
					}
				}
			}
		})
	}
}

func BenchmarkProductionEstimatorUpdates(b *testing.B) {
	const steps = 256
	b.ReportAllocs()
	b.ReportMetric(float64(steps), "steps/op")
	for i := 0; i < b.N; i++ {
		est := ctxest.New()
		for j := 0; j < steps; j++ {
			if j%64 == 0 {
				if err := est.Invalidate(); err != nil {
					b.Fatalf("Invalidate error: %v", err)
				}
			}
			totalBytes := int64(9000 + 4096*j)
			request := ctxest.RequestSize{TotalBytes: totalBytes, ProtectedBytes: 3000}
			if _, err := est.Forecast(request); err != nil {
				b.Fatalf("Forecast error: %v", err)
			}
			promptTokens := int64(float64(totalBytes) * 0.3)
			if _, err := est.Observe(ctxest.Observation{
				Request: request,
				Usage:   ctxest.Usage{"PromptTokens": promptTokens},
			}); err != nil {
				b.Fatalf("Observe error: %v", err)
			}
		}
	}
}
