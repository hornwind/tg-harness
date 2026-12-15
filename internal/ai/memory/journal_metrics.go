package memory

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const journalSnapshotInterval = 30 * time.Second

func journalSnapshot(store JournalStore, capacity int, now time.Time, stopped <-chan struct{}) (*metrics.JournalSnapshot, error) {
	snapshot := &metrics.JournalSnapshot{States: make(map[string]metrics.JournalStateSnapshot), Capacity: capacity, Timestamp: now}
	err := ScanJournal(store, func(rec ScanRecord) error {
		select {
		case <-stopped:
			return context.Canceled
		default:
		}
		state := "unreadable"
		decision := ClassifyStartupRecord(rec.ChatID, rec)
		if rec.Kind == ScanDecoded && decision.Action != StartupActionCorruptBlocked {
			// Report the persisted state, not the recovery disposition.
			state = strings.ReplaceAll(rec.Row.State, "-", "_")
		}
		v := snapshot.States[state]
		v.Rows++
		if state != "unreadable" && !rec.Row.CreatedAt.IsZero() && !rec.Row.CreatedAt.After(now) {
			age := now.Sub(rec.Row.CreatedAt).Seconds()
			if v.Ages == 0 || age < v.Min {
				v.Min = age
			}
			if v.Ages == 0 || age > v.Max {
				v.Max = age
			}
			v.Ages++
			v.Sum += age
		}
		snapshot.States[state] = v
		return nil
	})
	if err != nil {
		return nil, err
	}
	return snapshot, nil
}

func (svc *Service) startJournalSnapshots() {
	if !svc.journalMetrics {
		return
	}
	// Pair launch with Close's admission flip so no scanner can outlive Close.
	svc.life.mu.Lock()
	defer svc.life.mu.Unlock()
	if svc.life.closed {
		return
	}
	svc.life.snapshotWorkers.Add(1)
	go func() {
		defer svc.life.snapshotWorkers.Done()
		ticker := time.NewTicker(journalSnapshotInterval)
		defer ticker.Stop()
		for {
			snapshot, err := journalSnapshot(svc.store, svc.submitter.limits.GlobalLimit, time.Now(), svc.life.admissionStopped)
			if err == nil {
				metrics.PublishJournalSnapshot(snapshot)
			} else if !errors.Is(err, context.Canceled) {
				metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("scan").Inc()
				logging.GetLogger().WithString("component", "graphmemory-journal-metrics").WithError(err).
					Warn("journal metrics snapshot failed; last successful snapshot retained")
			}
			select {
			case <-svc.life.admissionStopped:
				return
			case <-ticker.C:
			}
		}
	}()
}
