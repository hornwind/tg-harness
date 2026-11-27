package config

import (
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/go-playground/validator/v10"
	cron "github.com/netresearch/go-cron"
)

// cronValidator is the singleton validator instance with cron-specific validators.
var (
	cronValidator     *validator.Validate
	cronValidatorOnce sync.Once
)

// getCronValidator returns the singleton validator instance with custom cron validators registered.
func getCronValidator() *validator.Validate {
	cronValidatorOnce.Do(func() {
		cronValidator = validator.New(validator.WithRequiredStructEnabled())
		RegisterCronValidators(cronValidator)
	})
	return cronValidator
}

// RegisterCronValidators registers custom validators for cron configuration.
// Tag names are compile-time constants; RegisterValidation can only fail on
// an empty tag, so the errors are impossible and discarded.
func RegisterCronValidators(v *validator.Validate) {
	_ = v.RegisterValidation("cronexpr", validateCronExpr)
	_ = v.RegisterValidation("duration", validateDuration)
	_ = v.RegisterValidation("timezone", validateTimezone)
}

// validateCronExpr validates that a field is a valid cron expression.
// Supports standard 5-field cron format (minute hour day month weekday).
func validateCronExpr(fl validator.FieldLevel) bool {
	value := fl.Field().String()
	if value == "" {
		return false
	}

	// Use go-cron to parse and validate the expression
	// MustNewParser is forward-compatible with v2.0 (panics on error, which won't happen for valid flags)
	parser := cron.MustNewParser(cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	_, err := parser.Parse(value)
	return err == nil
}

// validateDuration validates that a field is a valid Go duration string.
// Valid formats: "30s", "5m", "1h30m", etc.
func validateDuration(fl validator.FieldLevel) bool {
	value := fl.Field().String()
	if value == "" {
		return false
	}

	_, err := time.ParseDuration(value)
	return err == nil
}

// validateDreamingSchedule enforces the dreaming job schedule rules: the
// expression must carry an explicit leading TZ= or CRON_TZ= timezone (there
// is no global dreaming schedule to inherit one from) and must parse as a
// standard 5-field cron expression, which also validates the timezone name
// itself. The error text starts with "schedule" so callers can prefix the
// field path.
func validateDreamingSchedule(schedule string) error {
	if !strings.HasPrefix(schedule, "TZ=") && !strings.HasPrefix(schedule, "CRON_TZ=") {
		return fmt.Errorf("schedule %q must start with an explicit TZ= or CRON_TZ= timezone, e.g. \"TZ=Europe/Moscow 0 3 * * *\"; dreaming jobs do not inherit a global schedule", schedule)
	}
	parser := cron.MustNewParser(cron.Minute | cron.Hour | cron.Dom | cron.Month | cron.Dow)
	if _, err := parser.Parse(schedule); err != nil {
		return fmt.Errorf("schedule %q is not a valid 5-field cron expression with a leading timezone: %w", schedule, err)
	}
	return nil
}

// validateTimezone validates that a field is a valid IANA timezone identifier.
// Examples: "UTC", "America/New_York", "Europe/London"
func validateTimezone(fl validator.FieldLevel) bool {
	value := fl.Field().String()
	if value == "" {
		return false
	}

	_, err := time.LoadLocation(value)
	return err == nil
}
